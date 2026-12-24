"""
Are the simulated weather forecast errors like real ones? (2024-2025 data, evaluation year 2025).

Simulated: the errors the experiments add (degraded - observed) in the 168-hour test windows of 2025 (lead
times 1-168 h), with the settings of the runs (fresh forecast, average error removed, only forecasts
whose last lead time was valid by the issue time), for the repetition seeds (default 3 seeds).
Real: the errors of the real ECMWF forecasts (forecast - reference) in the calibration file of each city.
  Temperature, humidity, wind: every run started in 2025, error at each lead time, (a) as forecast ("raw")
  and (b) with each lead time's average error removed ("bias removed", what the simulation assumes).
  Solar radiation, precipitation, visibility: the measured statistics in the calibration file (all runs).

Per city, variable and lead-time range (1-6, 7-24, 25-48, 49-168 h): size (MAE, RMSE), shape (5 / 50 / 95 %
quantiles, Wasserstein distance between the simulated and the real distribution), persistence (correlation
of the errors of consecutive hours) and, for temperature and humidity, how they move together. Precipitation:
missed wet hours (share of wet hours forecast dry) and false wet hours (share of forecast-wet hours that are
dry); solar: relative error in daylight; visibility: spread of the log error below the cap.

Caveat: temperature, humidity and wind replay real ECMWF errors (runs of the same time of year), so their
agreement is expected by construction; the informative checks are solar, precipitation, visibility, the
caps and bounds, and the size of the error in each lead-time range.

Run from the repository root (seconds):  python forecasting/weather/nwp/compare_sim_vs_real.py
Writes results/weather_validation/ (comparison.csv, report.md). The rows of the paper's table
(table_weather_validation_rows.tex) are written by scale_factor_real_vs_sim.py, which runs after this script.
"""
import json
import os
import sys
from pathlib import Path

# this study (before config is imported: some fields are read at import)
os.environ.update(TRAIN_HOURS="2184", N_FOLDS="52", TUNE_FOLDS="91", SCALE_ON_HISTORY="1",
                  RESULTS_VERSION="paper_2184h_validation")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402
from scipy.stats import wasserstein_distance   # noqa: E402

from cities import get_config                  # noqa: E402
from evaluation.cv import TimeSeriesCV         # noqa: E402
from weather.weather_processor import WeatherProcessor   # noqa: E402
from weather.nwp_error_model import load_error_model     # noqa: E402

CITIES = ["seoul_2024_2025", "london_2024_2025", "washington_2024_2025"]
BUCKETS = [(1, 6), (7, 24), (25, 48), (49, 168)]
# weather seeds of the evaluation, repetitions 0, 1, 2 (results/seeds.json); SEEDS="..." to override
_SEED_FILE = json.loads(open("results/seeds.json").read())["repetitions"]
SEEDS = [int(s) for s in os.environ.get("SEEDS", " ".join(str(_SEED_FILE[r]["weather_seed"]) for r in sorted(_SEED_FILE))).split()]
H = 168


def simulate(city):
    cfg = get_config(city)
    df = pd.read_csv(f"data/{cfg.data_filename}")
    df[cfg.date_col] = pd.to_datetime(df[cfg.date_col])
    df = df.sort_values(cfg.date_col).drop_duplicates(cfg.date_col).reset_index(drop=True)
    for col, f in cfg.column_scale_factors.items():
        df[col] = df[col] * f
    cfg.weather_covariates = [c for c in cfg.weather_covariates
                              if c in df.columns and c not in (cfg.holiday_col, cfg.season_col)]
    cfg.holiday_col = cfg.season_col = None
    m = cfg.weather_degradation_mapping
    col = {t: c for c, t in m.items()}
    splits = TimeSeriesCV(cfg).split(df, H)
    rows = []
    for seed in SEEDS:
        cfg.degradation_seed = seed
        proc = WeatherProcessor(cfg)
        for fold, (tr, te) in enumerate(splits):
            proc.prepare_weather_data(tr, "degraded", H, fold, split="train")
            X = proc.prepare_weather_data(te, "degraded", H, fold, split="test").reset_index(drop=True)
            te = te.reset_index(drop=True)
            info = proc.last_degradation_info
            leads = np.arange(info["lead_first"], info["lead_last"] + 1)
            g = pd.DataFrame(dict(seed=seed, fold=fold, lead=leads[:len(te)],
                                  dT=X[col["temperature"]] - te[col["temperature"]],
                                  dRH=X[col["humidity"]] - te[col["humidity"]],
                                  dWS=X[col["wind_speed"]] - te[col["wind_speed"]],
                                  sol_c=te[col["solar_radiation"]], sol_d=X[col["solar_radiation"]],
                                  vis_c=te[col["visibility"]], vis_d=X[col["visibility"]],
                                  p_c=te[col["precipitation"]].clip(lower=0),
                                  p_d=X[col["precipitation"]].clip(lower=0)))
            rows.append(g)
    return pd.concat(rows, ignore_index=True), load_error_model(cfg.nwp_calibration_file)


def real_tqw(model, year=2025):
    """{var: array [runs, lead 1..168]} raw and bias-removed, runs started in `year`."""
    keep = model.run_init.year == year
    e = model.tqw_errors[keep][:, 1:H + 1, :]                 # [runs, lead, (T, RH, WS)]
    e = e[np.isfinite(e).all(axis=(1, 2))]
    raw = {v: e[:, :, i] for i, v in enumerate(["dT", "dRH", "dWS"])}
    deb = {v: a - a.mean(axis=0, keepdims=True) for v, a in raw.items()}
    return raw, deb, int(e.shape[0])


def lag1(a2d):
    """Correlation of the errors of consecutive hours, pooled: a2d [series, lead]."""
    x, y = a2d[:, :-1].ravel(), a2d[:, 1:].ravel()
    ok = np.isfinite(x) & np.isfinite(y)
    return float(np.corrcoef(x[ok], y[ok])[0, 1]) if ok.sum() > 2 else np.nan


def stats(x):
    x = x[np.isfinite(x)]
    return dict(n=len(x), mean=x.mean(), MAE=np.abs(x).mean(), RMSE=np.sqrt((x ** 2).mean()),
                q05=np.quantile(x, .05), q50=np.quantile(x, .5), q95=np.quantile(x, .95))


def table_rows(d, tqw):
    """LaTeX rows of simulated / real errors: simulated / real per city.
    d: comparison.csv. tqw: scale_factor_tqw.csv, the MAE of temperature, humidity and wind; there the real errors
    have their average error removed as in the simulation (mean of the candidate forecasts)."""
    cities = ["seoul_2024_2025", "london_2024_2025", "washington_2024_2025"]
    v = d.set_index(["city", "variable", "lead"])
    q = tqw.set_index(["city", "var", "lead"])
    all4 = [f"{lo}-{hi}" for lo, hi in BUCKETS]
    blocks = [("Temperature, MAE (°C)", "dT", all4, "MAE", lambda x: f"{x:.2f}"),
              ("Humidity, MAE (pp)", "dRH", all4, "MAE", lambda x: f"{x:.1f}"),
              ("Wind speed, MAE (m/s)", "dWS", all4, "MAE", lambda x: f"{x:.2f}"),
              ("Solar radiation, relative MAE (daylight)", "solar_rel_MAE", all4[1:], "value", lambda x: f"{x:.2f}"),
              ("Precipitation, wet hours forecast dry", "precip_missed_share", all4, "value",
               lambda x: f"{100 * x:.0f}\\,\\%"),
              ("Precipitation, forecast-wet hours that are dry", "precip_false_wet_share", all4,
               "value", lambda x: f"{100 * x:.0f}\\,\\%"),
              ("Visibility below the cap, SD of the log error", "visibility_log_sd_below_cap", ["all"], "value",
               lambda x: f"{x:.2f}")]
    L = []
    for title, var, leads, col, f in blocks:
        L.append(f"\\multicolumn{{4}}{{@{{}}l}}{{\\textit{{{title}}}}} \\\\")
        for lead in leads:
            cells = []
            for c in cities:
                if col == "MAE":
                    r = q.loc[(c.split("_")[0], var, lead)]
                    sim, real = r["sim"], r["real"]
                else:
                    r = v.loc[(c, var, lead)]
                    sim, real = r["sim_mean"], r["real_mean"]
                cells.append(f"{f(sim)} / {f(real)}")
            unit = "" if lead == "all" else "\\,h"
            L.append("\\quad " + lead.replace("-", "--") + unit + " & " + " & ".join(cells) + " \\\\")
    return "\n".join(L) + "\n"


def main():
    out = Path("results/weather_validation"); out.mkdir(parents=True, exist_ok=True)
    rows, lines = [], ["# Simulated vs real weather forecast errors (evaluation year 2025)\n",
                       f"Simulated: 168-h test windows of 2025, seeds {SEEDS}. Real: ECMWF runs of 2025 "
                       "(temperature, humidity, wind) and the calibration statistics (solar, precipitation, "
                       "visibility). Temperature, humidity and wind replay real errors, so agreement there "
                       "is expected by construction.\n"]
    for city in CITIES:
        sim, model = simulate(city)
        raw, deb, nruns = real_tqw(model)
        lines.append(f"\n## {city} ({nruns} real runs of 2025; {sim.fold.nunique()} windows x {len(SEEDS)} seeds)\n")
        lines.append("| variable | lead h | MAE sim | MAE real (bias removed) | MAE real (raw) | mean real (raw) "
                     "| Wasserstein sim vs real | lag-1 corr sim / real |")
        lines.append("|---|---|---|---|---|---|---|---|")
        for v, unit in [("dT", "°C"), ("dRH", "%-pts"), ("dWS", "m/s")]:
            piv = sim.pivot_table(index=["seed", "fold"], columns="lead", values=v).to_numpy()
            for lo, hi in BUCKETS:
                s = sim[(sim.lead >= lo) & (sim.lead <= hi)][v].to_numpy()
                rd, rr = deb[v][:, lo - 1:hi].ravel(), raw[v][:, lo - 1:hi].ravel()
                ss, sd, sr = stats(s), stats(rd), stats(rr)
                w = wasserstein_distance(s[np.isfinite(s)], rd[np.isfinite(rd)])
                l_s, l_r = lag1(piv[:, lo - 1:hi]), lag1(deb[v][:, lo - 1:hi])
                rows.append(dict(city=city, variable=v, lead=f"{lo}-{hi}", **{f"sim_{k}": x for k, x in ss.items()},
                                 **{f"real_{k}": x for k, x in sd.items()}, **{f"realraw_{k}": x for k, x in sr.items()},
                                 wasserstein=w, lag1_sim=l_s, lag1_real=l_r))
                lines.append(f"| {v} ({unit}) | {lo}-{hi} | {ss['MAE']:.2f} | {sd['MAE']:.2f} | {sr['MAE']:.2f} "
                             f"| {sr['mean']:+.2f} | {w:.2f} | {l_s:.2f} / {l_r:.2f} |")
        # temperature-humidity co-movement
        for lo, hi in BUCKETS:
            g = sim[(sim.lead >= lo) & (sim.lead <= hi)]
            c_s = float(np.corrcoef(g.dT, g.dRH)[0, 1])
            c_r = float(np.corrcoef(deb["dT"][:, lo - 1:hi].ravel(), deb["dRH"][:, lo - 1:hi].ravel())[0, 1])
            rows.append(dict(city=city, variable="corr(dT,dRH)", lead=f"{lo}-{hi}", sim_mean=c_s, real_mean=c_r))
        lines.append("\n| check | lead h | simulated | real (calibration) |")
        lines.append("|---|---|---|---|")
        for lo, hi in BUCKETS:
            g = sim[(sim.lead >= lo) & (sim.lead <= hi)]
            L = slice(lo, hi + 1)
            # solar: relative error in daylight (> 50 W/m2)
            day = g.sol_c > 50
            rel = (g.sol_d[day] / g.sol_c[day] - 1).to_numpy()
            sol_real = float(np.nanmean(np.load(model.path)["solar_relmae_measured"][L]))
            # precipitation: missed wet hours, false wet hours
            wet, fwet = g.p_c > 0, g.p_d > 0
            miss = float((wet & ~fwet).sum() / max(wet.sum(), 1))
            far = float((~wet & fwet).sum() / max(fwet.sum(), 1))
            miss_r, far_r = float(np.nanmean(model.miss_rate[L])), float(np.nanmean(model.far[L]))
            corr_s = [x for x in rows if x["city"] == city and x["variable"] == "corr(dT,dRH)" and x["lead"] == f"{lo}-{hi}"][0]
            rows.append(dict(city=city, variable="solar_rel_MAE", lead=f"{lo}-{hi}", sim_mean=float(np.abs(rel).mean()) if len(rel) else np.nan, real_mean=sol_real))
            rows.append(dict(city=city, variable="precip_missed_share", lead=f"{lo}-{hi}", sim_mean=miss, real_mean=miss_r))
            rows.append(dict(city=city, variable="precip_false_wet_share", lead=f"{lo}-{hi}", sim_mean=far, real_mean=far_r))
            sim_sol = f"{np.abs(rel).mean():.2f}" if len(rel) else "night only"
            lines.append(f"| solar, relative MAE (daylight) | {lo}-{hi} | {sim_sol} | {sol_real:.2f} |")
            lines.append(f"| precipitation, missed wet hours | {lo}-{hi} | {miss:.0%} | {miss_r:.0%} |")
            lines.append(f"| precipitation, false wet hours | {lo}-{hi} | {far:.0%} | {far_r:.0%} |")
            lines.append(f"| corr(temperature, humidity errors) | {lo}-{hi} | {corr_s['sim_mean']:.2f} | {corr_s['real_mean']:.2f} |")
        cap = model.vis_cap if model.vis_cap is not None else np.inf
        below = (sim.vis_c < cap - 1e-6) & (sim.vis_c > 0) & (sim.vis_d > 0)
        lv = np.log(sim.vis_d[below] / sim.vis_c[below])
        rows.append(dict(city=city, variable="visibility_log_sd_below_cap", lead="all", sim_mean=float(lv.std()),
                         real_mean=float(model.vis_below_sd_log)))
        lines.append(f"| visibility, SD of log error below the cap | all | {lv.std():.2f} | {model.vis_below_sd_log:.2f} |")
        print(f"{city}: done", flush=True)
    pd.DataFrame(rows).to_csv(out / "comparison.csv", index=False)
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWritten to {out}/")


if __name__ == "__main__":
    main()
