"""
Numbers of the revision (this study: 2024-2025 data, evaluation year 2025) that do not come from the
experiment results: weather forecast errors (Section 3.3, Appendix B), candidate forecasts per test window
(Appendix B), the London outage of 5 August 2025 (Section 3.1, Appendix A, Section 3.4), the seed range
(Appendix B), and the weather of the bike data per city (Sections 3.1 and 5.3). Every value written into the paper by hand must be in report.md, with where it goes.

Run from the repository root (a few minutes; data/ and forecasting/weather/nwp/calibration/ needed):
    python analysis/data_numbers.py
    python analysis/data_numbers.py --climate     only the weather and demand levels of the bike data (seconds)
Writes results/data_numbers/: climate.csv, demand_levels.csv, weather_errors.csv, weather_biases_24h.csv, calibration_runs.csv,
candidates.csv, london_outage_hours.csv, report.md.

Methods
- Temperature, humidity, wind speed ("avg. err."): mean absolute error at lead L of the real ECMWF runs after
  removing the mean error of the comparable runs (same start hour, start day of year within +/-30 days, any
  year), i.e. the bias removal of the simulation (forecasting/weather/nwp_error_model.py, candidate_runs).
- Removed biases at 24 h: mean error over all complete runs (year-round).
- Solar radiation: s(L) = solar_sd_rel of the calibration file (spread of the relative error).
- Precipitation misses: precip_miss_rate_intensity (light < 1 mm/h, stronger >= 1 mm/h), year-round.
- Precipitation and visibility "rel. var.": coefficient of variation of the lognormal error,
  sqrt(exp(sd_log^2) - 1), with sd_log = precip_hit_sd_log[L] and vis_below_sd_log.
- Candidate forecasts: the number of runs candidate_runs() returns for each test window of 2025 in the
  experiments (degraded scenario, past runs only), per city and horizon.
"""
import os
import sys
from pathlib import Path

os.environ.update(TRAIN_HOURS="2184", N_FOLDS="52", TUNE_FOLDS="91", SCALE_ON_HISTORY="1",
                  RESULTS_VERSION="paper_2184h_validation")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "forecasting"))

import numpy as np            # noqa: E402
import pandas as pd           # noqa: E402

from cities import get_config                  # noqa: E402
from evaluation.cv import TimeSeriesCV         # noqa: E402

CITIES = ["seoul_2024_2025", "london_2024_2025", "washington_2024_2025"]
LABEL = {"seoul_2024_2025": "Seoul", "london_2024_2025": "London", "washington_2024_2025": "Washington"}
LEADS = [6, 24, 48, 168]
HORIZONS = [6, 24, 48, 168]
OUTAGE_DAY = "2025-08-05"
OUT = ROOT / "results" / "data_numbers"


def cv_pct(sd_log):
    return 100 * np.sqrt(np.exp(np.asarray(sd_log, dtype=float) ** 2) - 1)


def weather_errors(city):
    cfg = get_config(city)
    z = np.load(ROOT / "forecasting" / cfg.nwp_calibration_file, allow_pickle=True)
    e = z["tqw_errors"]                                   # [runs, lead 0..192, (T, RH, WS)]
    ri = pd.to_datetime(z["run_init_utc"])
    hour, doy = ri.hour.to_numpy(), ri.dayofyear.to_numpy()
    rows, bias = [], {}
    for L in LEADS:
        x = e[:, L, :]
        ok = np.isfinite(x).all(axis=1)
        res = []
        for k in np.flatnonzero(ok):
            d = np.abs(doy - doy[k]); d = np.minimum(d, 366 - d)
            c = ok & (hour == hour[k]) & (d <= 30)
            res.append(x[k] - x[c].mean(axis=0))
        mae = np.abs(np.array(res)).mean(axis=0)
        if L == 24:
            bias = dict(city=city, temperature_C=x[ok, 0].mean(), humidity_pp=x[ok, 1].mean(),
                        wind_speed_ms=x[ok, 2].mean(), n_runs=int(ok.sum()))
        miss = z["precip_miss_rate_intensity"][:, L]
        rows.append(dict(city=city, lead_h=L, n_runs=int(ok.sum()), temperature_mae_C=mae[0],
                         humidity_mae_pp=mae[1], wind_speed_mae_ms=mae[2],
                         solar_rel_err_pct=100 * float(z["solar_sd_rel"][L]),
                         precip_miss_light_pct=100 * float(miss[0]), precip_miss_strong_pct=100 * float(miss[1]),
                         precip_rel_var_pct=float(cv_pct(z["precip_hit_sd_log"][L])),
                         visibility_rel_var_pct=float(cv_pct(z["vis_below_sd_log"])),
                         visibility_cap_km=float(z["vis_cap_km"]) if z["vis_cap_km"].size else np.nan,
                         visibility_p_below_at_cap_pct=100 * float(z["vis_at_cap_p_below"])))
    complete = np.isfinite(e[:, 1:193, :]).all(axis=(1, 2))
    runs = dict(city=city, calibration_file=cfg.nwp_calibration_file, runs_total=len(ri),
                first_run=str(ri.min()), last_run=str(ri.max()), runs_complete_1_192h=int(complete.sum()))
    return rows, bias, runs


def candidate_counts(city):
    """Number of candidate runs per test window of 2025, as the experiments draw them."""
    import weather.nwp_error_model as nem
    from weather.weather_processor import WeatherProcessor
    cls = next(c for c in vars(nem).values() if isinstance(c, type) and hasattr(c, "candidate_runs"))
    rec, orig = [], cls.candidate_runs

    def wrap(self, *a, **k):
        idx, days = orig(self, *a, **k)
        rec.append((len(idx), days))
        return idx, days

    cls.candidate_runs = wrap
    try:
        cfg = get_config(city)
        df = pd.read_csv(ROOT / "data" / cfg.data_filename)
        df[cfg.date_col] = pd.to_datetime(df[cfg.date_col])
        df = df.sort_values(cfg.date_col).drop_duplicates(cfg.date_col).reset_index(drop=True)
        for col, f in cfg.column_scale_factors.items():
            df[col] = df[col] * f
        rows = []
        for H in HORIZONS:
            proc = WeatherProcessor(cfg)
            for fold, (tr, te) in enumerate(TimeSeriesCV(cfg).split(df, H)):
                rec.clear()
                proc.prepare_weather_data(tr, "degraded", H, fold, split="train")
                proc.prepare_weather_data(te, "degraded", H, fold, split="test")
                n, days = rec[-1]
                rows.append(dict(city=city, horizon=H, fold=fold, start=te[cfg.date_col].iloc[0],
                                 n_candidates=n, window_days=days))
        return rows
    finally:
        cls.candidate_runs = orig


def london_outage():
    cfg = get_config("london_2024_2025")
    d = pd.read_csv(ROOT / "data" / cfg.data_filename, parse_dates=[cfg.date_col]).set_index(cfg.date_col)
    day = pd.Timestamp(OUTAGE_DAY)
    rows = []
    for dd in [day - pd.Timedelta(days=1), day, day + pd.Timedelta(days=1)]:
        s = d.loc[str(dd.date())]
        for t, v, f in zip(s.index, s[cfg.target_col], s[cfg.functioning_day_col]):
            rows.append(dict(timestamp=t, rentals=float(v), imputed=(f == "No")))
    hrs = pd.DataFrame(rows)
    on_day = hrs[hrs.timestamp.dt.normalize() == day]
    kept = on_day[~on_day.imputed]
    # test windows of 2025 that lie entirely on the outage day (no scored hour left)
    start = pd.Timestamp("2025-01-02")
    gone = {}
    for H in HORIZONS:
        n = 0
        for k in range(8736 // H):
            a = start + pd.Timedelta(hours=H * k)
            b = a + pd.Timedelta(hours=H - 1)
            n += int(a.normalize() == day and b.normalize() == day)
        gone[H] = n
    return hrs, dict(imputed_hours=on_day.loc[on_day.imputed, "timestamp"].dt.strftime("%H:%M").tolist(),
                     kept_hours=len(kept), kept_min=kept.rentals.min(), kept_max=kept.rentals.max(),
                     folds_without_scored_hour=gone)


def climate():
    """Weather of the bike data (observed weather, 2024-2025, all hours) per city, for Sections 3.1 and 5.3."""
    rows = []
    for c in CITIES:
        cfg = get_config(c)
        d = pd.read_csv(ROOT / "data" / cfg.data_filename, parse_dates=[cfg.date_col])
        t, p, month = d.temperature_c, d.precipitation_mm, d[cfg.date_col].dt.month
        years = d[cfg.date_col].dt.year.nunique()
        mt = t.groupby(month).mean()
        rows.append(dict(city=c, temp_mean_C=t.mean(), coldest_month_C=mt.min(), warmest_month_C=mt.max(),
                         monthly_range_C=mt.max() - mt.min(), hours_below_0C_pct=100 * (t < 0).mean(),
                         hours_30C_or_more_pct=100 * (t >= 30).mean(), precip_mm_per_year=p.sum() / years,
                         wettest_month_mm=(p.groupby(month).sum() / years).max(),
                         wet_hours_pct=100 * (p >= 0.1).mean(), heavy_hours_5mm_pct=100 * (p >= 5).mean(),
                         snow_cover_hours_pct=100 * (d.snow_depth_cm > 0).mean(),
                         humidity_mean_pct=d.humidity_percent.mean(), wind_mean_ms=d.wind_speed_ms.mean()))
    return pd.DataFrame(rows)


def demand_levels():
    """Mean hourly rentals (hours not imputed) of the bike data of this study (2024-2025), for Sections 3.1
    and 5.3, Table mae_rmse_city and the conclusion."""
    rows = []
    for c, design in [("seoul_2024_2025", "2024-2025"), ("london_2024_2025", "2024-2025"),
                      ("washington_2024_2025", "2024-2025")]:
        cfg = get_config(c)
        d = pd.read_csv(ROOT / "data" / cfg.data_filename)
        y = d[cfg.target_col]
        if "Functioning Day" in d:
            y = y[d["Functioning Day"].astype(str).str.strip().eq("Yes")]
        imp = d["Functioning Day"].astype(str).str.strip().eq("No") if "Functioning Day" in d else pd.Series(False, index=d.index)
        ev = pd.to_datetime(d[cfg.date_col]).dt.year.eq(2025)
        rows.append(dict(city=c, data=design, mean_rentals_per_hour=y.mean(), hours=len(y),
                         imputed=int(imp.sum()), imputed_pct=100 * imp.mean(),
                         imputed_2025=int(imp[ev].sum()), imputed_2025_pct=100 * imp[ev].mean()))
    return pd.DataFrame(rows)


def climate_lines(cl, dm):
    L = ["\n## Sections 3.1, 5.3, conclusion: mean hourly rentals (hours not imputed)\n"]
    for _, r in dm.iterrows():
        L.append(f"- {r.city} ({r.data}): {r.mean_rentals_per_hour:,.0f} rentals per hour ({r.hours:,} hours)")
    L += ["\n## Table A.1: imputed hours, 2024-2025 (in the evaluation year 2025)\n"]
    for _, r in dm.iterrows():
        L.append(f"- {r.city}: {r.imputed} ({r.imputed_2025}) hours; share {r.imputed_pct:.2f} % ({r.imputed_2025_pct:.2f} %)")
    L += ["\n## Sections 3.1 and 5.3: weather of the bike data, 2024-2025 (observed weather, all hours)\n",
         "| city | mean T (°C) | coldest / warmest month (°C) | range of monthly means (°C) | hours < 0 °C (%) | "
         "hours >= 30 °C (%) | precip. (mm/yr) | wettest month (mm) | wet hours >= 0.1 mm (%) | "
         "hours >= 5 mm (%) | snow cover (% of hours) | RH (%) | wind (m/s) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in cl.iterrows():
        L.append(f"| {LABEL[r.city]} | {r.temp_mean_C:.1f} | {r.coldest_month_C:.1f} / {r.warmest_month_C:.1f} | "
                 f"{r.monthly_range_C:.1f} | {r.hours_below_0C_pct:.1f} | {r.hours_30C_or_more_pct:.1f} | "
                 f"{r.precip_mm_per_year:.0f} | {r.wettest_month_mm:.0f} | {r.wet_hours_pct:.1f} | "
                 f"{r.heavy_hours_5mm_pct:.2f} | {r.snow_cover_hours_pct:.1f} | {r.humidity_mean_pct:.0f} | "
                 f"{r.wind_mean_ms:.1f} |")
    return L


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cl, dm = climate(), demand_levels()
    cl.to_csv(OUT / "climate.csv", index=False)
    dm.to_csv(OUT / "demand_levels.csv", index=False)
    if "--climate" in sys.argv:            # quick: only the weather of the bike data (seconds)
        print("\n".join(climate_lines(cl, dm)))
        return
    err, bias, runs = [], [], []
    for c in CITIES:
        r, b, n = weather_errors(c)
        err += r; bias.append(b); runs.append(n)
    err, bias, runs = pd.DataFrame(err), pd.DataFrame(bias), pd.DataFrame(runs)
    err.to_csv(OUT / "weather_errors.csv", index=False)
    bias.to_csv(OUT / "weather_biases_24h.csv", index=False)
    runs.to_csv(OUT / "calibration_runs.csv", index=False)
    print("weather errors done", flush=True)

    if all("visibility_km" in pd.read_csv(ROOT / "data" / get_config(c).data_filename, nrows=0) for c in CITIES):
        cand = pd.DataFrame([row for c in CITIES for row in candidate_counts(c)])
        cand.to_csv(OUT / "candidates.csv", index=False)
        print("candidate counts done", flush=True)
    else:   # the weather simulation needs visibility_km (not redistributed): the counts of the existing file
        cand = pd.read_csv(OUT / "candidates.csv")
        print("candidate counts: data without visibility_km, existing candidates.csv used", flush=True)

    hrs, outage = london_outage()
    hrs.to_csv(OUT / "london_outage_hours.csv", index=False)

    L = []
    L.append("# Paper numbers, this study (generated by analysis/data_numbers.py)\n")
    L.append("## Appendix B, table of measured weather forecast errors (avg. err. with seasonal bias removal)\n")
    L.append("| city | lead h | T (°C) | RH (pp) | wind (m/s) | solar rel. err. (%) | miss <1 mm/h (%) | "
             "miss >=1 mm/h (%) | precip rel. var. (%) | visibility rel. var. (%) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for _, r in err.iterrows():
        L.append(f"| {LABEL[r.city]} | {r.lead_h} | {r.temperature_mae_C:.2f} | {r.humidity_mae_pp:.1f} | "
                 f"{r.wind_speed_mae_ms:.2f} | {r.solar_rel_err_pct:.1f} | {r.precip_miss_light_pct:.1f} | "
                 f"{r.precip_miss_strong_pct:.1f} | {r.precip_rel_var_pct:.1f} | {r.visibility_rel_var_pct:.1f} |")
    for _, r in err[err.lead_h == 24].iterrows():
        if np.isfinite(r.visibility_cap_km):
            L.append(f"\nVisibility cap {LABEL[r.city]}: {r.visibility_cap_km:g} km; forecast falls below it at the "
                     f"cap with probability {r.visibility_p_below_at_cap_pct:.1f} %.")
    e24, e168 = err[err.lead_h == 24], err[err.lead_h == 168]
    rng = lambda s, f: f"{f.format(s.min())}--{f.format(s.max())}"  # noqa: E731
    L.append("\n## Section 3.3, ranges over the cities\n")
    L.append(f"- 24 h: temperature {rng(e24.temperature_mae_C, '{:.2f}')} °C, humidity "
             f"{rng(e24.humidity_mae_pp, '{:.1f}')} pp, wind {rng(e24.wind_speed_mae_ms, '{:.2f}')} m/s, "
             f"missed light precipitation {rng(e24.precip_miss_light_pct, '{:.1f}')} %, stronger "
             f"{rng(e24.precip_miss_strong_pct, '{:.1f}')} %")
    L.append(f"- 7 days: temperature {rng(e168.temperature_mae_C, '{:.2f}')} °C")
    L.append("\n## Appendix B, removed biases at 24 h (year-round mean error)\n")
    for _, b in bias.iterrows():
        L.append(f"- {LABEL[b.city]}: temperature {b.temperature_C:+.2f} °C, humidity {b.humidity_pp:+.1f} pp, "
                 f"wind {b.wind_speed_ms:+.2f} m/s (runs: {b.n_runs})")
    L.append("\n## Appendix B, forecasts and usable forecasts\n")
    for _, n in runs.iterrows():
        L.append(f"- {LABEL[n.city]}: {n.runs_total:,} runs, {n.first_run[:10]} to {n.last_run[:10]}; complete at "
                 f"lead times 1-192 h: {n.runs_complete_1_192h:,} ({n.calibration_file})")
    L.append("\n## Appendix B, candidate forecasts per test window of 2025\n")
    for (c, H), g in cand.groupby(["city", "horizon"]):
        jf = g[pd.to_datetime(g.start).dt.month <= 2]
        L.append(f"- {LABEL[c]} {H} h: {len(g)} windows; min {g.n_candidates.min()}, median "
                 f"{int(g.n_candidates.median())}, max {g.n_candidates.max()}; January-February min "
                 f"{jf.n_candidates.min()}, median {int(jf.n_candidates.median())}; windows widened beyond "
                 f"+/-30 days: {(g.window_days > 30).sum()}")
    L.append(f"- overall: min {cand.n_candidates.min()}, max {cand.n_candidates.max()}")
    L.append("\n## Section 3.1, Appendix A, Section 3.4: London outage, " + OUTAGE_DAY + "\n")
    L.append(f"- imputed hours (no trip): {', '.join(outage['imputed_hours'])}")
    L.append(f"- other hours of the day: {outage['kept_hours']}, rentals per hour {outage['kept_min']:.0f}"
             f"-{outage['kept_max']:.0f} (hourly values of the day before and after: london_outage_hours.csv)")
    L.append("- test windows of 2025 entirely on that day (no scored hour left): "
             + ", ".join(f"{H} h: {n}" for H, n in outage["folds_without_scored_hour"].items()))
    L += climate_lines(cl, dm)
    from config import REPETITION_SEED_STEP
    max_fold = 8736 // min(HORIZONS) - 1
    import json
    seeds = json.loads((ROOT / "results" / "seeds.json").read_text())["repetitions"]
    ws = [seeds[r]["weather_seed"] for r in sorted(seeds)]
    gap = min(abs(a - b) for i, a in enumerate(ws) for b in ws[i + 1:])
    L.append("\n## Appendix B, Appendix D: seeds (results/seeds.json, forecasting/draw_seeds.py)\n")
    for r in sorted(seeds):
        L.append(f"- repetition {r}: model seed {seeds[r]['model_seed']:,}, weather seed {seeds[r]['weather_seed']:,}")
    from weather.weather_processor import city_seed_term
    terms = {c: city_seed_term(c) for c in CITIES}
    L.append(f"- seed of a test window = weather seed s_r + 10,000 h + k + city term "
             f"(forecasting/weather/weather_processor.py); largest fold index k = {max_fold:,}; largest offset "
             f"10,000 x 168 + {max_fold:,} = {10000 * 168 + max_fold:,}; smallest distance between the weather seeds "
             f"{gap:,} >= {REPETITION_SEED_STEP:,}: no collisions within a city")
    L.append("- city term = 10,000,000 x (CRC32 of the city name mod 1000): "
             + ", ".join(f"{c} {t:,}" for c, t in terms.items())
             + " (the cities draw different random numbers)")
    allseeds = [s_ + 10000 * h + k + t for s_ in ws for t in terms.values() for h in HORIZONS
                for k in range(8736 // h)]
    L.append(f"- all test-window seeds of the three repetitions and cities distinct: {len(set(allseeds)) == len(allseeds)}")
    # distance between the weather point of the bike data and the reference point of the forecast errors
    sys.path.insert(0, str(ROOT / "data" / "provenance" / "recent"))
    import build_recent_data as B
    import weather.nwp.analyze_nwp_errors as A
    L.append("\n## Section 3.3: distance between the observed-weather point and the error reference point\n")
    for c in CITIES:
        (la1, lo1), (la2, lo2) = B.WEATHER_POINT[c.replace("_2024_2025", "")], (A.CITIES[c]["lat"], A.CITIES[c]["lon"])
        p1, p2, dl = np.radians(la1), np.radians(la2), np.radians(lo2 - lo1)
        km = 6371.0 * 2 * np.arcsin(np.sqrt(np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2))
        L.append(f"- {LABEL[c]}: {km:.1f} km")
    sf = ROOT / "results" / "weather_validation" / "scale_factor_tqw.csv"
    L.append("\n## Section 3.3, Appendix B.1: real / simulated error size\n")
    L.append(f"- from {sf.relative_to(ROOT)} (forecasting/weather/nwp/scale_factor_real_vs_sim.py)"
             + (": present" if sf.exists() else ": NOT FOUND, run that script"))
    (OUT / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nWritten to {OUT.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
