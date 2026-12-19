"""
Core comparison of the revision (this study: 2024-2025 data, evaluation year 2025, 91-day history):
TabPFN-TS against direct XGBoost and XGBoost-TS, with all covariates and with none, observed weather
(clean_only) and simulated forecast weather at the measured error size (degraded).

Reads results/detailed_results_master_r1y25mae_2184h_rep<r>.csv and, for TabPFN-TS, r1y25t35_2184h_rep<r>.csv
(TabPFN-3.5; TABPFN_TS=2.5: r1y25_2184h_rep<r>, TabPFN-2.5)
(one row per fold; every repetition found; see VERSIONS) and
writes to --out (run_all: <output folder>/core/):
  status.csv          which model / city / horizon / scenario / repetition is there (and how many folds)
  mase_tasks.csv      MASE per task (city x horizon), model, scenario: mean over repetitions, min, max
  comparisons.csv     TabPFN-TS vs each XGBoost version: % change of MASE (geometric mean of the task ratios
                      over the tasks present in both), win rate, both per repetition and on the mean over
                      repetitions (each test window's MASE averaged over the repetitions before resampling),
                      with 95 % bootstrap CIs (B circular moving-block resamples of the 52 weeks of 2025,
                      blocks of 4 weeks; one draw for all cities, models, horizons and scenarios)
  covariate_gain.csv  MASE with covariates / without, per model and scenario (same CIs)
  lag1_check.csv      lag-1 correlation of the weekly MASE difference TabPFN-TS - XGBoost (why blocks are used)
  repetition_spread.csv  geometric mean of the task MASE per model and repetition
  report.md           the headline numbers in words
Works with partial results: every number states how many of the 12 tasks and which repetitions it uses.
MASE is scaled by the in-sample MAE of the WEEKLY seasonal naive (lag 168) of each fold's lookback window:
the runs store MASE with the daily naive (lag 24), weekly_scale.py rescales it (checked fold by fold).

Run from the repository root (laptop or cluster; seconds to a few minutes):
  python analysis/load_results.py               B = 10,000 resamples
  python analysis/load_results.py --boot 1000   quick look
  python analysis/load_results.py --block 1     independent weeks (check)
Negative % change = TabPFN-TS has the lower error. Win rate = share of tasks in which TabPFN-TS has the
lower MASE (ties count half). A CI that excludes 0 % (change) or 50 % (win rate) is significant at the 5 %
level; the CIs are not adjusted for multiple comparisons (no p-values, no Holm correction).
"""
import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from weekly_scale import to_weekly  # noqa: E402

WEEK_H = 168
N_WEEKS = 52
# TabPFN-TS of the revision: TabPFN-3.5 ("TabPFN35T_CalFix*", results r1y25t35_2184h_rep<r>, slurm/run_experiments.sh
# y25_t35). TABPFN_TS=2.5: the same analysis with TabPFN-2.5 ("TabPFN_CalFix*", r1y25_2184h_rep<r>), the
# model-version check (write it to its own --out directory).
TABPFN_TS = os.environ.get("TABPFN_TS", "3.5")
TABPFN_PREFIX = {"3.5": "TabPFN35T_CalFix", "2.5": "TabPFN_CalFix"}[TABPFN_TS]
TABPFN = {"all": TABPFN_PREFIX, "none": TABPFN_PREFIX + "_NoWeather"}
TABPFN_25 = {"all": "TabPFN_CalFix", "none": "TabPFN_CalFix_NoWeather"}
# calendar encoding as released in tabpfn-time-series 1.0.9 (robustness check of the same model version:
# TabPFN-3.5 "TabPFN35T*", results r1y25t35, slurm/run_experiments.sh y25_t35 with Y25_PHASE=calenc, seed 42 only;
# TabPFN-2.5 "TabPFN*", r1y25). Compared on the repetitions the released-encoding runs have.
TABPFN_RELEASED = {"3.5": {"all": "TabPFN35T", "none": "TabPFN35T_NoWeather"},
                   "2.5": {"all": "TabPFN", "none": "TabPFN_NoWeather"}}[TABPFN_TS]
XGB = {"XGBoost_Direct": {"all": "XGBoost_Direct", "none": "XGBoost_Direct_NoWeather"},
       "XGBoost_TS": {"all": "XGBoost_TS_CalFix", "none": "XGBoost_TS_CalFix_NoWeather"}}
CORE_MODELS = sorted({*TABPFN.values(), *TABPFN_25.values(), *TABPFN_RELEASED.values(), *(m for d in XGB.values() for m in d.values())})
SCENARIOS = ["clean_only", "degraded"]
# Block length of the week bootstrap: the weekly MASE differences have a lag-1 correlation of
# 0.06-0.31 (lag1_check.csv), so blocks of 4 consecutive weeks (about one month) are drawn.
BLOCK_WEEKS = 4
SC_LABEL = {"clean_only": "observed weather", "degraded": "forecast weather (errors x1)"}


# r1y25mae: XGBoost and NeuralProphet trained with absolute error (TRAIN_LOSS=mae). r1y25: the TabPFN-2.5
# runs; only its TabPFN (and other non-XGBoost, non-NeuralProphet) rows are used, its XGBoost rows (squared
# error) are dropped. A model found in both: the r1y25mae rows.
# r1y25t35: TabPFN-3.5 runs (slurm/run_experiments.sh y25_t35).
VERSIONS = [("r1y25t35", True), ("r1y25mae", True), ("r1y25base", True), ("r1y25", False), ("r1y25perh", True), ("r1y25perhL", True),
            ("r1y25covL", True), ("r1y25cov", True)]
# r1y25cov after r1y25covL: a run that exists on both machines (SARIMAX_NC/_WO at 6 h, London and Washington)
# is taken from the cluster (the later version wins in load)
# r1y25cov(L): the covariate variants SARIMAX_NC/_WO, NeuralProphet_WO, Prophet with covariates and _WO,
# tuned per horizon, all four horizons (cluster: slurm/cov_submit.sh; L: second machine, same settings)
# r1y25perh: ARIMA, SARIMAX, Prophet and NeuralProphet at 6, 48 and 168 h with the tuning of that horizon
# (slurm/run_experiments.sh y25_stat_perh); they replace these models' rows at 6, 48 and 168 h of the other versions
# (tuned at 24 h) wherever they exist (same repetition, city, model, horizon).
PERH_MODELS = ("ARIMA", "SARIMAX", "Prophet", "NeuralProphet")   # r1y25base: baselines run on a second machine
SQUARED_LOSS_MODELS = ("XGBoost", "NeuralProphet")


# Hours not scored in addition to the imputed hours (data outages with a few trips per hour, which the
# 3-hour no-trip rule does not catch): London, 5 Aug 2025 (0-115 rentals per hour instead of hundreds to
# thousands; 01:00-08:00 are imputed already). Rescored from the hourly forecasts files
# (forecasts_<city>_<version>.csv): MASE = MAE over the remaining observed hours / the fold's scale
# (MAE / MASE of the stored fold), so the scale (lookback window) is unchanged.
# Also not scored: the repeated autumn clock hour of 2025 (end of daylight saving time). The data have one
# record for it with the trips of BOTH clock hours (data/provenance/recent/build_recent_data.py), about twice
# the normal count: London 26 Oct 2025 01:00, Washington 2 Nov 2025 01:00 (Seoul: no daylight saving).
OUTAGES = {"london_2024_2025": [("2025-08-05 00:00", "2025-08-05 23:00"), ("2025-10-26 01:00", "2025-10-26 01:00")],
           "washington_2024_2025": [("2025-11-02 01:00", "2025-11-02 01:00")]}


def exclude_outages(d: pd.DataFrame, results_dir: Path, version: str) -> pd.DataFrame:
    for city, spans in OUTAGES.items():
        f = results_dir / f"forecasts_{city}_{version}_2184h_rep{int(d.rep.iloc[0])}.csv"
        hit = d.dataset == city
        if not hit.any():
            continue
        if not f.exists():
            print(f"WARNING: {f.name} not found: the excluded {city} hours (outage, autumn clock hour) are still scored in {version} "
                  f"rep {int(d.rep.iloc[0])}")
            continue
        keep = []
        for chunk in pd.read_csv(f, usecols=["model", "horizon", "weather_scenario", "fold", "datetime", "y_true",
                                             "y_pred", "observed"], parse_dates=["datetime"], chunksize=2_000_000):
            out = np.zeros(len(chunk), dtype=bool)
            for a, b in spans:
                out |= ((chunk.datetime >= pd.Timestamp(a)) & (chunk.datetime <= pd.Timestamp(b))).to_numpy()
            keys = chunk.loc[out, ["model", "horizon", "weather_scenario", "fold"]].drop_duplicates()
            if len(keys):
                c = chunk.merge(keys, on=["model", "horizon", "weather_scenario", "fold"])
                c["scored"] = c.observed.astype(bool) & ~c.datetime.between(*map(pd.Timestamp, spans[0]))
                for a, b in spans[1:]:
                    c["scored"] &= ~c.datetime.between(pd.Timestamp(a), pd.Timestamp(b))
                err = (c.y_true - c.y_pred).abs()
                c["ae"] = err.where(c.scored)
                c["se"] = (err ** 2).where(c.scored)
                den = (c.y_true.abs() + c.y_pred.abs()) / 2           # sMAPE as in evaluation/metrics.py
                c["sm"] = (100 * err / den.where(den > 0)).fillna(0).where(c.scored)
                keep.append(c.groupby(["model", "horizon", "weather_scenario", "fold"])
                            .agg(MAE_new=("ae", "mean"), MSE_new=("se", "mean"), SM_new=("sm", "mean")).reset_index())
        if not keep:
            continue
        new = pd.concat(keep).drop_duplicates(["model", "horizon", "weather_scenario", "fold"], keep="last")
        new["dataset"] = city
        d = d.merge(new, on=["dataset", "model", "horizon", "weather_scenario", "fold"], how="left")
        m = d.MAE_new.notna() | d.set_index(["dataset", "model", "horizon", "weather_scenario", "fold"]).index.isin(
            new.set_index(["dataset", "model", "horizon", "weather_scenario", "fold"]).index)
        d.loc[m, "MASE"] = d.loc[m, "MAE_new"] / (d.loc[m, "MAE"] / d.loc[m, "MASE"])   # NaN: no scored hour left
        if "RMSE" in d:
            d.loc[m, "RMSE"] = np.sqrt(d.loc[m, "MSE_new"])
        if "sMAPE" in d:
            d.loc[m, "sMAPE"] = d.loc[m, "SM_new"]
        d.loc[m, "MAE"] = d.loc[m, "MAE_new"]
        d = d.drop(columns=["MAE_new", "MSE_new", "SM_new"])
    return d


def load(results_dir: Path, models=None, scenarios=None, extra=()) -> pd.DataFrame:
    """All fold rows of this study (models: default CORE_MODELS; scenarios: default SCENARIOS; extra: further
    metric columns to read, e.g. ("RMSE", "sMAPE"), rescored without the outage hours like MAE and MASE)."""
    models, scenarios = models or CORE_MODELS, scenarios or SCENARIOS
    parts = []
    for version, mae_loss in VERSIONS:
        for f in sorted(results_dir.glob(f"detailed_results_master_{version}_2184h_rep*.csv*")):
            if f.name.endswith(".lock"):      # lock files of running jobs
                continue
            rep = int(re.search(r"_rep(\d+)\.csv", f.name).group(1))
            d = pd.read_csv(f, usecols=lambda c: c in {"dataset", "model", "horizon", "weather_scenario", "fold",
                                                       "MASE", "MAE", "model_uses_covariates", *extra})
            d["rep"] = rep
            d = to_weekly(d)          # MASE scaled by the weekly seasonal naive (weekly_scale.py)
            d = exclude_outages(d, results_dir, version)
            if not mae_loss:
                d = d[~d.model.str.startswith(SQUARED_LOSS_MODELS)]
            d["rep"], d["mae_version"], d["version"] = rep, mae_loss, version
            parts.append(d)
    if not parts:
        raise SystemExit(f"No detailed_results_master_r1y25[mae]_2184h_rep*.csv in {results_dir}")
    d = pd.concat(parts, ignore_index=True)
    perh = d.version.str.startswith("r1y25perh")   # r1y25perhL: the same runs on a second machine
    if perh.any():
        k = ["rep", "dataset", "model", "horizon"]
        have = set(map(tuple, d.loc[perh, k].drop_duplicates().values))
        stat = d.model.str.startswith(PERH_MODELS) & (d.horizon.astype(int) != 24) & ~perh
        d = d[~(stat.to_numpy() & np.array([tuple(x) in have for x in d[k].values]))]
        d = d[~(d.version.str.startswith("r1y25perh") & (d.horizon.astype(int) == 24))]
    newer = set(map(tuple, d.loc[d.mae_version, ["rep", "dataset", "model"]].drop_duplicates().values))
    d = d[d.mae_version.to_numpy() | np.array([tuple(x) not in newer for x in d[["rep", "dataset", "model"]].values])]
    d = d[d.model.isin(models) & d.weather_scenario.isin(scenarios)]
    d = d.drop_duplicates(["rep", "dataset", "model", "horizon", "weather_scenario", "fold"], keep="last")
    # models without covariates: one result serves both weather scenarios (as in the paper)
    nocov = d[~d.model_uses_covariates.astype(bool) & (d.weather_scenario == "clean_only")]
    extras = []
    for sc in [s for s in scenarios if s != "clean_only"]:
        have = set(map(tuple, d[["rep", "dataset", "model", "horizon"]][d.weather_scenario == sc].values))
        extra = nocov[[tuple(x) not in have for x in nocov[["rep", "dataset", "model", "horizon"]].values]].copy()
        extra["weather_scenario"] = sc
        extras.append(extra)
    d = pd.concat([d, *extras], ignore_index=True)
    d = d[np.isfinite(d.MASE)]                                   # folds without scored hours
    d["week"] = (d.fold.astype(int) * d.horizon.astype(int)) // WEEK_H
    return d


def week_sums(d: pd.DataFrame):
    """{(city, horizon, model, scenario): (sum of fold MASE per week [52], folds per week [52])} on the
    mean over the repetitions present for that fold."""
    m = d.groupby(["dataset", "horizon", "model", "weather_scenario", "fold", "week"], as_index=False).MASE.mean()
    out = {}
    for key, g in m.groupby(["dataset", "horizon", "model", "weather_scenario"]):
        s = np.bincount(g.week, weights=g.MASE, minlength=N_WEEKS)[:N_WEEKS]
        n = np.bincount(g.week, minlength=N_WEEKS)[:N_WEEKS].astype(float)
        out[key] = (s, n)
    return out


def boot_weights(cities, B, seed=2026, block=BLOCK_WEEKS):
    """Circular moving-block bootstrap of the 52 weeks: 52 / block blocks of `block` consecutive weeks
    (start drawn uniformly, wrapping from week 52 to week 1), so the correlation between neighbouring weeks
    (lag1_check.csv) is kept inside each block; block=1 draws the weeks independently. One draw per
    resample, used for ALL cities: the three evaluation years are the same 52 calendar weeks of 2025
    (week w of every city = the same dates), so the cities are resampled jointly and a comparison pooled
    over cities keeps their dependence (common weather, holidays). Returns how often each week is drawn."""
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(N_WEEKS / block))
    starts = rng.integers(0, N_WEEKS, size=(B, n_blocks))
    idx = ((starts[:, :, None] + np.arange(block)) % N_WEEKS).reshape(B, -1)[:, :N_WEEKS]
    w = np.zeros((B, N_WEEKS))
    np.add.at(w, (np.repeat(np.arange(B), N_WEEKS), idx.ravel()), 1.0)
    return {c: w for c in cities}


def lag1_weekly_difference(ws, a_model, b_model, scenario):
    """Median over the tasks of the lag-1 correlation of the weekly MASE difference a - b (mean fold MASE of
    each week), the check of the independent week bootstrap. Also returns the per-task values."""
    vals = {}
    for (c, h, mo, sc), (sa, na) in ws.items():
        if mo != a_model or sc != scenario or (c, h, b_model, sc) not in ws:
            continue
        sb, nb = ws[(c, h, b_model, sc)]
        ok = (na > 0) & (nb > 0)
        diff = np.where(ok, sa / np.where(na > 0, na, 1) - sb / np.where(nb > 0, nb, 1), np.nan)
        x, y = diff[:-1], diff[1:]
        k = np.isfinite(x) & np.isfinite(y)
        if k.sum() > 3:
            vals[(c, h)] = float(np.corrcoef(x[k], y[k])[0, 1])
    return (float(np.median(list(vals.values()))) if vals else np.nan), vals


def rep_spread(d, model, scenario):
    """Geometric mean of the task MASE over the 12 tasks, per repetition (tasks present in every repetition)."""
    t = d[(d.model == model) & (d.weather_scenario == scenario)].groupby(["rep", "dataset", "horizon"]).MASE.mean()
    if t.empty:
        return {}
    tab = t.unstack("rep").dropna()
    return {int(r): float(np.exp(np.log(tab[r]).mean())) for r in tab.columns} if len(tab) else {}


def compare(ws, W, a_model, b_model, scenario_a, scenario_b=None):
    """Geometric mean over the common tasks of MASE(a)/MASE(b), win rate of a, with bootstrap CIs."""
    scenario_b = scenario_b or scenario_a
    tasks = sorted({(c, h) for (c, h, mo, s) in ws if mo == a_model and s == scenario_a}
                   & {(c, h) for (c, h, mo, s) in ws if mo == b_model and s == scenario_b})
    if not tasks:
        return None
    logr, logr_b, win, win_b = [], [], [], []
    for c, h in tasks:
        sa, na = ws[(c, h, a_model, scenario_a)]
        sb, nb = ws[(c, h, b_model, scenario_b)]
        ma, mb = sa.sum() / na.sum(), sb.sum() / nb.sum()
        logr.append(np.log(ma / mb)); win.append(1.0 if ma < mb else 0.5 if ma == mb else 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            ma_b = (W[c] @ sa) / (W[c] @ na); mb_b = (W[c] @ sb) / (W[c] @ nb)
        logr_b.append(np.log(ma_b / mb_b)); win_b.append(np.where(ma_b < mb_b, 1.0, np.where(ma_b == mb_b, 0.5, 0.0)))
    g = np.exp(np.mean(logr)) - 1
    gb = np.exp(np.nanmean(np.vstack(logr_b), axis=0)) - 1
    wr, wrb = float(np.mean(win)), np.mean(np.vstack(win_b), axis=0)
    lo, hi = np.nanpercentile(gb, [2.5, 97.5]); wlo, whi = np.percentile(wrb, [2.5, 97.5])
    return dict(n_tasks=len(tasks), change_pct=100 * g, ci_low=100 * lo, ci_high=100 * hi,
                win_rate=100 * wr, win_ci_low=100 * wlo, win_ci_high=100 * whi)


def per_rep(d, a_model, b_model, scenario):
    """% change per repetition (no bootstrap), to show the spread over the repetitions."""
    out = {}
    for r, g in d.groupby("rep"):
        t = g.groupby(["dataset", "horizon", "model", "weather_scenario"]).MASE.mean()
        try:
            a = t.xs((a_model, scenario), level=("model", "weather_scenario"))
            b = t.xs((b_model, scenario), level=("model", "weather_scenario"))
        except KeyError:
            continue
        common = a.index.intersection(b.index)
        if len(common):
            out[int(r)] = 100 * (np.exp(np.mean(np.log(a[common] / b[common]))) - 1)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--results", default="results")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--block", type=int, default=BLOCK_WEEKS, help="weeks per bootstrap block (1 = independent weeks)")
    ap.add_argument("--out", default="paper_check/core")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = load(Path(a.results))
    reps = sorted(d.rep.unique())

    st = (d.groupby(["model", "dataset", "horizon", "weather_scenario", "rep"]).fold.nunique()
          .rename("folds").reset_index())
    st.to_csv(out / "status.csv", index=False)

    t = d.groupby(["rep", "dataset", "horizon", "model", "weather_scenario"]).MASE.mean().reset_index()
    mt = (t.groupby(["dataset", "horizon", "model", "weather_scenario"]).MASE
          .agg(MASE="mean", MASE_min="min", MASE_max="max", n_reps="count").reset_index())
    mt.to_csv(out / "mase_tasks.csv", index=False)

    ws = week_sums(d)
    W = boot_weights(sorted(d.dataset.unique()), a.boot, block=a.block)
    rows, lines = [], []
    for sc in SCENARIOS:
        for xname, xm in XGB.items():
            for inp in ("all", "none"):
                r = compare(ws, W, TABPFN[inp], xm[inp], sc)
                if r is None:
                    continue
                pr = per_rep(d, TABPFN[inp], xm[inp], sc)
                rows.append(dict(scenario=sc, covariates=inp, tabpfn=TABPFN[inp], xgboost=xm[inp], **r,
                                 per_rep=";".join(f"rep{k}:{v:+.1f}%" for k, v in pr.items())))
    # robustness: the released calendar encoding, against the XGBoost versions and the corrected encoding of
    # the same model version (TABPFN), on the repetitions of the released-encoding runs only (seed 42)
    rel_reps = sorted(d.loc[d.model.isin(TABPFN_RELEASED.values()), "rep"].unique())
    if rel_reps:
        d_rel = d[d.rep.isin(rel_reps)]
        ws_rel = week_sums(d_rel)
        for sc in SCENARIOS:
            for inp in ("all", "none"):
                for other in [xm[inp] for xm in XGB.values()] + [TABPFN[inp]]:
                    r = compare(ws_rel, W, TABPFN_RELEASED[inp], other, sc)
                    if r is not None:
                        rows.append(dict(scenario=sc, covariates=inp, tabpfn=TABPFN_RELEASED[inp], xgboost=other, **r,
                                         per_rep=";".join(f"rep{k}:{v:+.1f}%" for k, v in
                                                          per_rep(d_rel, TABPFN_RELEASED[inp], other, sc).items())))
    if TABPFN != TABPFN_25:       # model-version check: TabPFN-3.5 against TabPFN-2.5, same pipeline
        for sc in SCENARIOS:
            for inp in ("all", "none"):
                r = compare(ws, W, TABPFN[inp], TABPFN_25[inp], sc)
                if r is not None:
                    rows.append(dict(scenario=sc, covariates=inp, tabpfn=TABPFN[inp], xgboost=TABPFN_25[inp], **r,
                                     per_rep=";".join(f"rep{k}:{v:+.1f}%" for k, v in
                                                      per_rep(d, TABPFN[inp], TABPFN_25[inp], sc).items())))
    cmp_df = pd.DataFrame(rows)
    cmp_df.to_csv(out / "comparisons.csv", index=False)

    grows = []
    for m_all, m_none in [(TABPFN["all"], TABPFN["none"])] + [(x["all"], x["none"]) for x in XGB.values()]:
        for sc in SCENARIOS:
            r = compare(ws, W, m_all, m_none, sc, "clean_only")
            if r is not None:
                grows.append(dict(model=m_all, scenario=sc, **r))
    gain = pd.DataFrame(grows)
    gain.to_csv(out / "covariate_gain.csv", index=False)

    lrows = []
    for sc in SCENARIOS:
        for xname, xm in XGB.items():
            for inp in ("all", "none"):
                med, per = lag1_weekly_difference(ws, TABPFN[inp], xm[inp], sc)
                if per:
                    lrows.append(dict(scenario=sc, tabpfn=TABPFN[inp], xgboost=xm[inp], n_tasks=len(per),
                                      median_lag1=med, min_lag1=min(per.values()), max_lag1=max(per.values())))
    lag = pd.DataFrame(lrows)
    lag.to_csv(out / "lag1_check.csv", index=False)
    srows = [dict(model=m, scenario=sc, **{f"rep{r}": v for r, v in rep_spread(d, m, sc).items()})
             for m in CORE_MODELS for sc in SCENARIOS]
    spread = pd.DataFrame([r for r in srows if len(r) > 2])
    spread.to_csv(out / "repetition_spread.csv", index=False)

    lines.append(f"# Core comparison , repetitions found: {', '.join(map(str, reps))}; "
                 f"{a.boot:,} resamples of {a.block}-week blocks (circular moving-block bootstrap)\n")
    lines.append("Negative % = TabPFN-TS has the lower MASE. Geometric mean of the task ratios; "
                 "[95 % CI]; win rate = share of tasks TabPFN-TS wins. n = tasks (of 12) in the number.\n")
    for _, r in cmp_df.iterrows():
        lines.append(f"- {SC_LABEL[r.scenario]}, {'all covariates' if r.covariates == 'all' else 'no covariates'}: "
                     f"{r.tabpfn} vs {r.xgboost}: {r.change_pct:+.1f} % [{r.ci_low:+.1f}, {r.ci_high:+.1f}], "
                     f"win rate {r.win_rate:.0f} % [{r.win_ci_low:.0f}, {r.win_ci_high:.0f}], n = {r.n_tasks}"
                     + (f"; per repetition {r.per_rep}" if r.per_rep else ""))
    lines.append("\n## Gain from the covariates (MASE with / without; negative = covariates help)\n")
    for _, r in gain.iterrows():
        lines.append(f"- {r.model}, {SC_LABEL[r.scenario]}: {r.change_pct:+.1f} % "
                     f"[{r.ci_low:+.1f}, {r.ci_high:+.1f}], n = {r.n_tasks}")
    lines.append("\n## Check of the week bootstrap: lag-1 correlation of the weekly MASE difference "
                 "(median over tasks [min, max]); the bootstrap blocks keep neighbouring weeks together\n")
    for _, r in lag.iterrows():
        lines.append(f"- {SC_LABEL[r.scenario]}: {r.tabpfn} - {r.xgboost}: {r.median_lag1:+.2f} "
                     f"[{r.min_lag1:+.2f}, {r.max_lag1:+.2f}], n = {r.n_tasks}")
    lines.append("\n## Spread over the repetitions: geometric mean of the task MASE per repetition\n")
    for _, r in spread.iterrows():
        reps_ = {k: v for k, v in r.items() if str(k).startswith("rep") and pd.notna(v)}
        lines.append(f"- {r.model}, {SC_LABEL[r.scenario]}: " + ", ".join(f"{k} {v:.3f}" for k, v in reps_.items())
                     + (f" (range {min(reps_.values()):.3f}-{max(reps_.values()):.3f})" if reps_ else ""))
    missing = [(m, s) for m in CORE_MODELS for s in SCENARIOS
               if not ((mt.model == m) & (mt.weather_scenario == s)).any()]
    if missing:
        lines.append("\n## Not there yet\n")
        lines += [f"- {m}, {s}" for m, s in missing]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWritten to {out}/")


if __name__ == "__main__":
    main()
