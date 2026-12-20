"""
Numbers of the results section and the detailed-results appendix of the revision ,
from the fold results, with the data, MASE scale (weekly seasonal naive), outage rule and bootstrap of
load_results.py and the model families and scenarios (S1-S6) of model_variants.py.

Writes to results/tables/:
  comparisons.csv   every comparison the paper reports (RQ1-RQ3), over all 12 tasks, per horizon and per
                    city: % change of MASE (geometric mean of the task ratios), 95 % CI, win rate (all tasks
                    only); 'difference' rows: change of the first comparison minus change of the second, in
                    percentage points, computed in every resample
  task_metrics.csv  MASE, MAE, RMSE, sMAPE per model family, scenario, city and horizon (run_id = model name in the results; mean over the folds
                    of each seed, then over the seeds)
  ranking.csv       per scenario (S1, S2, S3, S4): geometric mean of MASE and sMAPE over the 12 tasks and the skill
                    score against SNaive (weekly seasonal naive; % lower MASE), with 95 % CI
  by_horizon.csv    geometric mean of MASE over the three cities per family, scenario and horizon
  by_city.csv       geometric mean over the four horizons of MASE, MAE and RMSE per family, scenario and city
  report.md         all of the above in readable form
TabPFN-TS = TabPFN-3.5 (load_results.TABPFN_TS); the 'Version' rows compare it with TabPFN-2.5.
Model-version check with TabPFN-2.5 as TabPFN-TS (own directory):
  TABPFN_TS=2.5 python analysis/tables.py --out results/tables_tabpfn25
Run from the repository root (laptop; a few minutes):
  python analysis/tables.py              B = 10,000 resamples (final numbers)
  python analysis/tables.py --boot 1000  quick look
Negative % = lower MASE than the comparator (or than without covariates); positive loss = higher MASE with
forecast weather than with observed weather.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_results import BLOCK_WEEKS, TABPFN_TS, boot_weights, load, week_sums  # noqa: E402
from model_variants import ALL_SC, CITY, FAM  # noqa: E402

T, XD, XTS, SN = "TabPFN-TS", "XGBoost (direct)", "XGBoost-TS", "SNaive"
ERRS = ["S4", "S5", "S6"]
# model-version check (only with TABPFN_TS=3.5): TabPFN-TS (TabPFN-3.5) against the same pipeline with
# TabPFN-2.5 (results appendix_2184h_rep<r>); not part of the tables of FAM (ranking, task metrics)
V25 = "TabPFN-2.5"
VERSION_FAM = {V25: {s: ("TabPFN_CalFix" + m[0][len(FAM[T]["S3"][0]):], m[1]) for s, m in FAM[T].items()}} \
    if TABPFN_TS == "3.5" else {}
FAMS = {**FAM, **VERSION_FAM}


def comparisons():
    """(group, name, a, b): a and b are (family, scenario); 'difference' rows: (group, name, c1, c2) with
    c1, c2 the names of two comparisons."""
    C = [("RQ1", "TabPFN-TS vs XGBoost (direct), S1", (T, "S1"), (XD, "S1")),
         ("RQ1", "TabPFN-TS vs XGBoost-TS, S1", (T, "S1"), (XTS, "S1"))]
    for fam in ("ARIMA", "Prophet", "NeuralProphet", "SARIMAX", SN):
        C.append(("RQ1", f"TabPFN-TS vs {fam}, S1", (T, "S1"), (fam, "S1")))
    for s in ("S2", "S3"):
        for fam in (T, XD, XTS, "NeuralProphet", "SARIMAX", "Prophet"):
            if s in FAM[fam]:
                C.append(("RQ2", f"{fam}, {s} vs S1 (gain)", (fam, s), (fam, "S1")))
        C.append(("RQ2", f"difference gain {s}: TabPFN-TS minus XGBoost (direct)",
                  f"{T}, {s} vs S1 (gain)", f"{XD}, {s} vs S1 (gain)"))
        C.append(("RQ2", f"difference gain {s}: TabPFN-TS minus XGBoost-TS",
                  f"{T}, {s} vs S1 (gain)", f"{XTS}, {s} vs S1 (gain)"))
        for fam in (XD, XTS, "SARIMAX", "NeuralProphet", "Prophet", SN):
            b = (fam, s) if s in FAM[fam] else (fam, "S1") if fam == SN else None
            if b:
                C.append(("RQ2", f"TabPFN-TS vs {fam}, {s}", (T, s), b))
    # holiday and season on top of the weather (observed weather): all covariates against weather only
    for fam in (T, XD, XTS, "NeuralProphet", "SARIMAX", "Prophet"):
        if "S2" in FAM[fam] and "S3" in FAM[fam]:
            C.append(("RQ2", f"{fam}, S3 vs S2 (holiday and season)", (fam, "S3"), (fam, "S2")))
    for s in ERRS:
        for fam in (T, XD, XTS, "SARIMAX", "NeuralProphet", "Prophet"):
            if s in FAM[fam]:
                C.append(("RQ3", f"{fam}, {s} vs S3 (loss)", (fam, s), (fam, "S3")))
        C.append(("RQ3", f"difference loss {s}: TabPFN-TS minus XGBoost (direct)",
                  f"{T}, {s} vs S3 (loss)", f"{XD}, {s} vs S3 (loss)"))
        for fam in (T, XD, XTS, "NeuralProphet", "SARIMAX", "Prophet"):
            if s in FAM[fam]:
                C.append(("RQ3", f"{fam}, {s} vs S1 (gain)", (fam, s), (fam, "S1")))
        C.append(("RQ3", f"difference gain {s}: TabPFN-TS minus XGBoost (direct)",
                  f"{T}, {s} vs S1 (gain)", f"{XD}, {s} vs S1 (gain)"))
        for fam in (XD, XTS, "SARIMAX", "NeuralProphet", "Prophet", SN):
            b = (fam, s) if s in FAM[fam] else (fam, "S1") if fam == SN else None
            if b:
                C.append(("RQ3", f"TabPFN-TS vs {fam}, {s}", (T, s), b))
        C.append(("RQ3", f"TabPFN-TS {s} vs XGBoost (direct) S3", (T, s), (XD, "S3")))
        C.append(("RQ3", f"TabPFN-TS {s} vs XGBoost (direct) S1", (T, s), (XD, "S1")))
    for s in (FAMS.get(V25) or {}):
        C.append(("Version", f"TabPFN-TS vs {V25}, {s}", (T, s), (V25, s)))
    return C


def log_ratio(ws, W, a, b, tasks):
    """Per task: log MASE ratio a/b (point) and its resampled values [B]; tasks present in both."""
    pt, bt, used = [], [], []
    for c, h in tasks:
        ka, kb = (c, h) + a, (c, h) + b
        if ka not in ws or kb not in ws:
            continue
        (sa, na), (sb, nb) = ws[ka], ws[kb]
        pt.append(np.log((sa.sum() / na.sum()) / (sb.sum() / nb.sum())))
        with np.errstate(invalid="ignore", divide="ignore"):
            bt.append(np.log(((W[c] @ sa) / (W[c] @ na)) / ((W[c] @ sb) / (W[c] @ nb))))
        used.append((c, h))
    return np.array(pt), (np.vstack(bt) if bt else None), used


def summarize(pt, bt):
    g = 100 * (np.exp(pt.mean()) - 1)
    gb = 100 * (np.exp(np.nanmean(bt, axis=0)) - 1)
    return g, gb


def run(ws, W, scopes, keep=None):
    """keep: dict that receives the resampled changes [B] of each (comparison, scope) (ci_checks.py)."""
    rows, boots = [], {}
    for group, name, a, b in comparisons():
        for scope, tasks in scopes.items():
            if isinstance(a, str):                      # difference of two comparisons
                if (a, scope) not in boots or (b, scope) not in boots:
                    continue
                (ga, gba, ta), (gb_, gbb, tb) = boots[(a, scope)], boots[(b, scope)]
                if ta != tb:                            # only on the same tasks
                    continue
                g, gbv, n, win = ga - gb_, gba - gbb, len(ta), np.nan
            else:
                ma, mb = FAMS[a[0]].get(a[1]), FAMS[b[0]].get(b[1])
                if not ma or not mb:
                    continue
                pt, bt, used = log_ratio(ws, W, ma, mb, tasks)
                if not used:
                    continue
                g, gbv = summarize(pt, bt)
                boots[(name, scope)] = (g, gbv, used)
                n, win = len(used), 100 * np.mean(np.where(pt < 0, 1.0, np.where(pt == 0, 0.5, 0.0)))
            if keep is not None:
                keep[(name, scope)] = (g, gbv)
            lo, hi = np.nanpercentile(gbv, [2.5, 97.5])
            rows.append(dict(group=group, comparison=name, scope=scope, n_tasks=n, change_pct=g,
                             ci_low=lo, ci_high=hi, win_rate=win))
    return pd.DataFrame(rows)


def geo(x):
    x = np.asarray(x, float)
    return float(np.exp(np.log(x).mean())) if len(x) else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--results", default="results")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--block", type=int, default=BLOCK_WEEKS)
    ap.add_argument("--out", default="results/tables")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    models = sorted({m for sc in FAMS.values() for m, _ in sc.values()})
    d = load(Path(a.results), models=models, scenarios=ALL_SC, extra=("RMSE", "sMAPE"))
    cities = [c for c in CITY if c in set(d.dataset)]
    horizons = sorted(d.horizon.astype(int).unique())
    tasks = [(c, h) for c in cities for h in horizons]
    scopes = {"all": tasks, **{f"{h} h": [(c, h) for c in cities] for h in horizons},
              **{CITY[c]: [(c, h) for h in horizons] for c in cities}}

    # metrics per task: mean over the folds of each seed, then over the seeds
    t = (d.groupby(["rep", "dataset", "horizon", "model", "weather_scenario"])[["MASE", "MAE", "RMSE", "sMAPE"]]
         .mean().groupby(["dataset", "horizon", "model", "weather_scenario"]).mean().reset_index())
    tm = []
    for fam, sc in FAM.items():
        for s, (m, w) in sc.items():
            g = t[(t.model == m) & (t.weather_scenario == w)].copy()
            g.insert(0, "scenario", s); g.insert(0, "family", fam)
            tm.append(g)
    tm = pd.concat(tm, ignore_index=True)
    tm["city"] = tm.dataset.map(CITY)
    tm.drop(columns=["dataset"]).rename(columns={"model": "run_id"}).to_csv(out / "task_metrics.csv", index=False)
    byh = (tm.groupby(["family", "scenario", "horizon"]).agg(MASE=("MASE", geo), n_cities=("city", "size"))
           .reset_index())
    byh.to_csv(out / "by_horizon.csv", index=False)
    byc = (tm.groupby(["family", "scenario", "city"]).agg(MASE=("MASE", geo), MAE=("MAE", geo), RMSE=("RMSE", geo),
                                                          n_horizons=("horizon", "size")).reset_index())
    byc.to_csv(out / "by_city.csv", index=False)

    ws = week_sums(d)
    W = boot_weights(sorted(d.dataset.unique()), a.boot, block=a.block)
    comp = run(ws, W, scopes)
    comp.to_csv(out / "comparisons.csv", index=False)

    rk = []
    for s in ("S1", "S2", "S3", "S4"):
        for fam, sc in FAM.items():
            key = s if s in sc else None
            if key is None:
                continue
            g = tm[(tm.family == fam) & (tm.scenario == key)]
            row = dict(scenario=s, family=fam, n_tasks=len(g), MASE=geo(g.MASE), sMAPE=geo(g.sMAPE))
            if fam != SN:
                pt, bt, used = log_ratio(ws, W, sc[key], FAM[SN]["S1"], tasks)
                if used:
                    v, vb = summarize(pt, bt)
                    lo, hi = np.nanpercentile(vb, [2.5, 97.5])
                    row.update(skill_pct=-v, skill_ci_low=-hi, skill_ci_high=-lo)
            rk.append(row)
    rk = pd.DataFrame(rk).sort_values(["scenario", "MASE"])
    rk.to_csv(out / "ranking.csv", index=False)

    L = [f"# Paper tables, this study ({a.boot:,} resamples of {a.block}-week blocks)\n",
         "## Comparisons (% change of MASE [95 % CI]; difference rows in points)\n"]
    for (grp, name), g in comp.groupby(["group", "comparison"], sort=False):
        cells = [f"{r.scope}: {r.change_pct:+.1f} [{r.ci_low:+.1f}, {r.ci_high:+.1f}]"
                 + (f" (n={r.n_tasks})" if r.scope == "all" and r.n_tasks != len(tasks) else "")
                 + (f", wins {r.win_rate:.0f} %" if r.scope == "all" and np.isfinite(r.win_rate) else "")
                 for r in g.itertuples()]
        L.append(f"- {grp} | {name}: " + "; ".join(cells))
    L.append("\n## Ranking (geometric mean over the tasks; skill vs SNaive, the weekly seasonal naive forecast)\n")
    for r in rk.itertuples():
        sk = f", skill {r.skill_pct:+.1f} [{r.skill_ci_low:+.1f}, {r.skill_ci_high:+.1f}]" \
            if "skill_pct" in rk and np.isfinite(r.skill_pct) else ""
        L.append(f"- {r.scenario} {r.family}: MASE {r.MASE:.3f}, sMAPE {r.sMAPE:.1f}, tasks {r.n_tasks}{sk}")
    L.append("\n## MASE by horizon (geometric mean over the cities)\n")
    L.append(byh.pivot_table(index=["family", "scenario"], columns="horizon", values="MASE")
             .round(3).to_string())
    L.append("\n## By city (geometric mean over the horizons)\n")
    L.append(byc.round(3).to_string(index=False))
    (out / "report.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nWritten to {out}/")


if __name__ == "__main__":
    main()
