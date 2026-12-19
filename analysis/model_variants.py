"""
Figures and a summary table of this study (revision) from the results that exist so far.
Works with partial results: every panel uses what is there and states how many of the 12 tasks
(3 cities x 4 horizons) and which repetitions (seeds) it uses.

Scenarios: S1 no covariates; S2 weather only (observed); S3 weather + holiday/season (observed);
S4 S3 with simulated weather-forecast errors x1; S5 x1.5; S6 x2.

Reads results/detailed_results_master_{r1y25mae,r1y25base,r1y25}_2184h_rep<r>.csv (as load_results.py:
same versions, same outage rule, same bootstrap) and writes to results/paper_figures/ (PDF and PNG):
  fig_mase_by_horizon    MASE (mean over seeds) per city and horizon, S1 / S3 / S4, all models present
  fig_vs_xgboost         TabPFN-TS against direct XGBoost and XGBoost-TS: % change of MASE, 95 % CI, S1-S6
  fig_weather_errors     MASE change against S1 (no covariates) per model, S2-S6: how much of the gain from
                         the covariates is left when the weather has forecast errors
  summary.csv / summary.md   geometric mean of the task MASE per model and scenario, tasks and seeds used,
                         and the numbers behind the two CI figures
Run from the repository root (laptop; about a minute):
  python analysis/model_variants.py              B = 10,000 resamples
  python analysis/model_variants.py --boot 1000  quick look
MASE is scaled by the weekly seasonal naive (weekly_scale.py), whose forecast is the naive baseline.
Negative % = lower error than the comparator (TabPFN-TS vs XGBoost) or than without covariates (S1).
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.ticker  # noqa: E402
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_results import BLOCK_WEEKS, boot_weights, compare, load, week_sums  # noqa: E402
from load_results import TABPFN_PREFIX as TP  # noqa: E402

ALL_SC = ["clean_only", "degraded", "degraded_x150", "degraded_x200"]
ERR = {"S3": 0.0, "S4": 1.0, "S5": 1.5, "S6": 2.0}
# (model name in the results, weather scenario) per model family and scenario
FAM = {
    # TabPFN-3.5 (TABPFN_TS=2.5: TabPFN-2.5; load_results.TABPFN_PREFIX)
    "TabPFN-TS": dict(S1=(TP + "_NoWeather", "clean_only"), S2=(TP + "_WeatherOnly", "clean_only"),
                      S3=(TP, "clean_only"), S4=(TP, "degraded"),
                      S5=(TP, "degraded_x150"), S6=(TP, "degraded_x200")),
    "XGBoost (direct)": dict(S1=("XGBoost_Direct_NoWeather", "clean_only"),
                             S2=("XGBoost_Direct_WeatherOnly", "clean_only"),
                             S3=("XGBoost_Direct", "clean_only"), S4=("XGBoost_Direct", "degraded"),
                             S5=("XGBoost_Direct", "degraded_x150"), S6=("XGBoost_Direct", "degraded_x200")),
    "XGBoost-TS": dict(S1=("XGBoost_TS_CalFix_NoWeather", "clean_only"),
                       S2=("XGBoost_TS_CalFix_WeatherOnly", "clean_only"),
                       S3=("XGBoost_TS_CalFix", "clean_only"), S4=("XGBoost_TS_CalFix", "degraded"),
                       S5=("XGBoost_TS_CalFix", "degraded_x150"), S6=("XGBoost_TS_CalFix", "degraded_x200")),
    "SARIMAX": dict(S1=("SARIMAX_NoWeather", "clean_only"), S2=("SARIMAX_WeatherOnly", "clean_only"),
                    S3=("SARIMAX", "clean_only"), S4=("SARIMAX", "degraded"), S5=("SARIMAX", "degraded_x150"),
                    S6=("SARIMAX", "degraded_x200")),
    "NeuralProphet": dict(S1=("NeuralProphet_NoWeather", "clean_only"),
                          S2=("NeuralProphet_WeatherOnly", "clean_only"), S3=("NeuralProphet", "clean_only"),
                          S4=("NeuralProphet", "degraded"), S5=("NeuralProphet", "degraded_x150"),
                          S6=("NeuralProphet", "degraded_x200")),
    "ARIMA": dict(S1=("ARIMA", "clean_only")),
    # Prophet: the run ID "Prophet" is the univariate model (Prophet_NC); "Prophet_Covariates" = all covariates
    "Prophet": dict(S1=("Prophet", "clean_only"), S2=("Prophet_WeatherOnly", "clean_only"),
                    S3=("Prophet_Covariates", "clean_only"), S4=("Prophet_Covariates", "degraded"),
                    S5=("Prophet_Covariates", "degraded_x150"), S6=("Prophet_Covariates", "degraded_x200")),
    "SNaive": dict(S1=("Seasonal_Naive_Weekly", "clean_only")),
}
MAIN = ["TabPFN-TS", "XGBoost (direct)", "XGBoost-TS"]
COLOR = {"TabPFN-TS": "#C8553D", "XGBoost (direct)": "#2E6F95", "XGBoost-TS": "#6BAED6", "SARIMAX": "#4D9078",
         "NeuralProphet": "#8E6C8A", "ARIMA": "#9C9C9C", "Prophet": "#B8A04A", "Seasonal Naive (daily)": "#5A5A5A",
         "SNaive": "#5A5A5A"}
STYLE = {"SNaive": ":", "ARIMA": "--", "Prophet": "--"}
CITY = {"seoul_2024_2025": "Seoul", "london_2024_2025": "London", "washington_2024_2025": "Washington"}
SC_TXT = {"S1": "S1 no covariates", "S2": "S2 weather only", "S3": "S3 weather + holiday/season",
          "S4": "S4 forecast errors x1", "S5": "S5 errors x1.5", "S6": "S6 errors x2"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3, "pdf.fonttype": 42})


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)


def task_mase(d):
    """MASE per task (city, horizon), model, scenario: mean over the folds of each seed, then over the seeds."""
    t = d.groupby(["rep", "dataset", "horizon", "model", "weather_scenario"]).MASE.mean().reset_index()
    return (t.groupby(["dataset", "horizon", "model", "weather_scenario"])
            .agg(MASE=("MASE", "mean"), reps=("rep", lambda r: ",".join(map(str, sorted(r))))).reset_index())


def fig_by_horizon(tm, out, horizons, cities):
    rows = ["S1", "S3", "S4"]
    fig, axes = plt.subplots(len(rows), len(cities), figsize=(3.2 * len(cities), 2.4 * len(rows)),
                             sharex=True, sharey=True, squeeze=False)
    for i, s in enumerate(rows):
        for j, c in enumerate(cities):
            ax = axes[i, j]
            for fam, sc in FAM.items():
                if s not in sc:
                    continue
                m, w = sc[s]
                g = tm[(tm.dataset == c) & (tm.model == m) & (tm.weather_scenario == w)].sort_values("horizon")
                if g.empty:
                    continue
                ax.plot([horizons.index(h) for h in g.horizon], g.MASE, marker="o", ms=3.5,
                        lw=2.2 if fam in MAIN else 1.2, ls=STYLE.get(fam, "-"), color=COLOR[fam], label=fam)
            ax.set_xticks(range(len(horizons)), [f"{h} h" for h in horizons])
            ax.set_yscale("log")       # one scale for all panels; log: equal distances = equal % differences
            ax.axhline(1, color="k", lw=0.6, alpha=0.5)
            if i == 0:
                ax.set_title(CITY.get(c, c), fontweight="bold")
            if j == 0:
                ax.set_ylabel(f"{SC_TXT[s]}\nMASE")
    handles = {}
    for ax in axes.ravel():
        for h, l in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(l, h)
    fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=min(5, len(handles)), frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    ticks = [0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.5, 2, 3]
    lo, hi = axes[0, 0].get_ylim()
    axes[0, 0].set_yticks([t for t in ticks if lo <= t <= hi], [f"{t:g}" for t in ticks if lo <= t <= hi])
    axes[0, 0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.suptitle("MASE (weekly seasonal naive scale) per city and horizon (mean over the seeds; lower is better; same log scale in all panels)", y=1.0)
    save(fig, out, "fig_mase_by_horizon")


def ci_rows(ws, W):
    vs, gain = [], []
    for s in ["S1", "S2", "S3", "S4", "S5", "S6"]:
        a = FAM["TabPFN-TS"].get(s)
        for x in ("XGBoost (direct)", "XGBoost-TS"):
            b = FAM[x].get(s)
            if a and b:
                r = compare(ws, W, a[0], b[0], a[1], b[1])
                if r:
                    vs.append(dict(scenario=s, comparator=x, **r))
    for fam, sc in FAM.items():
        if "S1" not in sc:
            continue
        for s in ["S2", "S3", "S4", "S5", "S6"]:
            if s in sc:
                r = compare(ws, W, sc[s][0], sc["S1"][0], sc[s][1], sc["S1"][1])
                if r:
                    gain.append(dict(model=fam, scenario=s, **r))
    return pd.DataFrame(vs), pd.DataFrame(gain)


def fig_vs_xgb(vs, out):
    if vs.empty:
        return
    scs = [s for s in ["S1", "S2", "S3", "S4", "S5", "S6"] if s in set(vs.scenario)]
    fig, ax = plt.subplots(figsize=(6.4, 0.55 * len(scs) + 1.2))
    off = {"XGBoost (direct)": -0.15, "XGBoost-TS": 0.15}
    for x, g in vs.groupby("comparator"):
        y = np.array([scs.index(s) for s in g.scenario]) + off[x]
        ax.errorbar(g.change_pct, y, xerr=[g.change_pct - g.ci_low, g.ci_high - g.change_pct], fmt="o",
                    color=COLOR[x], capsize=3, label=f"vs {x}")
        for xv, yv, n in zip(g.change_pct, y, g.n_tasks):
            ax.annotate(f"{xv:+.1f} %" + ("" if n == 12 else f" ({n}/12 tasks)"), (xv, yv),
                        textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5, color=COLOR[x])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(scs)), [SC_TXT[s] for s in scs]); ax.set_ylim(len(scs) - 0.5, -0.7)
    ax.set_xlabel("MASE of TabPFN-TS against XGBoost (%), 95 % CI; negative = TabPFN-TS better")
    ax.legend(frameon=False, loc="best", fontsize=8)
    ax.set_title("TabPFN-TS against the tuned XGBoost versions")
    save(fig, out, "fig_vs_xgboost")


def fig_weather(gain, out):
    g = gain[gain.model.isin(MAIN)]
    if g.empty:
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for k, (fam, h) in enumerate(g.groupby("model", sort=False)):
        h = h[h.scenario.isin(ERR)]
        x = np.array([ERR[s] for s in h.scenario]) + (k - 1) * 0.04
        ax.errorbar(x, h.change_pct, yerr=[h.change_pct - h.ci_low, h.ci_high - h.change_pct], marker="o",
                    color=COLOR[fam], capsize=3, lw=1.8, label=fam)
        s2 = g[(g.model == fam) & (g.scenario == "S2")]
        if len(s2):
            v, lo, hi = (float(s2[c].iloc[0]) for c in ("change_pct", "ci_low", "ci_high"))
            ax.errorbar([-0.6 + (k - 1) * 0.04], [v], yerr=[[v - lo], [hi - v]], marker="s", mfc="white",
                        color=COLOR[fam], capsize=3, ls="none")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks([-0.6, 0, 1, 1.5, 2], ["S2\nweather only\n(observed)", "S3\nobserved", "S4\nerrors x1", "S5\nx1.5", "S6\nx2"])
    ax.set_ylabel("MASE against S1, no covariates (%)\nnegative = covariates help")
    ax.set_title("Gain from the covariates with forecast weather (95 % CI)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, out, "fig_weather_errors")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--results", default="results")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--block", type=int, default=BLOCK_WEEKS)
    ap.add_argument("--out", default="results/paper_figures")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    models = sorted({m for sc in FAM.values() for m, _ in sc.values()})
    d = load(Path(a.results), models=models, scenarios=ALL_SC)
    horizons = sorted(d.horizon.astype(int).unique())
    cities = [c for c in CITY if c in set(d.dataset)]
    tm = task_mase(d)

    rows = []
    for fam, sc in FAM.items():
        for s, (m, w) in sc.items():
            g = tm[(tm.model == m) & (tm.weather_scenario == w)]
            if g.empty:
                continue
            reps = sorted(d[(d.model == m) & (d.weather_scenario == w)].rep.unique())
            rows.append(dict(model=fam, scenario=s, geo_mean_MASE=float(np.exp(np.log(g.MASE).mean())),
                             n_tasks=len(g), cities=",".join(CITY[c] for c in cities if c in set(g.dataset)),
                             seeds=len(reps)))
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "summary.csv", index=False)

    ws = week_sums(d)
    W = boot_weights(sorted(d.dataset.unique()), a.boot, block=a.block)
    vs, gain = ci_rows(ws, W)
    vs.to_csv(out / "tabpfn_vs_xgboost.csv", index=False)
    gain.to_csv(out / "covariate_gain.csv", index=False)

    fig_by_horizon(tm, out, horizons, cities)
    fig_vs_xgb(vs, out)
    fig_weather(gain, out)

    L = [f"# results so far ({a.boot:,} resamples of {a.block}-week blocks)\n",
         "Geometric mean of the task MASE (task = city x horizon; mean over the seeds). Only comparable between "
         "rows with the same tasks: see n_tasks and cities.\n",
         "| Model | Scenario | MASE (geo. mean) | Tasks | Cities | Seeds |", "|---|---|---|---|---|---|"]
    for _, r in summ.iterrows():
        L.append(f"| {r.model} | {SC_TXT[r.scenario]} | {r.geo_mean_MASE:.3f} | {r.n_tasks}/12 | {r.cities} | {r.seeds} |")
    L.append("\n## TabPFN-TS against XGBoost (% change of MASE, negative = TabPFN-TS better)\n")
    for _, r in vs.iterrows():
        L.append(f"- {SC_TXT[r.scenario]}, vs {r.comparator}: {r.change_pct:+.1f} % [{r.ci_low:+.1f}, {r.ci_high:+.1f}], "
                 f"TabPFN-TS wins {r.win_rate:.0f} % of {r.n_tasks} tasks")
    L.append("\n## Gain from the covariates (% change of MASE against S1, negative = covariates help)\n")
    for _, r in gain.iterrows():
        L.append(f"- {r.model}, {SC_TXT[r.scenario]}: {r.change_pct:+.1f} % [{r.ci_low:+.1f}, {r.ci_high:+.1f}], "
                 f"n = {r.n_tasks}")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nWritten to {out}/")


if __name__ == "__main__":
    main()
