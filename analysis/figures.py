"""
Paper figures of this study:
Okabe & Ito colour-blind-safe colours fixed per model family; solid = with covariates, dash-dot with half-filled
markers = weather only (_WO), dashed with hollow markers = without covariates (_NC), dotted grey = SNaive; heatmaps of the pairwise skill
score and win rate (fev-bench) with 95 % CIs, grey cells = CI contains 0 (skill) or 50 (win rate).

Same data, outage rule, weekly MASE scale and 4-week block bootstrap as tables.py
(load_results.load / week_sums / boot_weights / compare); TabPFN-TS = TabPFN-3.5.
Task = city x horizon (12 tasks); task MASE = mean over the folds of each seed, then over the seeds.

Writes to --out (PDF and PNG):
  fig_mase_by_horizon           MASE by horizon, geometric mean over the cities, observed weather: every model
                                    with all covariates (S3), weather only (S2, _WO) and no covariates (S1, _NC);
                                    linear axis, interrupted at 1.3 (compressed upper part for ARIMA, Prophet, SARIMAX)
  fig_skill_score_heatmap       pairwise skill score (row vs column), 95 % CI, of the models with a lower MASE
                                    than SNaive (observed weather, geometric mean over the 12 tasks) and SNaive
  fig_win_rate_heatmap          pairwise win rate of the same models, 95 % CI
  fig_weather_settings          TabPFN-TS and the two XGBoost versions: no covariates (S1), forecast
                                    weather with errors x2 / x1.5 / x1 (S6 / S5 / S4), observed weather (S3)
  fig_weather_settings_lines    the same values as lines
  fig_mase_by_scenario          MAIN FIGURE (RQ1-RQ3): all models in all scenarios (S1, S6, S5, S4, S3 | S2), full
                                    width; TabPFN-TS and both XGBoost versions bold, the other baselines thinner, SNaive
                                    dotted, ARIMA (S1 only) as an arrow with its value; y-axis broken if values lie far above
  fig_gain_and_lead             APPENDIX: (a) gain from the covariates,
                                    (b) lead of TabPFN-TS over XGBoost in the same setting; positive = better, 95 % CI
  fig_vs_xgboost                TabPFN-TS against XGBoost and XGBoost-TS in S1-S6: change in MASE, 95 % CI
  fig_weather_errors            gain from the covariates (change in MASE against the same model without
                                    covariates, S1) in S2-S6, 95 % CI: TabPFN-TS, both XGBoost versions, NeuralProphet
  fig_scenario_skill_score_heatmap, fig_scenario_win_rate_heatmap
                                    TabPFN-TS and both XGBoost versions, each in S1-S6 (appendix)
  figure_numbers.csv            every value and CI shown in the figures

  python analysis/figures.py --results results --out paper_figures
  (--boot 1000 for a quick look; default 10,000 resamples as the tables)
  python analysis/figures.py --redraw-horizon <figure_numbers.csv> --out <dir>
  (only fig_mase_by_horizon, from the CSV of an earlier run)
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm, to_rgb  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_results import BLOCK_WEEKS, boot_weights, compare, load, week_sums  # noqa: E402
from model_variants import FAM, ci_rows, task_mase  # noqa: E402
from display_names import SNAIVE, display  # noqa: E402

plt.rcParams.update({"axes.grid": False})   # model_variants turns the grid on; here only y grid lines where set
PAGE_W = 6.5                                   # inches = text width (fonts are print sizes)
NS_FACE, NS_TEXT, GRID_C = "#ededed", "#6b6b6b", "#e5e5e5"
OKABE_ITO = {"blue": "#0072B2", "vermillion": "#D55E00", "bluish green": "#009E73",
             "reddish purple": "#CC79A7", "orange": "#E69F00", "sky blue": "#56B4E9"}
NEUTRAL = "#555555"
# family -> colour and marker
# the two XGBoost versions share one hue (dark and light vermillion), so they read as one model family
COLOR = {"TabPFN-TS": OKABE_ITO["blue"], "XGBoost (direct)": OKABE_ITO["vermillion"],
         "XGBoost-TS": "#F0A27A", "NeuralProphet": OKABE_ITO["reddish purple"],
         "SARIMAX": OKABE_ITO["orange"], "ARIMA": OKABE_ITO["bluish green"], "Prophet": OKABE_ITO["sky blue"],
         "SNaive": NEUTRAL}
MARKER = {"TabPFN-TS": "o", "XGBoost (direct)": "s", "XGBoost-TS": "D", "NeuralProphet": "^",
          "SARIMAX": "v", "ARIMA": "v", "Prophet": "P", "SNaive": "X"}
# display names (display_names.py: model name + covariate suffix, _NC = no covariates)
NAME = {"TabPFN-TS": "TabPFN-TS", "XGBoost (direct)": "XGBoost", "XGBoost-TS": "XGBoost-TS",   # names of the paper
        "NeuralProphet": "NeuralProphet", "SARIMAX": "SARIMAX", "ARIMA": "ARIMA", "Prophet": "Prophet",
        "SNaive": SNAIVE}
# models of the main figures: (family, scenario); observed weather, as in the figures
MAIN_SET = [(f, s) for f in ("TabPFN-TS", "XGBoost (direct)", "XGBoost-TS", "NeuralProphet", "SARIMAX", "Prophet")
            for s in ("S3", "S2", "S1")] + [("ARIMA", "S1"), ("SNaive", "S1")]
TWINNED = {"TabPFN-TS", "XGBoost (direct)", "XGBoost-TS", "NeuralProphet", "SARIMAX", "Prophet"}   # families with an _NC variant
# models of fig_mase_by_scenario: all models with covariates (ARIMA uses none: the same value in every
# setting, shown in fig_mase_by_horizon)
SETTING_FAMS = ("TabPFN-TS", "XGBoost (direct)", "XGBoost-TS", "NeuralProphet", "SARIMAX", "Prophet")
SCEN_SET = [(f, s) for f in ("TabPFN-TS", "XGBoost (direct)", "XGBoost-TS") for s in ("S3", "S2", "S4", "S5", "S6", "S1")]
SCEN_TXT = {"S3": "observed", "S4": "errors ×1", "S5": "errors ×1.5", "S6": "errors ×2"}   # S1, S2: suffix _NC, _WO
MINUS = lambda s: s.replace("-", "−")  # noqa: E731


def label(fam, s):
    return display(NAME[fam], s, single=fam not in TWINNED)


def without_covariates(fam, s):
    return s == "S1" and fam in TWINNED or fam == "ARIMA"


def line_style(fam, s, lw=1.8):
    c = COLOR[fam]
    if fam == "SNaive":
        return dict(color=c, linestyle=":", linewidth=lw, marker=MARKER[fam], markersize=5)
    hollow = without_covariates(fam, s)
    if s == "S2":   # weather only: dash-dot, half-filled marker
        return dict(color=c, linestyle="-.", linewidth=lw, marker=MARKER[fam], markersize=5, fillstyle="bottom",
                    markerfacecoloralt="white", markerfacecolor=c, markeredgecolor=c, markeredgewidth=1.2)
    return dict(color=c, linestyle="--" if hollow else "-", linewidth=lw, marker=MARKER[fam], markersize=5,
                markerfacecolor="white" if hollow else c, markeredgecolor=c, markeredgewidth=1.2)


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(out / f"{name}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out / name}.pdf / .png")


def gm(x):
    return float(np.exp(np.mean(np.log(np.asarray(x, dtype=float)))))


def task_values(tm, fam, s):
    """task MASE of a family in a scenario (empty if the family has no run in that scenario)"""
    if s not in FAM[fam]:
        return pd.Series(dtype=float)
    m, w = FAM[fam][s]
    return tm[(tm.model == m) & (tm.weather_scenario == w)].set_index(["dataset", "horizon"]).MASE


def pairwise(ws, W, items):
    """Skill score S = -(geometric-mean MASE ratio - 1) and win rate of row vs column, with 95 % CIs."""
    keys = [label(f, s) for f, s in items]
    out = {k: pd.DataFrame(np.nan, index=keys, columns=keys) for k in ("S", "S_lo", "S_hi", "W", "W_lo", "W_hi")}
    rows = []
    for i, (fa, sa) in enumerate(items):
        for j, (fb, sb) in enumerate(items):
            if i == j:
                continue
            (ma, wa), (mb, wb) = FAM[fa][sa], FAM[fb][sb]
            r = compare(ws, W, ma, mb, wa, wb)
            if not r:
                continue
            a, b = keys[i], keys[j]
            out["S"].loc[a, b], out["S_lo"].loc[a, b], out["S_hi"].loc[a, b] = -r["change_pct"], -r["ci_high"], -r["ci_low"]
            out["W"].loc[a, b], out["W_lo"].loc[a, b], out["W_hi"].loc[a, b] = r["win_rate"], r["win_ci_low"], r["win_ci_high"]
            rows.append(dict(row=a, column=b, n_tasks=r["n_tasks"], skill_pct=-r["change_pct"], skill_lo=-r["ci_high"],
                             skill_hi=-r["ci_low"], win_rate_pct=r["win_rate"], win_lo=r["win_ci_low"],
                             win_hi=r["win_ci_high"]))
    return out, pd.DataFrame(rows)


def pair_heatmap(value, lo, hi, null, vmin, vmax, fmt_v, fmt_ci, order, out, name, tick=None, rotate=True):
    """Only the pairs in which the row ranks above the column (the opposite pair follows from it)."""
    tick = tick or (lambda k: k)
    big = len(order) > 14            # 18 models: drawn at the text width of the paper (no scaling), CI on two lines
    mid = 8 <= len(order) <= 14      # 12 models (the pairwise figures): cells as wide as the page allows
    ci_fs = 6.3 if len(order) <= 7 else 5.1 if big else 6.0
    v_fs, t_fs = (5.8, 6.2) if big else (9, 8.5) if mid else (8.5, 8)
    rows, cols = order[:-1], order[1:]
    size = (5.4, 6.4) if big else (PAGE_W, (0.44 if mid else 0.56) * len(rows) + 0.9)
    fig, ax = plt.subplots(figsize=size)
    norm = TwoSlopeNorm(vcenter=null, vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap("PRGn")
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            if order.index(r) >= order.index(c) or not np.isfinite(value.loc[r, c]):
                continue
            v, l, h = value.loc[r, c], lo.loc[r, c], hi.loc[r, c]
            sig = (l > null) or (h < null)
            face = cmap(norm(np.clip(v, vmin, vmax))) if sig else to_rgb(NS_FACE)
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=face, edgecolor="white", linewidth=1.5))
            lum = 0.299 * face[0] + 0.587 * face[1] + 0.114 * face[2] if sig else 1
            tc = "white" if lum < 0.45 else ("#222222" if sig else NS_TEXT)
            ax.text(j + 0.5, i + (0.34 if mid else 0.21 if big else 0.36), MINUS(fmt_v(v)), ha="center", va="center", fontsize=v_fs, fontweight="bold", color=tc)
            ci = MINUS(fmt_ci(l, h))
            for y, part in zip((0.52, 0.79), ci.replace(", ", ",\n").split("\n")) if big else [(0.74 if mid else 0.72, ci)]:
                ax.text(j + 0.5, i + y, part, ha="center", va="center", fontsize=ci_fs, color=tc)
    ax.set_xlim(0, len(cols)); ax.set_ylim(len(rows), 0)
    ax.set_xticks(np.arange(len(cols)) + 0.5); ax.set_yticks(np.arange(len(rows)) + 0.5)
    if rotate and big:
        ax.set_xticklabels([tick(c) for c in cols], rotation=90, ha="center", va="bottom", fontsize=t_fs)
    elif rotate:
        ax.set_xticklabels([tick(c) for c in cols], rotation=40, ha="left", rotation_mode="anchor", fontsize=t_fs)
    else:
        ax.set_xticklabels([tick(c) for c in cols], fontsize=t_fs)
    ax.set_yticklabels([tick(r) for r in rows], fontsize=t_fs)
    ax.xaxis.tick_top(); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    save(fig, out, name)


def fig_mase_by_horizon(tm, items, order, out):
    hs = sorted(tm.horizon.astype(int).unique())
    series, rows = [], []
    for k in order:
        fam, s = next(x for x in items if label(*x) == k)
        v = task_values(tm, fam, s)
        y = [gm(v.xs(h, level="horizon")) for h in hs]
        series.append((k, fam, s, y))
        rows += [dict(figure="mase_by_horizon", model=k, horizon=h, MASE=yy) for h, yy in zip(hs, y)]
    draw_mase_by_horizon(series, hs, out)
    return rows


# label in figure_numbers.csv -> (family, scenario), for redrawing fig_mase_by_horizon from the CSV
LABEL_TO_ITEM = {"TabPFN-TS": ("TabPFN-TS", "S3"), "TabPFN-TS_NC": ("TabPFN-TS", "S1"),
                 "TabPFN-TS_WO": ("TabPFN-TS", "S2"),
                 "XGBoost": ("XGBoost (direct)", "S3"), "XGBoost_NC": ("XGBoost (direct)", "S1"),
                 "XGBoost_WO": ("XGBoost (direct)", "S2"),
                 "XGBoost-TS": ("XGBoost-TS", "S3"), "XGBoost-TS_NC": ("XGBoost-TS", "S1"),
                 "XGBoost-TS_WO": ("XGBoost-TS", "S2"),
                 "NeuralProphet": ("NeuralProphet", "S3"), "NeuralProphet_NC": ("NeuralProphet", "S1"),
                 "NeuralProphet_WO": ("NeuralProphet", "S2"),
                 "SARIMAX": ("SARIMAX", "S3"), "SARIMAX_NC": ("SARIMAX", "S1"), "SARIMAX_WO": ("SARIMAX", "S2"),
                 "Prophet": ("Prophet", "S3"), "Prophet_NC": ("Prophet", "S1"), "Prophet_WO": ("Prophet", "S2"),
                 "ARIMA": ("ARIMA", "S1"), SNAIVE: ("SNaive", "S1")}
# labels of figure_numbers.csv files written with the earlier labels
for _old, _new in (("TabPFN", "TabPFN-TS"), ("XGBoost_Direct", "XGBoost"), ("XGBoost_TS", "XGBoost-TS")):
    for _s in ("", "_NC", "_WO"):
        LABEL_TO_ITEM[_old + _s] = LABEL_TO_ITEM[_new + _s]


def draw_mase_by_horizon(series, hs, out, size=(PAGE_W, 8.6), split=1.3, name="fig_mase_by_horizon"):
    """MASE by horizon on a linear axis, tall. series: (label, family, scenario, MASE per horizon), best first.
    Values above `split` (ARIMA, Prophet, SARIMAX at long horizons) go to a compressed upper part, so that
    they do not squash the differences between the accurate models; the break is marked on the axis."""
    allv = [y for *_, ys in series for y in ys]
    high = [y for y in allv if y > split]
    low = [y for y in allv if y <= split]
    lo_lim = (np.floor(min(low) * 10) / 10 - 0.02, split)
    if high:
        hi_lim = (split + 0.05, np.ceil(max(high) * 10) / 10 + 0.05)
        fig, (ax_t, ax_b) = plt.subplots(2, 1, sharex=True, figsize=size,
                                         gridspec_kw=dict(height_ratios=[0.38, 1], hspace=0.05))
        axes = [(ax_t, hi_lim, 0.5), (ax_b, lo_lim, 0.1)]
    else:
        fig, ax_b = plt.subplots(figsize=size)
        axes = [(ax_b, lo_lim, 0.1)]
    x = range(len(hs))
    for ax, lim, step in axes:
        for k, fam, s, ys in series:
            ax.plot(x, ys, label=label(fam, s), **line_style(fam, s))
        ax.set_ylim(*lim)
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(step))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
        ax.tick_params(labelsize=8.5)
        ax.grid(axis="y", which="major", color="0.88", linewidth=0.6); ax.set_axisbelow(True)   # one faint line at every tick
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    ax_b.set_xticks(list(x)); ax_b.set_xticklabels(hs)
    ax_b.set_xlim(-0.25, len(hs) - 0.75)
    ax_b.set_xlabel("Forecast horizon (h)", fontsize=9)
    if high:
        ax_t.spines["bottom"].set_visible(False); ax_t.tick_params(axis="x", bottom=False)
        kw = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=8, linestyle="none", color="k", mec="k", mew=0.9,
                  clip_on=False)
        ax_t.plot([0], [0], transform=ax_t.transAxes, **kw)
        ax_b.plot([0], [1], transform=ax_b.transAxes, **kw)
    fig.supylabel("MASE (geometric mean over cities)", fontsize=9, x=0.02)
    h_, l_ = family_legend(ax_b, [(fam, s) for _, fam, s, _ in series])
    n_rows = len(h_) // 3
    fig.subplots_adjust(left=0.11, right=0.98, top=0.98, bottom=(0.55 + 0.19 * n_rows) / size[1])   # inches
    fig.legend(h_, l_, loc="lower center", bbox_to_anchor=(0.55, 0.0), ncol=3, frameon=False, fontsize=8)
    save(fig, out, name)


LEGEND_FAMS = ("TabPFN-TS", "XGBoost (direct)", "XGBoost-TS", "NeuralProphet", "SARIMAX", "Prophet")


def family_legend(ax, shown):
    """legend with one model family per row: all covariates | _WO | _NC; last row ARIMA and SNaive.
    matplotlib fills legends column by column, so the list is built column by column"""
    by_label = dict(zip(*reversed(ax.get_legend_handles_labels())))
    blank = matplotlib.lines.Line2D([], [], linestyle="none")
    rows = [[(f, s) for s in ("S3", "S2", "S1")] for f in LEGEND_FAMS] + [[("ARIMA", "S1"), ("SNaive", "S1"), None]]
    rows = [[x if x in shown else None for x in row] for row in rows]
    rows = [row for row in rows if any(row)]
    cols = list(zip(*rows))
    h_ = [by_label[label(*x)] if x else blank for col in cols for x in col]
    l_ = [label(*x) if x else "" for col in cols for x in col]
    return h_, l_


def redraw_mase_by_horizon(csv, out):
    """fig_mase_by_horizon from the rows figure == mase_by_horizon of figure_numbers.csv (no results needed)"""
    t = pd.read_csv(csv)
    t = t[t.figure == "mase_by_horizon"]
    hs = sorted(t.horizon.astype(int).unique())
    order = t.groupby("model").MASE.apply(gm).sort_values().index
    series = [(k, *LABEL_TO_ITEM[k], [float(t[(t.model == k) & (t.horizon == h)].MASE.iloc[0]) for h in hs])
              for k in order]
    draw_mase_by_horizon(series, hs, Path(out).expanduser())


def fig_weather_settings(tm, out):
    fams = ["TabPFN-TS", "XGBoost (direct)", "XGBoost-TS"]
    bars = [("S1", "no covariates"), ("S6", "forecast weather, errors ×2"), ("S5", "forecast weather, errors ×1.5"),
            ("S4", "forecast weather, errors ×1"), ("S3", "observed weather")]
    shade = {"S6": 0.80, "S5": 0.55, "S4": 0.30}                  # share of white in the tint (lighter = larger errors)
    dots = {"S6": "....", "S5": "..", "S4": ""}                 # dot pattern: none for x1, denser = larger errors
    sn = gm(task_values(tm, "SNaive", "S1"))
    fig, ax = plt.subplots(figsize=(PAGE_W, 3.4))
    w, rows = 0.16, []
    for g, fam in enumerate(fams):
        c = to_rgb(COLOR[fam])
        for b, (s, _) in enumerate(bars):
            v = task_values(tm, fam, s)
            if len(v) == 0:
                continue
            y = gm(v)
            if s == "S1":
                st = dict(facecolor="white", edgecolor=c, hatch="///")
            elif s == "S3":
                st = dict(facecolor=c, edgecolor=c)
            else:
                st = dict(facecolor=tuple((1 - shade[s]) * x + shade[s] for x in c), edgecolor=c, hatch=dots[s])
            x = g + (b - 2) * (w + 0.015)
            ax.bar(x, y, w, linewidth=1.1, **st)
            ax.text(x, y + 0.012, f"{y:.2f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
            rows.append(dict(figure="weather_settings", model=NAME[fam], scenario=s, MASE=y, n_tasks=len(v)))
    ax.axhline(sn, color=NEUTRAL, linestyle=":", linewidth=1.4)
    ax.text(len(fams) - 0.5, sn + 0.02, f"{SNAIVE} {sn:.2f}", ha="right", va="bottom", fontsize=7.5, color=NEUTRAL)
    ax.set_xticks(range(len(fams))); ax.set_xticklabels([NAME[f] for f in fams], fontsize=9)
    ax.set_ylabel("MASE (geometric mean, 12 tasks)", fontsize=9)
    ax.set_ylim(0, max(sn, max(r["MASE"] for r in rows)) * 1.18)
    ax.grid(axis="y", color=GRID_C, linewidth=0.6); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    grey = to_rgb("#333333")                                     # dark base: the legend tints stay distinct
    leg = [Patch(facecolor="white", edgecolor=grey, hatch="///", label=bars[0][1])]
    leg += [Patch(facecolor=tuple((1 - shade[s]) * x + shade[s] for x in grey), edgecolor=grey, hatch=dots[s], label=t)
            for s, t in bars[1:4]]
    leg += [Patch(facecolor=grey, edgecolor=grey, label=bars[4][1]),
            Line2D([0], [0], color=NEUTRAL, linestyle=":", label=f"{SNAIVE} (weekly seasonal naive)")]
    ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False, fontsize=7.5,
              handlelength=3.2, handleheight=1.8)
    fig.tight_layout()
    save(fig, out, "fig_weather_settings")
    return rows


def fig_weather_settings_lines(tm, out, fams=("TabPFN-TS", "XGBoost (direct)", "XGBoost-TS"), size=(0.75 * PAGE_W, 3.0),
                               name="fig_weather_settings_lines"):
    """Same settings as fig_weather_settings, as lines: one line per
    model across the five settings (a setting a model was not run in is skipped), labels at the line ends,
    SNaive as a dotted line across all settings (it uses no covariates, so its value is the same in each)."""
    sets = [("S1", "no\ncovariates"), ("S6", "forecast\nerrors ×2"), ("S5", "forecast\nerrors ×1.5"),
            ("S4", "forecast\nerrors ×1"), ("S3", "observed\nweather")]
    sn = gm(task_values(tm, "SNaive", "S1"))
    fig, ax = plt.subplots(figsize=size)
    rows, ends = [], []
    for fam in fams:
        xs, ys = [], []
        for i, (s, _) in enumerate(sets):
            v = task_values(tm, fam, s)
            if len(v):
                xs.append(i); ys.append(gm(v))
                rows.append(dict(figure=name.replace("fig_", ""), model=NAME[fam], scenario=s, MASE=ys[-1],
                                 n_tasks=len(v)))
        if not xs:
            continue
        # lines only between neighbouring settings: no line across a setting without a result
        seg = [0] + [k for k in range(1, len(xs)) if xs[k] != xs[k - 1] + 1] + [len(xs)]
        for k0, k1 in zip(seg[:-1], seg[1:]):
            ax.plot(xs[k0:k1], ys[k0:k1], color=COLOR[fam], marker=MARKER[fam], markersize=5, linewidth=1.6)
        if xs[-1] == len(sets) - 1:
            ends.append([ys[-1], ys[-1], NAME[fam], COLOR[fam]])
    ends.append([sn, sn, SNAIVE, NEUTRAL])
    # end labels: keep at least `gap` apart (in data units) so that close lines stay readable
    lo, hi = min([sn] + [r["MASE"] for r in rows]), max([sn] + [r["MASE"] for r in rows])
    gap = 0.055 * (hi - lo)
    ends.sort(key=lambda e: e[0])
    for k in range(1, len(ends)):
        ends[k][1] = max(ends[k][1], ends[k - 1][1] + gap)
    for y, yl, txt, c in ends:
        ax.text(len(sets) - 1 + 0.12, yl, txt, color=c, fontsize=7.5, fontweight="bold", va="center", ha="left")
    # SNaive uses no covariates: one dotted line at its value across all settings, labelled at the right end
    ax.plot([0, len(sets) - 1], [sn, sn], color=NEUTRAL, linestyle=":", linewidth=1.6, zorder=1)
    rows.append(dict(figure=name.replace("fig_", ""), model=SNAIVE, scenario="S1", MASE=sn,
                     n_tasks=len(task_values(tm, "SNaive", "S1"))))
    ax.set_xticks(range(len(sets))); ax.set_xticklabels([t for _, t in sets], fontsize=7.5)
    ax.set_xlim(-0.75, len(sets) - 1 + 0.9)
    ax.set_ylabel("MASE (geometric mean, 12 tasks)", fontsize=8.5)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.grid(axis="y", color=GRID_C, linewidth=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    save(fig, out, name)
    return rows


CONTEXT_FAMS = ("NeuralProphet", "SARIMAX", "Prophet")   # other baselines: thinner lines in fig_mase_by_scenario


def fig_mase_by_scenario(tm, out, size=(PAGE_W, 4.6), name="fig_mase_by_scenario"):
    """Main figure for RQ1-RQ3: MASE of all models in all scenarios.
    x: no covariates (S1), all covariates with forecast weather, errors x2 / x1.5 / x1 (S6 / S5 / S4) and with
    observed weather (S3) | weather only, observed (S2). A thin vertical line separates S2; S3-S2 is dashed (holiday and
    season removed, not a change of weather quality).
    TabPFN-TS and the two XGBoost versions bold; NeuralProphet, Prophet and SARIMAX thinner; SNaive dotted;
    ARIMA (no covariates only) far above all others: an arrow at the top edge with its value.
    If values lie far above the rest (Prophet, SARIMAX), the y-axis is broken; both parts use the same scale."""
    sets = [("S1", "no\ncovariates"), ("S6", "forecast\nerrors ×2"), ("S5", "forecast\nerrors ×1.5"),
            ("S4", "forecast\nerrors ×1"), ("S3", "observed\nweather"), ("S2", "observed\nweather")]
    SEP = 4.5   # between S3 and S2
    tag = name.replace("fig_", "")
    sn = gm(task_values(tm, "SNaive", "S1"))
    arima = task_values(tm, "ARIMA", "S1")
    series, rows = [], []
    for fam in SETTING_FAMS:
        xs, ys = [], []
        for i, (s, _) in enumerate(sets):
            v = task_values(tm, fam, s)
            if len(v):
                xs.append(i); ys.append(gm(v))
                rows.append(dict(figure=tag, model=NAME[fam], scenario=s, MASE=ys[-1], n_tasks=len(v)))
        if xs:
            series.append((fam, xs, ys, fam in CONTEXT_FAMS))
    rows.append(dict(figure=tag, model=SNAIVE, scenario="S1", MASE=sn, n_tasks=len(task_values(tm, "SNaive", "S1"))))
    if len(arima):
        rows.append(dict(figure=tag, model=NAME["ARIMA"], scenario="S1", MASE=gm(arima), n_tasks=len(arima)))

    # break the axis if values lie far above the main models and SNaive
    main = [sn] + [y for f, _, ys, ctx in series if not ctx for y in ys]
    lo_m, hi_m = min(main), max(main)
    thr = hi_m + 0.25 * (hi_m - lo_m)
    allv = [y for _, _, ys, _ in series for y in ys] + [sn]
    high = [y for y in allv if y > thr]
    low = [y for y in allv if y <= thr]
    pad = 0.07 * (max(low) - min(low))
    ylim_lo = (min(low) - pad, max(low) + pad)
    if high:
        ylim_hi = (min(high) - pad, max(high) + pad)
        ratio = max((ylim_hi[1] - ylim_hi[0]) / (ylim_lo[1] - ylim_lo[0]), 0.22)
        fig, (ax_t, ax_b) = plt.subplots(2, 1, sharex=True, figsize=size,
                                         gridspec_kw=dict(height_ratios=[ratio, 1], hspace=0.06))
        axes = [(ax_t, ylim_hi), (ax_b, ylim_lo)]
    else:
        fig, ax_b = plt.subplots(figsize=size)
        axes = [(ax_b, ylim_lo)]

    for ax, lim in axes:
        ax.axvline(SEP, color=GRID_C, linewidth=1.0, zorder=0)
        ax.plot([0, len(sets) - 1], [sn, sn], color=NEUTRAL, linestyle=":", linewidth=1.6, zorder=1)
        for fam, xs, ys, ctx in series:
            c = COLOR[fam]
            lw, ms, z = (1.2, 4.5, 2) if ctx else (1.9, 5.5, 3)
            for k in range(1, len(xs)):
                gap = xs[k] != xs[k - 1] + 1 or xs[k - 1] < SEP < xs[k]   # dashed: across the separator
                ax.plot(xs[k - 1:k + 1], ys[k - 1:k + 1], color=c, linewidth=0.9 if gap else lw,
                        linestyle=(0, (3, 2)) if gap else "-", alpha=0.8 if gap else 1, zorder=z)
            ax.plot(xs, ys, linestyle="none", marker=MARKER[fam], markersize=ms, color=c, zorder=z + 0.5)
        ax.set_ylim(*lim)
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.1f"))
        ax.tick_params(axis="y", labelsize=7.5)
        ax.grid(axis="y", color=GRID_C, linewidth=0.6); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    # ARIMA: far above the axis; arrow at the top edge with its value
    if len(arima):
        ax_a = axes[0][0]   # above the top edge, at "no covariates"
        ax_a.annotate("", xy=(0, 1.08), xycoords=("data", "axes fraction"), xytext=(0, 0.84),
                      textcoords=("data", "axes fraction"),
                      arrowprops=dict(arrowstyle="-|>", color=COLOR["ARIMA"], lw=1.2), annotation_clip=False)
        ax_a.text(0.08, 0.96, f"ARIMA: {gm(arima):.2f}", transform=matplotlib.transforms.blended_transform_factory(
            ax_a.transData, ax_a.transAxes), color=COLOR["ARIMA"], fontsize=7.5, ha="left", va="center")

    # end labels at the right, kept apart within each axis part
    ends = [[ys[-1], NAME[fam], COLOR[fam], not ctx] for fam, xs, ys, ctx in series
            if xs[-1] == len(sets) - 1] + [[sn, SNAIVE, NEUTRAL, False]]
    for ax, lim in axes:
        gap_lbl = 0.055 * (ylim_lo[1] - ylim_lo[0])
        part = sorted([e[:] for e in ends if lim[0] <= e[0] <= lim[1]], key=lambda e: e[0])
        pos = [e[0] for e in part]
        for k in range(1, len(pos)):
            pos[k] = max(pos[k], pos[k - 1] + gap_lbl)
        for (y, txt, c, bold), yl in zip(part, pos):
            ax.text(len(sets) - 1 + 0.12, yl, txt, color=c, fontsize=7.5, fontweight="bold" if bold else "normal",
                    va="center", ha="left", clip_on=False)

    ax_b.set_xticks(range(len(sets))); ax_b.set_xticklabels([t for _, t in sets], fontsize=7.5)
    ax_b.set_xlim(-0.4, len(sets) - 1 + 0.9)
    # group labels: all covariates (S6-S3), weather only (S2)
    tr = matplotlib.transforms.blended_transform_factory(ax_b.transData, ax_b.transAxes)
    for x0, x1, txt in ((1, 4, "all covariates (weather, holiday, season)"), (5, 5, "weather only")):
        ax_b.plot([x0 - 0.3, x1 + 0.3], [-0.155, -0.155], transform=tr, color=NEUTRAL, linewidth=0.8,
                  clip_on=False)
        ax_b.text((x0 + x1) / 2, -0.17, txt, transform=tr, ha="center", va="top", fontsize=7.5, color=NEUTRAL)
    if high:   # break marks between the two parts
        ax_t.spines["bottom"].set_visible(False); ax_t.tick_params(axis="x", bottom=False)
        kw = dict(marker=[(-1, -0.5), (1, 0.5)], markersize=8, linestyle="none", color="k", mec="k", mew=0.9,
                  clip_on=False)
        ax_t.plot([0], [0], transform=ax_t.transAxes, **kw)
        ax_b.plot([0], [1], transform=ax_b.transAxes, **kw)
        ax_b.spines["top"].set_visible(False)
    fig.supylabel("MASE (geometric mean, 12 tasks)", fontsize=8.5, x=0.02)
    fig.tight_layout()
    save(fig, out, name)
    return rows


SETTING_TXT = {"S1": "S1: no covariates", "S2": "S2: weather only, observed", "S3": "S3: all covariates, observed",
               "S4": "S4: forecast weather, errors \u00d71", "S5": "S5: forecast weather, errors \u00d71.5",
               "S6": "S6: forecast weather, errors \u00d72"}


def fig_vs_xgboost(vs, out):
    """TabPFN-TS against both XGBoost versions in every setting: change in MASE with 95 % CI (no title)."""
    rows = []
    if vs.empty:
        return rows
    scs = [s for s in SETTING_TXT if s in set(vs.scenario)]
    fig, ax = plt.subplots(figsize=(0.8 * PAGE_W, 0.5 * len(scs) + 1.4))
    off = {"XGBoost (direct)": -0.14, "XGBoost-TS": 0.14}
    for x in ("XGBoost (direct)", "XGBoost-TS"):
        g = vs[vs.comparator == x]
        y = np.array([scs.index(s) for s in g.scenario]) + off[x]
        ax.errorbar(g.change_pct, y, xerr=[g.change_pct - g.ci_low, g.ci_high - g.change_pct], fmt=MARKER[x],
                    color=COLOR[x], ms=5, capsize=2.5, lw=1.3, label=f"against {NAME[x]}")
        for xv, yv, n in zip(g.change_pct, y, g.n_tasks):
            ax.annotate(MINUS(f"{xv:.1f}") + ("" if n == 12 else f" ({n}/12)"), (xv, yv), textcoords="offset points",
                        xytext=(0, 5), ha="center", fontsize=7, color=COLOR[x])
        for _, q in g.iterrows():
            rows.append(dict(figure="vs_xgboost", model=NAME[x], scenario=q.scenario, change_pct=q.change_pct,
                             ci_low=q.ci_low, ci_high=q.ci_high, n_tasks=q.n_tasks))
    ax.axvline(0, color=NEUTRAL, lw=0.8)
    ax.set_yticks(range(len(scs)), [SETTING_TXT[s] for s in scs], fontsize=8)
    ax.set_ylim(len(scs) - 0.5, -0.6)
    ax.set_xlabel("Change in MASE against XGBoost (%), 95 % CI", fontsize=8.5)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="x", color=GRID_C, linewidth=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout()
    save(fig, out, "fig_vs_xgboost")
    return rows


GAIN_X = {"S2": -0.9, "S6": 0.0, "S5": 1.0, "S4": 2.0, "S3": 3.0}   # same order as fig_mase_by_scenario
GAIN_FAMS = ("TabPFN-TS", "XGBoost (direct)", "XGBoost-TS", "NeuralProphet", "SARIMAX", "Prophet")


def fig_weather_errors(gain, out):
    """Gain from the covariates against the same model without covariates (S1), S2-S6, 95 % CI (no title).
    S2 (weather only) stands apart; S3-S6 are joined by a line, without a line across a missing setting."""
    rows = []
    fams = [f for f in GAIN_FAMS if f in set(gain.model)] if not gain.empty else []
    if not fams:
        return rows
    fig, ax = plt.subplots(figsize=(0.8 * PAGE_W, 3.2))
    for k, fam in enumerate(fams):
        h = gain[gain.model == fam].set_index("scenario")
        dx = (k - (len(fams) - 1) / 2) * 0.05
        c = COLOR[fam]
        prev = None
        for s in ("S2", "S6", "S5", "S4", "S3"):
            if s not in h.index:
                prev = None
                continue
            v, lo, hi = (float(h.loc[s, q]) for q in ("change_pct", "ci_low", "ci_high"))
            x = GAIN_X[s] + dx
            ax.errorbar([x], [v], yerr=[[v - lo], [hi - v]], fmt=MARKER[fam], color=c, ms=5, capsize=2.5, lw=1.2,
                        mfc="white" if s == "S2" else c, mec=c)
            if prev is not None:
                ax.plot([prev[0], x], [prev[1], v], color=c, lw=1.5)
            prev = (x, v) if s != "S2" else None
            rows.append(dict(figure="weather_errors", model=NAME[fam], scenario=s, change_pct=v, ci_low=lo, ci_high=hi,
                             n_tasks=int(h.loc[s, "n_tasks"])))
    ax.axhline(0, color=NEUTRAL, lw=0.8)
    ax.axvline(-0.45, color=GRID_C, lw=0.8)
    ax.set_xticks([GAIN_X[s] for s in ("S2", "S6", "S5", "S4", "S3")],
                  ["weather only,\nobserved", "forecast\nerrors \u00d72", "forecast\nerrors \u00d71.5",
                   "forecast\nerrors \u00d71", "all covariates,\nobserved"], fontsize=8)
    ax.set_ylabel("Change in MASE against\nno covariates (%), 95 % CI", fontsize=8.5)
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", color=GRID_C, linewidth=0.6); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    handles = [Line2D([], [], color=COLOR[f], marker=MARKER[f], lw=1.5, ms=5, label=NAME[f]) for f in fams]
    ax.legend(handles=handles, frameon=False, fontsize=8, ncol=len(fams), loc="upper center",
              bbox_to_anchor=(0.5, -0.2))
    fig.tight_layout()
    save(fig, out, "fig_weather_errors")
    return rows


GL_ROWS = [("S1", "no covariates"), ("S6", "forecast weather, errors ×2"), ("S5", "forecast weather, errors ×1.5"),
           ("S4", "forecast weather, errors ×1"), ("S3", "observed weather"), ("S2", "weather only, observed")]


def fig_gain_and_lead(gain, vs, out, name="fig_gain_and_lead"):
    """Appendix figure (replaces fig_weather_errors and fig_vs_xgboost in the paper): two panels with the
    weather settings as rows, in the order of fig_mase_by_scenario (S2, weather only, apart at the bottom).
    (a) Gain from the covariates: reduction in MASE against the same model without covariates (S1).
    (b) Lead of TabPFN-TS over each XGBoost version in the same setting.
    Both: positive = better (as the skill score), 95 % CI; hollow marker = fewer than 12 tasks."""
    rows = []
    ypos = {s: (i if s != "S2" else i + 0.5) for i, (s, _) in enumerate(GL_ROWS)}
    fig, (axa, axb) = plt.subplots(1, 2, sharey=True, figsize=(PAGE_W, 0.42 * len(GL_ROWS) + 1.9))

    def panel(ax, df, key, groups, label_of, ncol=2):
        n = len(groups)
        for k, g in enumerate(groups):
            h = df[df[key] == g].set_index("scenario")
            dy = (k - (n - 1) / 2) * min(0.16, 0.6 / n)
            for s in ypos:
                if s not in h.index:
                    continue
                v, lo, hi = -float(h.loc[s, "change_pct"]), -float(h.loc[s, "ci_high"]), -float(h.loc[s, "ci_low"])
                full = int(h.loc[s, "n_tasks"]) == 12
                ax.errorbar([v], [ypos[s] + dy], xerr=[[v - lo], [hi - v]], fmt=MARKER[g], color=COLOR[g], ms=4.5,
                            capsize=2, lw=1.1, mfc=COLOR[g] if full else "white", mec=COLOR[g])
                rows.append(dict(figure=name.replace("fig_", ""), panel=key, model=NAME[g],
                                 scenario=s, value_pct=v, ci_low=lo, ci_high=hi, n_tasks=int(h.loc[s, "n_tasks"])))
        ax.axvline(0, color=NEUTRAL, lw=0.8)
        ax.axhline(ypos["S2"] - 0.75, color=GRID_C, lw=0.8)
        ax.grid(axis="x", color=GRID_C, linewidth=0.6); ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=7.5)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        handles = [Line2D([], [], color=COLOR[g], marker=MARKER[g], lw=1.1, ms=4.5, label=label_of(g)) for g in groups]
        ax.legend(handles=handles, frameon=False, fontsize=7, ncol=ncol, loc="upper center", bbox_to_anchor=(0.5, -0.17))

    fams = [f for f in GAIN_FAMS if not gain.empty and f in set(gain.model)]
    if fams:
        panel(axa, gain, "model", fams, lambda f: NAME[f])
        axa.text(0, ypos["S1"], "reference", ha="center", va="center", fontsize=7, color=NS_TEXT,
                 bbox=dict(facecolor="white", edgecolor="none", pad=1))
    axa.set_title("(a) Gain from the covariates", fontsize=8.5, loc="left")
    axa.set_xlabel("Lower MASE than without covariates (%)", fontsize=8)
    comps = [x for x in ("XGBoost (direct)", "XGBoost-TS") if not vs.empty and x in set(vs.comparator)]
    if comps:
        panel(axb, vs, "comparator", comps, lambda x: f"against {NAME[x]}", ncol=1)
    axb.set_title(f"(b) Lead of {NAME['TabPFN-TS']} over XGBoost, same setting", fontsize=8.5, loc="left")
    axb.set_xlabel(f"Lower MASE of {NAME['TabPFN-TS']} (%)", fontsize=8)
    axa.set_yticks([ypos[s] for s, _ in GL_ROWS], [t for _, t in GL_ROWS], fontsize=7.5)
    axa.set_ylim(max(ypos.values()) + 0.6, -0.6)
    axb.tick_params(axis="y", length=0)
    fig.tight_layout(w_pad=1.5)
    save(fig, out, name)
    return rows


def make_figures(d, out, boot, block):
    out = Path(out).expanduser(); out.mkdir(parents=True, exist_ok=True)
    tm = task_mase(d)
    ws = week_sums(d)
    W = boot_weights(sorted(d.dataset.unique()), boot, block=block)
    numbers = []

    items = [x for x in MAIN_SET if len(task_values(tm, *x))]
    order = sorted([label(*x) for x in items], key=lambda k: gm(task_values(tm, *next(x for x in items if label(*x) == k))))
    # horizon figure and pairwise heatmaps: the models with a lower MASE than SNaive, and SNaive (the others are
    # compared with SNaive in the overall ranking table)
    pitems = [x for x in items if label(*x) in order[:order.index(SNAIVE) + 1]]
    porder = [k for k in order if k in {label(*x) for x in pitems}]
    numbers += fig_mase_by_horizon(tm, items, order, out)        # all models
    pw, tab = pairwise(ws, W, pitems)
    tab["figure"] = "pairwise"
    smax = np.nanmax(np.abs(pw["S"].values))
    pair_heatmap(pw["S"], pw["S_lo"], pw["S_hi"], 0, -smax, smax, lambda v: f"{v:.1f}",
                 lambda l, h: f"({l:.0f}, {h:.0f})", porder, out, "fig_skill_score_heatmap")
    pair_heatmap(pw["W"], pw["W_lo"], pw["W_hi"], 50, 0, 100, lambda v: f"{v:.0f}",
                 lambda l, h: f"({l:.0f}, {h:.0f})", porder, out, "fig_win_rate_heatmap")
    numbers += fig_weather_settings(tm, out)
    numbers += fig_weather_settings_lines(tm, out)
    numbers += fig_mase_by_scenario(tm, out)
    vs, gain = ci_rows(ws, W)
    numbers += fig_vs_xgboost(vs, out)
    numbers += fig_weather_errors(gain, out)
    numbers += fig_gain_and_lead(gain, vs, out)

    sitems = [x for x in SCEN_SET if len(task_values(tm, *x))]
    sp_items = sitems             # keys: family|scenario (unique)
    keys = [f"{NAME[f]}|{s}" for f, s in sp_items]
    spw, stab = {}, []
    for k_ in ("S", "S_lo", "S_hi", "W", "W_lo", "W_hi"):
        spw[k_] = pd.DataFrame(np.nan, index=keys, columns=keys)
    for i, (fa, sa) in enumerate(sp_items):
        for j, (fb, sb) in enumerate(sp_items):
            if i == j:
                continue
            (ma, wa), (mb, wb) = FAM[fa][sa], FAM[fb][sb]
            r = compare(ws, W, ma, mb, wa, wb)
            if not r:
                continue
            a, b = keys[i], keys[j]
            spw["S"].loc[a, b], spw["S_lo"].loc[a, b], spw["S_hi"].loc[a, b] = -r["change_pct"], -r["ci_high"], -r["ci_low"]
            spw["W"].loc[a, b], spw["W_lo"].loc[a, b], spw["W_hi"].loc[a, b] = r["win_rate"], r["win_ci_low"], r["win_ci_high"]
            stab.append(dict(figure="scenario_pairwise", row=a, column=b, n_tasks=r["n_tasks"], skill_pct=-r["change_pct"],
                             skill_lo=-r["ci_high"], skill_hi=-r["ci_low"], win_rate_pct=r["win_rate"],
                             win_lo=r["win_ci_low"], win_hi=r["win_ci_high"]))
    sorder = sorted(keys, key=lambda k: gm(task_values(tm, *sp_items[keys.index(k)])))
    def tick(k):
        name, s = k.split("|")
        return display(name, s) if s in ("S1", "S2") else f"{name}, {SCEN_TXT[s]}"
    smax = np.nanmax(np.abs(spw["S"].values))
    pair_heatmap(spw["S"], spw["S_lo"], spw["S_hi"], 0, -smax, smax, lambda v: f"{v:.1f}",
                 lambda l, h: f"({l:.0f}, {h:.0f})", sorder, out, "fig_scenario_skill_score_heatmap", tick)
    pair_heatmap(spw["W"], spw["W_lo"], spw["W_hi"], 50, 0, 100, lambda v: f"{v:.0f}",
                 lambda l, h: f"({l:.0f}, {h:.0f})", sorder, out, "fig_scenario_win_rate_heatmap", tick)

    pd.concat([pd.DataFrame(numbers), tab, pd.DataFrame(stab)], ignore_index=True).round(3).to_csv(
        out / "figure_numbers.csv", index=False)
    seeds = d.groupby(["model", "weather_scenario"]).rep.nunique()
    print(f"Seeds per model and scenario: min {seeds.min()}, max {seeds.max()}")
    # dataset figure (raw data only, figure_datasets.py), so that one run makes every figure of the paper
    import subprocess
    here = Path(__file__).resolve().parent
    subprocess.run([sys.executable, str(here / "figure_datasets.py"), "--out", str(out / "fig_datasets.pdf")],
                   check=True, stdout=subprocess.DEVNULL)
    print(f"Written to {out}/")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--results", default="results")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--block", type=int, default=BLOCK_WEEKS)
    ap.add_argument("--out", default="results/paper_figures")
    ap.add_argument("--redraw-horizon", metavar="CSV",
                    help="only redraw fig_mase_by_horizon from the mase_by_horizon rows of this CSV")
    a = ap.parse_args()
    if a.redraw_horizon:
        Path(a.out).expanduser().mkdir(parents=True, exist_ok=True)
        return redraw_mase_by_horizon(a.redraw_horizon, a.out)
    models = sorted({m for sc in FAM.values() for m, _ in sc.values()})
    d = load(Path(a.results).expanduser(), models=models,
             scenarios=["clean_only", "degraded", "degraded_x150", "degraded_x200"])
    make_figures(d, a.out, a.boot, a.block)


if __name__ == "__main__":
    main()
