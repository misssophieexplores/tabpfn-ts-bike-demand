"""
LaTeX rows of the revision tables from the outputs of tables.py (no new numbers: only
formatting). Writes results/tables/tex/<table>.tex, one file per table body:
  ranking.tex          tab:cross_city_overall_ranking (observed weather: S1 and S3 variants)
  mae_rmse_city.tex    tab:mae_rmse_city
  mase_cross_city.tex  tab:mase_cross_city
  degradation_city.tex tab:degradation_city_all (S4 vs S3, % per city)
  ci_by_horizon.tex    tab:ci_by_horizon (Table E.7: RQ comparisons, all and by horizon)
  ci_by_city.tex       tab:ci_by_city (Table E.8: RQ comparisons, all and by city)
  gain_horizon.tex     tab:TabPFN_weather (S3 vs S1 by horizon)
  loss_horizon.tex     tab:degradation_horizon_top2 (S4 vs S3 by horizon)
Run from the repository root after tables.py:
  python analysis/tables_tex.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

T, XD, XTS, SN = "TabPFN-TS", "XGBoost (direct)", "XGBoost-TS", "SNaive"
BASE = {T: r"Tab\-PFN-TS", XD: "XGBoost", XTS: "XGBoost-TS",   # names as in the paper
        "NeuralProphet": r"Neural\-Prophet",
        "SARIMAX": "SARIMAX", "ARIMA": "ARIMA", "Prophet": "Prophet", SN: "SNaive"}
SUFFIX = {"S1": r"\_NC", "S2": r"\_WO", "S3": "", "S4": "", "S5": "", "S6": ""}   # as display_names.py
NOCOV = ("ARIMA", SN)
CITIES = ["Seoul", "London", "Washington"]
HORIZONS = [6, 24, 48, 168]
SCOPES = ["all", "6 h", "24 h", "48 h", "168 h", *CITIES]


def name(fam, s):
    return BASE[fam] + ("" if fam in NOCOV else SUFFIX[s])


def neg(x, d=1):
    """number with a math minus for negative values (no minus for values that round to zero)"""
    x = round(float(x), d) + 0.0
    return rf"\({x:.{d}f}\)" if x < 0 else f"{x:.{d}f}"


def bound(x, d=1):
    """CI bound: a negative bound that rounds to zero keeps its minus (\\(-0.0\\)), as in the paper"""
    return rf"\(-{0:.{d}f}\)" if x < 0 and round(float(x), d) == 0 else neg(x, d)


def ci(lo, hi, d=1):
    return f"{bound(lo, d)} to {bound(hi, d)}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--dir", default="results/tables")
    a = ap.parse_args()
    D = Path(a.dir); out = D / "tex"; out.mkdir(parents=True, exist_ok=True)
    # outputs written before the renaming (e.g. 7 Dec) call the seasonal naive "Seasonal Naive (weekly)"
    old = "Seasonal Naive (weekly)"
    comp = pd.read_csv(D / "comparisons.csv")
    comp["comparison"] = comp.comparison.str.replace(old, SN, regex=False)
    rk, byc, byh, tm = (pd.read_csv(D / f).replace({"family": {old: SN}})
                        for f in ("ranking.csv", "by_city.csv", "by_horizon.csv", "task_metrics.csv"))
    c = comp.set_index(["comparison", "scope"])

    # observed weather: S1 and S3 variants, ranked by MASE
    r = rk[rk.scenario.isin(["S1", "S3"])].sort_values("MASE").reset_index(drop=True)
    L = []
    for i, x in r.iterrows():
        sk = "0.0 & ---" if x.family == SN else f"{neg(x.skill_pct)} & {ci(x.skill_ci_low, x.skill_ci_high)}"
        note = rf"\textsuperscript{{a}}" if x.n_tasks < 12 else ""
        L.append(f"{i + 1} & {name(x.family, x.scenario)}{note} & {x.sMAPE:.1f} & {x.MASE:.3f} & {sk} \\\\")
    (out / "ranking.tex").write_text("\n".join(L) + "\n")
    order = [(x.family, x.scenario) for x in r.itertuples()]

    L = []
    for fam, s in order:
        cells = []
        for city in CITIES:
            g = byc[(byc.family == fam) & (byc.scenario == s) & (byc.city == city)]
            cells += [f"{g.MAE.iloc[0]:,.1f}".replace(",", "{,}"), f"{g.RMSE.iloc[0]:,.1f}".replace(",", "{,}")] \
                if len(g) else ["---", "---"]
        L.append(f"{name(fam, s)} & " + " & ".join(cells) + r" \\")
    (out / "mae_rmse_city.tex").write_text("\n".join(L) + "\n")

    def task_row(fam, s):
        cells = []
        for city in CITIES:
            for h in HORIZONS:
                g = tm[(tm.family == fam) & (tm.scenario == s) & (tm.city == city) & (tm.horizon == h)]
                cells.append(f"{g.MASE.iloc[0]:.3f}" if len(g) else "---")
        return f"{name(fam, s)} & " + " & ".join(cells) + r" \\"
    L = [task_row(f, s) for f, s in [(T, "S3"), (XD, "S3"), (XTS, "S3"), (T, "S1"), (XD, "S1"), (XTS, "S1"),
                                     (SN, "S1")]]
    L += [r"\midrule", r"\multicolumn{13}{l}{\textit{Forecast weather}} \\"]
    L += [task_row(f, "S4") for f in (T, XD, XTS)]
    (out / "mase_cross_city.tex").write_text("\n".join(L) + "\n")

    L = []
    for fam in (T, XD, XTS, "SARIMAX", "NeuralProphet", "Prophet"):
        k = f"{fam}, S4 vs S3 (loss)"
        L.append(f"{BASE[fam]} & " + " & ".join(neg(c.loc[(k, city)].change_pct) if (k, city) in c.index else "---"
                                                for city in CITIES) + r" \\")
    (out / "degradation_city.tex").write_text("\n".join(L) + "\n")

    rows = [("RQ1", r"Tab\-PFN-TS\_NC vs.\ XGBoost\_NC", "TabPFN-TS vs XGBoost (direct), S1"),
            ("RQ1", r"Tab\-PFN-TS\_NC vs.\ XGBoost-TS\_NC", "TabPFN-TS vs XGBoost-TS, S1"),
            ("RQ2", r"Tab\-PFN-TS, observed weather vs.\ without covariates", "TabPFN-TS, S3 vs S1 (gain)"),
            ("RQ2", r"XGBoost, observed weather vs.\ without covariates", "XGBoost (direct), S3 vs S1 (gain)"),
            ("RQ2", r"Difference, Tab\-PFN-TS minus XGBoost (points)", "difference gain S3: TabPFN-TS minus XGBoost (direct)"),
            ("RQ2", r"Tab\-PFN-TS vs.\ XGBoost, observed weather", "TabPFN-TS vs XGBoost (direct), S3"),
            ("RQ2", r"Tab\-PFN-TS vs.\ XGBoost-TS, observed weather", "TabPFN-TS vs XGBoost-TS, S3"),
            ("RQ3", r"Tab\-PFN-TS, forecast vs.\ observed weather", "TabPFN-TS, S4 vs S3 (loss)"),
            ("RQ3", r"XGBoost, forecast vs.\ observed weather", "XGBoost (direct), S4 vs S3 (loss)"),
            ("RQ3", r"Difference, Tab\-PFN-TS minus XGBoost (points)", "difference loss S4: TabPFN-TS minus XGBoost (direct)"),
            ("RQ3", r"Tab\-PFN-TS, forecast weather vs.\ without covariates", "TabPFN-TS, S4 vs S1 (gain)"),
            ("RQ3", r"XGBoost, forecast weather vs.\ without covariates", "XGBoost (direct), S4 vs S1 (gain)"),
            ("RQ3", r"Difference, Tab\-PFN-TS minus XGBoost (points)", "difference gain S4: TabPFN-TS minus XGBoost (direct)"),
            ("RQ3", r"Tab\-PFN-TS vs.\ XGBoost, forecast weather", "TabPFN-TS vs XGBoost (direct), S4"),
            ("RQ3", r"Tab\-PFN-TS vs.\ XGBoost-TS, forecast weather", "TabPFN-TS vs XGBoost-TS, S4")]
    # Tables E.7 (all and by horizon) and E.8 (all and by city): label row, then the values with the CI below
    for fn, scopes in (("ci_by_horizon.tex", SCOPES[:5]), ("ci_by_city.tex", ["all", *CITIES])):
        n = len(scopes)
        L, grp = [], None
        for g, label, key in rows:
            if g != grp:
                if grp:
                    L.append(r"\midrule")
                L.append(rf"\multicolumn{{{n}}}{{@{{}}l}}{{\textit{{{g}}}}} \\*")
                grp = g
            else:
                L.append(rf"\cmidrule{{1-{n}}}")
            L.append(rf"\multicolumn{{{n}}}{{@{{}}l}}{{{label}}} \\*")
            cells = [rf"{neg(c.loc[(key, sc)].change_pct)}\newline{{\scriptsize({ci(c.loc[(key, sc)].ci_low, c.loc[(key, sc)].ci_high)})}}"
                     for sc in scopes]
            L.append(" & ".join(cells) + r" \\")
        (out / fn).write_text("\n".join(L) + "\n")

    def geo_h(fam, s, h):
        g = byh[(byh.family == fam) & (byh.scenario == s)]
        g = g if h is None else g[g.horizon == h]
        return float(np.exp(np.log(g.MASE).mean()))

    def hrow(h, sa, sb, keys, sign):
        """sign -1: improvement (decrease, shown positive); +1: increase (shown with +)"""
        sc = "all" if h is None else f"{h} h"
        cells = []
        for fam, k in zip((T, XD), keys):
            x = c.loc[(k, sc)]
            v = sign * x.change_pct
            lo, hi = sorted([sign * x.ci_low, sign * x.ci_high])
            shown = r"\(+%.1f\)" % v if sign > 0 else "%.1f" % v
            cells += ["%.3f" % geo_h(fam, sa, h), "%.3f" % geo_h(fam, sb, h), shown, ci(lo, hi)]
        label = r"Geo.\ mean" if h is None else str(h)
        return label + " & " + " & ".join(cells) + r" \\"

    specs = [("gain_horizon.tex", "S3", "S1", ("TabPFN-TS, S3 vs S1 (gain)", "XGBoost (direct), S3 vs S1 (gain)"), -1),
             ("loss_horizon.tex", "S3", "S4", ("TabPFN-TS, S4 vs S3 (loss)", "XGBoost (direct), S4 vs S3 (loss)"), 1)]
    for fn, sa, sb, keys, sign in specs:
        L = [hrow(h, sa, sb, keys, sign) for h in HORIZONS] + [r"\midrule", hrow(None, sa, sb, keys, sign)]
        (out / fn).write_text("\n".join(L) + "\n")
    print(f"Written to {out}/")


if __name__ == "__main__":
    main()
