"""Robustness of the CIs of the research-question comparisons (CI tables by horizon and by city, column All).

1. Block length: the circular block bootstrap with blocks of 1, 2, 4 (paper) and 8 weeks.
2. Bonferroni: the 4-week CIs widened to the percentiles 2.5/k and 100 - 2.5/k, k = number of comparisons.
Reports for each comparison whether its CI excludes zero, and which comparisons change.

    python analysis/ci_checks.py --results results --out ci_checks
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tables import FAMS, run  # noqa: E402
from load_results import boot_weights, load, week_sums  # noqa: E402
from model_variants import ALL_SC, CITY  # noqa: E402

# the comparisons of the CI tables by horizon and by city (RQ1-RQ3), plus XGBoost_TS forecast weather vs S1 (text)
NAMED = ["TabPFN-TS vs XGBoost (direct), S1", "TabPFN-TS vs XGBoost-TS, S1",
         "TabPFN-TS, S3 vs S1 (gain)", "XGBoost (direct), S3 vs S1 (gain)",
         "difference gain S3: TabPFN-TS minus XGBoost (direct)",
         "TabPFN-TS vs XGBoost (direct), S3", "TabPFN-TS vs XGBoost-TS, S3",
         "TabPFN-TS, S4 vs S3 (loss)", "XGBoost (direct), S4 vs S3 (loss)",
         "difference loss S4: TabPFN-TS minus XGBoost (direct)",
         "TabPFN-TS, S4 vs S1 (gain)", "XGBoost (direct), S4 vs S1 (gain)",
         "difference gain S4: TabPFN-TS minus XGBoost (direct)",
         "TabPFN-TS vs XGBoost (direct), S4", "TabPFN-TS vs XGBoost-TS, S4"]
EXTRA = ["XGBoost-TS, S4 vs S1 (gain)"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--out", default="results/ci_checks")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    models = sorted({m for sc in FAMS.values() for m, _ in sc.values()})
    d = load(Path(a.results), models=models, scenarios=ALL_SC)
    cities = [c for c in CITY if c in set(d.dataset)]
    tasks = [(c, h) for c in cities for h in sorted(d.horizon.astype(int).unique())]
    ws = week_sums(d)
    rows, k = [], len(NAMED)
    for block in (1, 2, 4, 8):
        keep = {}
        run(ws, boot_weights(sorted(d.dataset.unique()), a.boot, block=block), {"all": tasks}, keep)
        for name in NAMED + EXTRA:
            if (name, "all") not in keep:
                rows.append(dict(comparison=name, block_weeks=block, ci="95 %", missing=True)); continue
            g, gb = keep[(name, "all")]
            levels = [("95 %", 2.5)] + ([(f"Bonferroni k={k}", 2.5 / k)] if block == 4 and name in NAMED else [])
            for label, q in levels:
                lo, hi = np.nanpercentile(gb, [q, 100 - q])
                rows.append(dict(comparison=name, block_weeks=block, ci=label, change_pct=g, ci_low=lo, ci_high=hi,
                                 significant=bool(lo > 0 or hi < 0)))
    r = pd.DataFrame(rows)
    r.to_csv(out / "ci_checks.csv", index=False)
    ref = r[(r.block_weeks == 4) & (r.ci == "95 %")].set_index("comparison").significant
    L = [f"# CI checks ({a.boot:,} resamples), column All\n",
         "Comparisons whose significance differs from the paper (4-week blocks, 95 %):\n"]
    ch = r[(r.ci_low.notna()) & (r.significant != r.comparison.map(ref))]
    L += [f"- {x.comparison}: {x.ci}, {x.block_weeks}-week blocks: {x.change_pct:.1f} ({x.ci_low:.1f} to {x.ci_high:.1f})\n"
          for x in ch.itertuples()] or ["- none\n"]
    L.append("\nAll rows:\n")
    L += [f"- {x.comparison} | {x.block_weeks} wk | {x.ci}: {x.change_pct:.1f} ({x.ci_low:.1f} to {x.ci_high:.1f})\n"
          for x in r[r.ci_low.notna()].itertuples()]
    (out / "report.md").write_text("".join(L))
    print("".join(L[:3 + len(ch)]))
    print(f"Written to {out}/")


if __name__ == "__main__":
    main()
