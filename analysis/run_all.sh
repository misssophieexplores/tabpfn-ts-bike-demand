#!/bin/bash
# Every number, table and figure of the paper, in one run (30-60 min, mostly bootstrap).
#   bash analysis/run_all.sh <results folder> <output folder>
#   e.g. bash analysis/run_all.sh results paper_check
# Output folder:
#   tables/report.md                 all result numbers of the text (research-question comparisons, MASE, CIs)
#   tables/*.csv, tables/tex/        the result tables (CSV and LaTeX rows)
#   figures/*.pdf                    the figures; figures/figure_numbers.csv: every number shown in them
#   ci_checks/                       block lengths 1/2/4/8 weeks and Bonferroni intervals
#   core/                            repetition spread, lag-1 check, calendar-encoding check (report.md, *.csv)
# Written into the repository (fixed places):
#   results/paper/effort.csv, effort_rows.tex                 runtimes and tuning times
#   results/paper/hyperparameters_*_rows.tex                          hyperparameter tables
#   results/weather_validation/report.md, table_weather_validation_rows.tex, scale_factor_tqw.csv
#                                                                          simulated vs real weather errors (Table B.3, 1.08)
#   results/data_numbers/report.md                                    numbers not from the runs (weather
#                                                                          errors, outage, climate, demand)
set -e
cd "$(dirname "$0")/.."
RES="${1:?results folder}"; OUT="${2:?output folder}"
PY="${PYTHON:-$(command -v .venv/bin/python || command -v python)}"
mkdir -p "$OUT"
echo "0/7 core analysis (repetition spread, lag-1 check, calendar encoding)"
                            $PY analysis/load_results.py --results "$RES" --out "$OUT/core"
echo "1/7 tables";          $PY analysis/tables.py --results "$RES" --out "$OUT/tables"
echo "2/7 LaTeX rows";      $PY analysis/tables_tex.py --dir "$OUT/tables"
echo "3/7 figures";         $PY analysis/figures.py --results "$RES" --out "$OUT/figures"
echo "4/7 CI checks";       $PY analysis/ci_checks.py --results "$RES" --out "$OUT/ci_checks"
echo "5/7 effort";          $PY analysis/effort.py
echo "6/7 hyperparameters"; $PY analysis/hyperparameters.py
echo "7/7 other numbers";   $PY analysis/data_numbers.py
# The weather validation needs visibility (visibility_km), which the shipped data files do not have.
VIS=1; for f in data/*_2024_2025_BikeData.csv; do head -1 "$f" | grep -q visibility_km || VIS=0; done
if [ "$VIS" = 1 ]; then
    echo "weather validation"; $PY forecasting/weather/nwp/compare_sim_vs_real.py && $PY forecasting/weather/nwp/scale_factor_real_vs_sim.py
else
    echo "weather validation skipped: the data files have no visibility_km (README, Data); reference copy in results/weather_validation/"
fi
echo "Done: $OUT/tables/report.md, $OUT/figures/figure_numbers.csv, results/paper/, results/data_numbers/report.md"
