# Numbers behind the paper (reference copies)

The outputs of the analysis as used in the paper. The detailed results are in `results/`; the full hourly
forecasts (about 2 GB) and the run logs are not included.

| File | What | Made by |
|---|---|---|
| `results/tuning/` | the 192 tuning files the evaluation used (newest per model, city, covariate set, horizon) | `forecasting/models/tuning/*` |
| `tuning_starts.csv` | start time of every tuning search (from the run logs; columns host and job: the machine and SLURM job) | `analysis/effort.py extract-starts` |
| `timing/timing_cpu.csv`, `timing_gpu.csv` | runtime per window (CPU: 16 cores; GPU: one H100) | `forecasting/timing_benchmark.py` |
| `effort.csv`, `effort_rows.tex` | Table effort (tuning and forecasting time) | `analysis/effort.py` |
| `hyperparameters_stat_rows.tex`, `hyperparameters_xgb_rows.tex` | Tables hyperparameters_stat, hyperparameters_xgb | `analysis/hyperparameters.py` |
| `core/`, `ci_checks/` | repetition spread, lag-1 check, calendar encoding; CI block lengths and Bonferroni | `analysis/load_results.py`, `ci_checks.py` |
| `tables/` | comparisons with CIs, ranking, MASE by horizon and city, tex tables | `analysis/tables.py`, `tables_tex.py` |
| `figure_numbers.csv` | the numbers drawn in the figures | `analysis/figures.py` |
| `failed_fits.txt` | windows where ARIMA or SARIMAX failed and the fallback was used | `analysis/check_failed_fits.py --version 'statistical_*'` |

Reproduce the effort and hyperparameter tables from this folder alone:

    python analysis/effort.py
    python analysis/hyperparameters.py

`failed_fits.txt` needs the full hourly forecasts and `tuning_starts.csv` the run logs (not included).
Tuning time is reported only where every search of every city ran on the cluster and its start is in the
logs; otherwise the table shows n/a.

Columns of the result and timing files such as host, SLURM job, code commit and `git_dirty` record where and
with which code version a run was made; they are not used by the analysis.
