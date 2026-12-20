# A Pretrained Foundation Model for Weather-Aware Bike-Sharing Demand Forecasting

Code, data and results of the paper *A Pretrained Foundation Model for Weather-Aware Bike-Sharing Demand
Forecasting and Operational Decision Support* (Dächer and Bação; submitted, under review). How to cite: `CITATION.cff`.
DOI (all versions): https://doi.org/10.5281/zenodo.23617423

Version 2 of this repository belongs to the revised paper: data 2024-2025, evaluation year 2025. Versions 1.x
(data 2011-2018) belong to the first submission; they stay available as earlier versions of the same Zenodo
record and as the releases v1.x on GitHub.

## What the study does

- Hourly bike-sharing demand of Seoul, London and Washington, 1 Jan 2024 to 31 Dec 2025.
- Rolling-origin evaluation over 2025 (2 Jan to 31 Dec, 52 weeks) at the horizons 6, 24, 48 and 168 h:
  1,456, 364, 182 and 52 forecast windows per city (one window every 6, 24, 48 and 168 h). Each window uses
  the 91 days (2,184 h) before it as history.
- Error measure: MASE scaled by the seasonal naive forecast with period one week (m = 168) on the history of
  the window. The runs store the MASE with m = 24 (`PROTOCOL=paper1r`, column `MASE`); the analysis rescales
  it to m = 168 (`analysis/weekly_scale.py`). Confidence intervals: circular block bootstrap over the weeks
  of 2025 (4-week blocks, 10,000 resamples).
- Three repetitions with their own seeds (`results/seeds.json`; repetition 0 = seed 42). Models that are
  deterministic and get no simulated forecast errors (ARIMA, Prophet, SNaive, and every model with observed
  weather or no covariates that is deterministic) are run once, in repetition 0.

### Models

| Name in the paper | Model key(s) | What it is |
|---|---|---|
| TabPFN-TS | `tabpfn35t_calfix` | the TabPFN-3.5 regressor (checkpoint `tabpfn-v3.5-20260909.safetensors`, the default of tabpfn 10.0.0; versions pinned in `requirements-tabpfn35.txt`) on the feature table of tabpfn-time-series 1.0.9, with the corrected calendar encoding (`forecasting/models/calendar_fix.py`, `forecasting/models/ts_features.py`); zero-shot, no tuning |
| XGBoost | `xgboost_direct` | direct strategy, one model for all lead times; lagged demand, lead time, calendar features and covariates |
| XGBoost-TS | `xgboost_ts_calfix` | XGBoost on the same feature table as TabPFN-TS, without lagged demand |
| SARIMAX, ARIMA | `sarimax`, `arima` | `pmdarima` orders, `statsmodels` fit |
| Prophet, NeuralProphet | `prophet`, `prophet_covariates`, `neuralprophet` | `prophet`, `neuralprophet` |
| SNaive | `seasonal_naive_weekly` | the same hour one week earlier |

XGBoost, XGBoost-TS and NeuralProphet are trained with the absolute error (`TRAIN_LOSS=mae`).

Two checks in the appendix use further variants: TabPFN-2.5 (`tabpfn_calfix`, `tabpfn_calfix_noweather`;
Table E.10) and TabPFN-3.5 with the calendar encoding as released (`tabpfn35t`, `tabpfn35t_noweather`;
Table E.9). The code also contains models that are not part of this paper (recursive XGBoost, LightGBM,
TimesFM, Kumo, holiday-and-season covariate sets). They are not needed to reproduce it.

### Covariate sets and scenarios

Suffix in the paper: none = all covariates (weather, holiday, season); `_WO` = weather only;
`_NC` = no covariates.

| Paper | Internal scenario | Model key suffix | Weather input |
|---|---|---|---|
| no covariates (`_NC`) | `clean_only` (no weather used) | `_noweather` (Prophet: `prophet`) | none |
| weather only (`_WO`) | `clean_only` | `_weatheronly` | observed |
| all covariates, observed weather | `clean_only` | none (Prophet: `prophet_covariates`) | observed |
| forecast weather, errors x1 / x1.5 / x2 | `degraded` / `degraded_x150` / `degraded_x200` | none | simulated forecast errors at 1, 1.5 and 2 times the measured size |

In the result files the models without covariates are named `<Model>_NoWeather` (paper: `_NC`) and the
weather-only variants `<Model>_WeatherOnly` (paper: `_WO`); `Seasonal_Naive_Weekly` is SNaive.
`TabPFN35T_CalFix` is TabPFN-TS, `XGBoost_Direct` is XGBoost, `XGBoost_TS_CalFix` is XGBoost-TS.

The analysis outputs (`results/paper/tables/*.csv`, `report.md`, `figure_numbers.csv`) label the scenarios
S1-S6 and the families by name (`analysis/model_variants.py`):

| Label | Paper |
|---|---|
| S1 | no covariates (`_NC`) |
| S2 | weather only (`_WO`), observed weather |
| S3 | all covariates, observed weather |
| S4, S5, S6 | all covariates, forecast weather with errors x1, x1.5, x2 |
| XGBoost (direct) | XGBoost |

The simulated errors are calibrated on archived ECMWF IFS forecasts against ERA5/ERA5-Land reanalysis
(and NOAA ISD station reports for visibility; `forecasting/weather/nwp/`, calibration files in
`forecasting/weather/nwp/calibration/`). Only forecasts known at the issue time are used. The seed of a
forecast window is: weather seed of the repetition + 10,000 x horizon + window index + a city term
(10,000,000 x (CRC32 of the city name mod 1000); `forecasting/weather/weather_processor.py`), so the cities
draw different random numbers.

## Contents

| Path | Content |
|---|---|
| `forecasting/` | models, experiment runner (`main.py`), tuning (`models/tuning/`), weather-error simulation (`weather/`), tests (`testing/`) |
| `data/` | hourly data 2024-2025 of the three cities (without visibility, see "Data") and `provenance/`, the script that builds them |
| `run_paper_experiments.sh` | all forecasting runs of the paper on one machine, one after another |
| `slurm/` | the SLURM scripts with which the runs were made on our cluster (machine-specific; see "Runs") |
| `analysis/` | analysis, tables and figures; `analysis/run_all.sh` runs all of it |
| `results/*.csv.gz` | detailed results of every run: one row per model, city, horizon, scenario and window |
| `results/forecasts_*.csv` | hourly forecasts, only of the windows that contain an hour that is not scored (see "Hours not scored") |
| `results/tuning/` | the tuned settings used by the runs (192 files) |
| `results/seeds.json` | the seeds of the three repetitions |
| `results/paper/` | reference copies of the paper's numbers: tables, figure numbers, runtimes, tuned settings, failed fits, core checks, CI checks |
| `results/data_numbers/`, `results/weather_validation/`, `results/tabpfn_ts_calendar_check/` | reference copies of the data numbers, the validation of the simulated errors and the calendar-encoding check |

### Not in this repository

- Visibility (`visibility_km`, Visual Crossing): its terms do not allow redistribution (see "Data").
- The raw trip records and raw weather downloads: the build script downloads them again (see "Data").
- The full hourly forecasts of all runs (about 2 GB). Only `analysis/check_failed_fits.py` needs them; its
  output is `results/paper/failed_fits.txt`.
- The run logs. Only `analysis/effort.py extract-starts` (tuning times) needs them; its output is
  `results/paper/tuning_starts.csv`.
- The TabPFN-3.5 weights (see "Setup").

## Setup

Python 3.11. Main environment (all models except TabPFN-TS, and the analysis):

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`requirements.txt` is the environment of the runs. `requirements-cluster.txt` lists the versions on the
cluster. `requirements-dev.txt` lists the versions of a development machine (numpy 2, without prophet,
neuralprophet and holidays); use `requirements.txt`.

Unit tests (main environment):

```bash
.venv/bin/python -m pytest forecasting/testing
```

About 30 tests are skipped: they need files of the first submission (2011-2018 data and its Seoul
calibration) or code of models that are not part of this paper.

The tuning and result files were made in the development repository, whose commits are not public. Their
provenance names those commits and records `git_dirty: true`, so every run prints a warning that a tuning
file was "tuned with uncommitted code changes"; this is expected. The ARIMA, SARIMAX and Prophet runs of the
second machine used the same versions of numpy, statsmodels, pmdarima and prophet;
only packages these models do not use (tabpfn, tabpfn-time-series) differed.

TabPFN-TS runs the TabPFN-3.5 regressor in a second environment (`.tabpfn35_venv`, versions of `requirements-tabpfn35.txt`),
because it needs other versions of numpy and torch; the experiment runner starts it as a separate process
(`forecasting/servers/run_tabpfn3_server.py`). On a machine with an NVIDIA GPU (the paper used an H100,
CUDA 12.8):

```bash
TORCH_BACKEND=cu128 bash slurm/setup_tabpfn3_env.sh 3.5
```

Without `TORCH_BACKEND` the CPU version of torch is installed (slow). The script installs `uv` if it is
missing, builds the environment from `requirements-tabpfn35.txt`, writes the resolved versions to
`requirements-tabpfn35-resolved.txt` and makes one test forecast. The TabPFN-3.5 weights
(`tabpfn-v3.5-20260909.safetensors`) are downloaded by `tabpfn` on the first forecast: accept the licence of
Prior Labs at https://ux.priorlabs.ai and log in to Hugging Face (`HF_TOKEN`) first. TabPFN-2.5 (Table E.10)
runs in the main environment (tabpfn 6.4.1, tabpfn_time_series 1.0.9) with the default checkpoint of
tabpfn 6.4.1, which `tabpfn` downloads on the first forecast.

Weights & Biases logging is off unless `WANDB_MODE` is set.

## Data

`data/<City>_2024_2025_BikeData.csv`: hourly rentals, weather (Open-Meteo), holiday and season.
`data/provenance/recent/build_recent_data.py` builds them from the public trip records of each city
(it downloads the London and Washington records; the Seoul records must be downloaded by hand from the Seoul
Open Data Plaza into the folder the script names). The reports next to it give the number of filled-in hours.

The build script always adds visibility from Visual Crossing (all three cities) and stops without a key,
so it needs your own Visual Crossing key:

```bash
VISUALCROSSING_KEY=<your key> python data/provenance/recent/build_recent_data.py --city london
```

To add only visibility to the shipped files (no rebuild, so the other columns stay as in the paper):

```bash
VISUALCROSSING_KEY=<your key> python data/provenance/recent/build_recent_data.py --city london --visibility-only
```

Visibility is 17,544 hourly records per city (2024-2025), 52,632 for the three cities, requested one month
at a time; each month is saved as it arrives, so a run stopped by the daily limit of a Visual Crossing plan
continues where it stopped. `data/SHA256SUMS` holds the checksums of the shipped data files
(`cd data && sha256sum -c SHA256SUMS`, before visibility is added).

The analysis reads the data files in `data/` (for the weekly scaling and the data numbers) but not
visibility; only the validation of the simulated errors (`compare_sim_vs_real.py`) needs it and is skipped
without it. Re-running the models with all covariates needs visibility. A rebuild downloads the trips and
the weather again; the weather values of Open-Meteo can be revised later, so a rebuilt file can differ
slightly from the files used in the paper.

## Runs

Every result file is named `detailed_results_master_<group>_2184h_rep<r>.csv(.gz)`: one file per model
group and repetition. The groups:

| Group | What |
|---|---|
| `tabpfn_ts` | TabPFN-TS (TabPFN-3.5, corrected calendar encoding): all covariate sets, all scenarios, 3 repetitions |
| `gradient_boosting` | XGBoost and XGBoost-TS: all covariate sets, all scenarios, 3 repetitions |
| `statistical` | SNaive (daily and weekly), ARIMA, SARIMAX, Prophet with their covariate sets; repetition 0, and SARIMAX and Prophet with all covariates also in repetitions 1-2 with simulated forecast errors |
| `neural` | NeuralProphet with its covariate sets, 3 repetitions |
| `appendix` | TabPFN-2.5 (`TabPFN_CalFix*`, Table E.10; `TabPFN`, `TabPFN_NoWeather` with the released calendar encoding) and TabPFN-3.5 with the released calendar encoding (`TabPFN35T`, `TabPFN35T_NoWeather`, repetition 0; Table E.9) |

Each model, city, horizon, scenario and repetition is in exactly one file. ARIMA, SARIMAX, Prophet and
NeuralProphet use the settings tuned at each horizon (see "Tuning"). The paper's runs were made in batches on
a SLURM cluster (`slurm/run_experiments.sh`, `slurm/cov_submit.sh`; these scripts write the batch names of
that time) and on a second machine with the same settings; the shipped files hold the rows the paper uses,
regrouped by model family.

To redo all runs on one machine (several weeks; TabPFN-TS needs a GPU to finish in reasonable time):

```bash
bash run_paper_experiments.sh   # or one group: tabpfn_ts | gradient_boosting | statistical | neural | appendix
```

It writes to the same group names, as `.csv` files. The shipped results are `.csv.gz`
files with the same names, and the analysis reads both. So move the shipped results out first (the script
stops if they are there):

```bash
mkdir -p results_shipped && mv results/*_master_*.csv.gz results/forecasts_*.csv* results_shipped/
```

A finished model, city, horizon and scenario is skipped when the script is started again. One single run,
e.g. XGBoost in London, repetition 0:

```bash
PROTOCOL=paper1r REPETITION=0 MODEL_SEED=42 WEATHER_SEED=42 RESULTS_VERSION=myrun_2184h_rep0 \
TRAIN_HOURS=2184 N_FOLDS=52 TUNE_FOLDS=91 SCALE_ON_HISTORY=1 DIRECT_ORIGIN_STRIDE=6 TRAIN_LOSS=mae \
ONLY_SCENARIOS=clean_only,degraded python forecasting/main.py --cities london_2024_2025 --models xgboost_direct
```

The analysis reads only the groups listed in `GROUPS` (`analysis/load_results.py`); to include a run under
another name (here `myrun`), add `"myrun"` to that list. A model, city, horizon, scenario and fold found in
two files stops the analysis with an error.

ARIMA, SARIMAX, Prophet and NeuralProphet run at 24 h with the 24-h tuning and at 6, 48 and 168 h with
`STAT_PER_HORIZON=1`, the settings tuned at that horizon; where that tuning found the same settings as at
24 h, the model is the same.

### Tuning

The tuned settings are in `results/tuning/` (newest file per model, city, covariate set and horizon; the
runs take the newest). File names: `<model>_best_params_<city>_<covariate set>_2184[_h<horizon>]_<date>.json`.
Covariate set: `clean_only` = all covariates, `no_weather` = `_NC`, `weather_only` = `_WO`; ARIMA and
Prophet files without a covariate set are the models without covariates (`prophet_*_2184` = Prophet_NC).
Horizon: XGBoost and XGBoost-TS files always carry it (`_h6`, `_h24`, `_h48`, `_h168`); for ARIMA, SARIMAX,
Prophet and NeuralProphet a file without a horizon tag is tuned at 24 h. To tune again (writes new files
that the runs then use):

```bash
TRAIN_HOURS=2184 N_FOLDS=52 TUNE_FOLDS=91 SCALE_ON_HISTORY=1 DIRECT_ORIGIN_STRIDE=6 TRAIN_LOSS=mae TUNE_HORIZON=6 \
python forecasting/models/tuning/tune_sarimax.py --city london_2024_2025 --scenario no_weather
```

XGBoost and XGBoost-TS (100 trials; at most 42 h per XGBoost search, as in the paper; `slurm/tune_task.sh`):

```bash
export TRAIN_HOURS=2184 N_FOLDS=52 TUNE_FOLDS=91 SCALE_ON_HISTORY=1 DIRECT_ORIGIN_STRIDE=6 TUNE_TIMEOUT_H=42 TRAIN_LOSS=mae
python forecasting/models/tuning/tune_direct.py --library xgboost --city london_2024_2025 --scenario clean_only --horizon 24 --trials 100
python forecasting/models/tuning/tune_xgboost_ts.py --calfix --city london_2024_2025 --scenario clean_only --horizon 24 --trials 100
```

`--scenario`: `clean_only`, `no_weather` or `weather_only`. ARIMA, SARIMAX, Prophet, NeuralProphet:
`tune_arima.py`, `tune_sarimax.py`, `tune_prophet.py`, `tune_neuralprophet.py` in the same folder, with
`TUNE_HORIZON=<h>` (`slurm/stat_tune_task.sh`, `slurm/tune_one.sh`).

### Runtimes

`forecasting/timing_benchmark.py` times every model on the same 10 windows per city and horizon, on one
node (`bash slurm/run_experiments.sh y25_timing <job to wait for>` on SLURM; it writes
`results/timing_cpu.csv` and `results/timing_gpu.csv`). The runtimes of the paper are in
`results/paper/timing/`.

## Reproducing the tables, figures and numbers

All in one run (a few minutes), with the results of this repository:

```bash
bash analysis/run_all.sh results paper_check
```

It has three parts:
1. Data and weather (no model results): `analysis/data_numbers.py`,
   `forecasting/weather/nwp/compare_sim_vs_real.py`, `scale_factor_real_vs_sim.py`.
2. Results: `analysis/load_results.py` (repetition spread, lag-1 check, calendar encoding),
   `tables.py`, `tables_tex.py`, `figures.py`, `ci_checks.py` (block lengths 1, 2, 4 and 8 weeks, Bonferroni).
   All read the results through `analysis/load_results.py`.
3. Runtimes and tuned settings: `effort.py`, `hyperparameters.py`.

Outputs: parts 1 and 3 write into `results/data_numbers/`, `results/weather_validation/` and
`results/paper/` (they overwrite the reference copies: keep an unchanged copy of the repository and compare
with `diff -r`). Part 2 writes into
`paper_check/core`, `paper_check/tables`, `paper_check/figures` and `paper_check/ci_checks`; their reference
copies are `results/paper/core`, `results/paper/tables`, `results/paper/figure_numbers.csv` and
`results/paper/ci_checks`. The figure files are named `fig_<name>.pdf`; in the paper's LaTeX source they are
`fig_<name>_y25.pdf`. The paper uses 8 of them: `datasets`, `mase_by_scenario`, `skill_score_heatmap`,
`mase_by_horizon`, `win_rate_heatmap`, `scenario_skill_score_heatmap`, `scenario_win_rate_heatmap` and
`gain_and_lead`; the others (and the PNG copies) are extra views of the same numbers. `tables_tex.py` writes the LaTeX rows of the result tables as in the paper (`paper_check/tables/tex/`).
Some CSV files can differ from the reference copies in the last digits (about 1e-14, floating-point
rounding); compare the LaTeX rows and the reports, which are rounded as in the paper.

### Hours not scored

Besides the imputed hours, these hours of 2025 are not scored: the 16 hours of 5 Aug 2025 in London that
are not imputed (a data outage), and the repeated clock hour at the end of daylight saving in London
(26 Oct 2025, 01:00) and Washington (2 Nov 2025, 01:00). Five forecast windows have no scored hour left
(6,157 of 6,162 windows are scored). The analysis rescores
the windows that contain them from the hourly forecasts (`OUTAGES` in `analysis/load_results.py`). The
`results/forecasts_*.csv` files hold exactly these windows, so the numbers are the same as with the full
forecasts.

## Version names in the code

Some code comments name earlier code versions: v7 is the code of the first submission (2011-2018 data,
releases v1.x of this repository); v8 added direct XGBoost, XGBoost-TS, the weekly MASE scaling (m = 168)
and the weekly seasonal naive baseline; v9 results belong to another study and are not part of this paper.
`main.py --models v8` runs the model set of v8, not the runs of this paper (`run_paper_experiments.sh`).

## Licence and data sources

Code: MIT (`LICENSE`). The data files are derived from these sources; their terms apply:

| Source | Used for | Terms |
|---|---|---|
| Seoul Public Bike trip records (Seoul Open Data Plaza) | Seoul rentals | Korea Open Government Licence, type 1 |
| Transport for London cycle hire data | London rentals | TfL open data terms ("Powered by TfL Open Data") |
| Capital Bikeshare trip data | Washington rentals | Capital Bikeshare data licence agreement |
| Open-Meteo (ERA5, ERA5-Land; ECMWF IFS forecasts) | observed weather, forecast errors | data CC BY 4.0; the free Open-Meteo API is for non-commercial use (Open-Meteo terms of use) |
| ERA5, ERA5-Land (Copernicus Climate Change Service) | via Open-Meteo | Copernicus licence: "Contains modified Copernicus Climate Change Service information [2026]. Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains." |
| NOAA Integrated Surface Database | visibility reports for the error calibration | NOAA data policy |
| Python package `holidays` | public holidays | MIT |
| Visual Crossing | visibility (not included) | Visual Crossing terms of service |
| TabPFN-3.5 weights (Prior Labs) | TabPFN-TS (not included; downloaded by `tabpfn`) | Prior Labs licence, non-commercial use only; not MIT |
| TabPFN-2.5 weights (Prior Labs) | TabPFN-2.5, Table E.10 (not included; downloaded by `tabpfn` 6.4.1) | Prior Labs licence of TabPFN-2.5, non-commercial use only; not MIT |
