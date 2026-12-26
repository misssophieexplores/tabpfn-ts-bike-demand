# Usage

All commands run from the repository root.

## Setup

1. Main environment, for all runs and tests (Python 3.11):

   ```bash
   python -m venv .venv && .venv/bin/pip install -r requirements.txt && source .venv/bin/activate
   ```

2. Only for TabPFN-3.5: accept the licence at https://ux.priorlabs.ai and set `HF_TOKEN` (Hugging Face) and `TABPFN_TOKEN` (your API key from that site). Then build its environment (`.tabpfn35_venv`), which the runner starts as a separate process:

   ```bash
   TORCH_BACKEND=cu128 bash slurm/setup_tabpfn3_env.sh
   ```

   The script replaces an existing `.tabpfn35_venv` and ends with test forecasts, which download the weights. Without `TORCH_BACKEND` it installs the CPU version of torch (slow).

## Data

Runs with weather (all covariates or weather only) need visibility, which may not be redistributed. Add it with your own Visual Crossing key (replace `YOUR_KEY`), once per city (`seoul`, `london`, `washington`):

```bash
VISUALCROSSING_KEY=YOUR_KEY python data/provenance/recent/build_recent_data.py --city london --visibility-only
```

This changes the files in `data/`.

A run stopped by the daily limit continues where it stopped. Without `--visibility-only` the script rebuilds the whole file from the trip records. Seoul: first download the 2024 and 2025 zip files by hand and put them in `data/provenance/recent/raw/seoul/`.

## Runs

Move the saved results out first, so that the analysis reads only the new ones:

```bash
mkdir -p results_shipped && mv results/*_master_*.csv.gz results/forecasts_*.csv* results_shipped/
```

All runs, then the analysis:

```bash
bash run_paper_experiments.sh
bash analysis/run_all.sh results paper_check
```

Forecasts of one group only (`tabpfn_ts`, `gradient_boosting`, `statistical`, `neural` or `appendix`); the analysis above needs all groups:

```bash
bash run_paper_experiments.sh tabpfn_ts
```

Finished runs are skipped when the script is started again.

## Tuning

The runs read the newest file per model, city, covariate set and horizon in `results/tuning/`. Files without `_h<horizon>` are for 24 h. The scripts are in `forecasting/models/tuning/`. Their default settings are those of the paper, except the horizon: ARIMA, SARIMAX, Prophet and NeuralProphet are tuned at 24 h unless `TUNE_HORIZON` is set (6, 48 or 168). For example, XGBoost in London at 24 h:

```bash
python forecasting/models/tuning/tune_direct.py --city london_2024_2025 --scenario clean_only --horizon 24
```

## Simulated weather forecasts

Training and tuning use observed weather. The `degraded` scenarios add forecast errors to the observed weather of the test window (Section 3.3 and Appendix B of the paper):

- **Temperature, humidity, wind speed:** errors of an earlier forecast whose last required lead time was valid by the forecast origin (the publication delay of the reference data is ignored).
- **Solar radiation, precipitation, visibility:** error statistics calculated retrospectively from the whole calibration period, including forecasts issued after the test window.
- **Snow depth:** the last observed value.

## Verification

The script repeats a sample of the forecasts on a SLURM cluster and compares them with `results/`. It needs both environments, a Git clone without changes and a separate folder with the three data files including visibility:

```bash
VERIFY_DATA=/absolute/path/to/data_with_visibility python3 verification/verify_reproduction.py
```

## Names in the result files

`results/detailed_results_master_<group>_2184h_rep<r>.csv.gz` has one row per forecast window. `results/forecasts_*.csv` has the hourly forecasts of the windows with the London outage or the repeated clock hour of autumn 2025, which the analysis leaves out of the scores.

| Model | In the result files | Key for `main.py --models` |
|---|---|---|
| TabPFN-TS | `TabPFN35T_CalFix` | `tabpfn35t_calfix` |
| XGBoost | `XGBoost_Direct` | `xgboost_direct` |
| XGBoost-TS | `XGBoost_TS_CalFix` | `xgboost_ts_calfix` |
| SARIMAX, ARIMA | `SARIMAX`, `ARIMA` | `sarimax`, `arima` |
| Prophet | `Prophet_Covariates` | `prophet_covariates` |
| Prophet without covariates | `Prophet` | `prophet` |
| NeuralProphet | `NeuralProphet` | `neuralprophet` |
| SNaive | `Seasonal_Naive_Weekly` | `seasonal_naive_weekly` |
| daily seasonal naive (diagnostic, not in the paper) | `Seasonal_Naive` | `seasonal_naive` |
| TabPFN-2.5 | `TabPFN_CalFix` | `tabpfn_calfix` |

`_NoWeather` (key `_noweather`): no covariates. `_WeatherOnly` (key `_weatheronly`): weather only. `TabPFN*` without `_CalFix`: calendar encoding as released.

| `weather_scenario` | Weather input | Label in the analysis |
|---|---|---|
| `clean_only` | observed | S1 (no covariates), S2 (weather only), S3 (all covariates) |
| `degraded`, `degraded_x150`, `degraded_x200` | simulated forecast errors x1, x1.5, x2 | S4, S5, S6 |

`git_commit` is a commit of the private development repository (`git_dirty`: with uncommitted changes) or, starting with `code:`, a code ID (`forecasting/provenance.py`).

The column `MASE` is scaled with a season of 24 h; the analysis rescales it to 168 h (`analysis/weekly_scale.py`).
