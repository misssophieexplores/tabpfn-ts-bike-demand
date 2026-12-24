# Usage

All commands run from the repository root.

## Setup

1. Main environment: `requirements.txt`, Python 3.11 (see the [README](../README.md)).
2. TabPFN-TS environment (`.tabpfn35_venv`), started by the runner as a separate process:

   ```bash
   TORCH_BACKEND=cu128 bash slurm/setup_tabpfn3_env.sh
   ```

   Without `TORCH_BACKEND` it installs the CPU version of torch (slow). The weights are downloaded on the first
   forecast: accept the licence at https://ux.priorlabs.ai, then set `HF_TOKEN` (Hugging Face) and `TABPFN_TOKEN`
   (your API key from that site).

## Data

Models with all covariates need visibility, which may not be redistributed. Add it with your own Visual Crossing
key, once per city (`seoul`, `london`, `washington`):

```bash
VISUALCROSSING_KEY=<your key> python data/provenance/recent/build_recent_data.py --city london --visibility-only
```

A run stopped by the daily limit continues where it stopped. Without `--visibility-only` the script rebuilds the
whole file from the trip records. Seoul: first download the 2024 and 2025 zip files by hand and put them in
`data/provenance/recent/raw/seoul/`.

## Runs

Move the saved results out first, then start all runs or one group (`tabpfn_ts`, `gradient_boosting`,
`statistical`, `neural`, `appendix`):

```bash
mkdir -p results_shipped && mv results/*_master_*.csv.gz results/forecasts_*.csv* results_shipped/
bash run_paper_experiments.sh tabpfn_ts
```

Finished runs are skipped when the script is started again.

## Tuning

The runs read the newest file per model, city, covariate set and horizon in `results/tuning/`. Files without
`_h<horizon>` are for 24 h. The scripts are in `forecasting/models/tuning/`. Their default settings are
those of the paper. For example, XGBoost in London at 24 h:

```bash
python forecasting/models/tuning/tune_direct.py --city london_2024_2025 --scenario clean_only --horizon 24
```

## Names in the result files

`results/detailed_results_master_<group>_2184h_rep<r>.csv.gz` has one row per forecast window.
`results/forecasts_*.csv` has the hourly forecasts of the windows that contain hours not scored.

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
| TabPFN-2.5 | `TabPFN_CalFix` | `tabpfn_calfix` |

`_NoWeather` (key `_noweather`): no covariates. `_WeatherOnly` (key `_weatheronly`): weather only.
`TabPFN*` without `_CalFix`: calendar encoding as released.

| `weather_scenario` | Weather input | Label in the analysis |
|---|---|---|
| `clean_only` | observed | S1 (no covariates), S2 (weather only), S3 (all covariates) |
| `degraded`, `degraded_x150`, `degraded_x200` | simulated forecast errors x1, x1.5, x2 | S4, S5, S6 |

The column `MASE` is scaled with a season of 24 h; the analysis rescales it to 168 h (`analysis/weekly_scale.py`).
