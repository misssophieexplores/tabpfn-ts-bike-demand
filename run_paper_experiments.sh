#!/bin/bash
# All forecasting runs of the paper, one after another, on one machine (no SLURM needed).
# Run from the repository root, after the setup of README.md (both environments):
#
#   bash run_paper_experiments.sh              everything (several weeks on one machine)
#   bash run_paper_experiments.sh baselines    one group only: baselines | perhorizon | covariates | tabpfn |
#                                              version (TabPFN-2.5, Table E.10) | calenc (released calendar encoding, Table E.9)
#
# It uses the tuned settings in results/tuning (the tuning is not repeated; see README.md, "Tuning").
# Results go to results/detailed_results_master_<version>_2184h_rep<r>.csv, the files the analysis reads.
# A finished (model, city, horizon, scenario) is skipped when the script is started again.
# The paper's own runs were split between a SLURM cluster and a second machine (slurm/, README.md); the
# settings below are the same.
# Weather-only variants (_WO) use observed weather only (S2). Deterministic models (no random seed:
# ARIMA, SARIMAX, Prophet, SNaive) run in repetition 0 only, except where simulated forecast errors are used.
set -eo pipefail
cd "$(dirname "$0")"
GROUP="${1:-all}"
# The shipped results (*.csv.gz) and new runs (*.csv) would be read together by the analysis.
if ls results/detailed_results_master_*.csv.gz >/dev/null 2>&1 && [ "${KEEP_SHIPPED:-0}" != 1 ]; then
    echo "results/ holds the shipped results (*.csv.gz). Move them out first, so that the analysis reads only your runs:"
    echo "  mkdir -p results_shipped && mv results/*_master_*.csv.gz results/forecasts_*.csv* results_shipped/"
    echo "(KEEP_SHIPPED=1 starts anyway; the analysis then reads the shipped and the new rows together.)"
    exit 1
fi
CITIES="seoul_2024_2025 london_2024_2025 washington_2024_2025"
WEATHER_SC="clean_only,degraded,degraded_x150,degraded_x200"   # S3 observed, S4-S6 forecast errors x1, x1.5, x2
export WANDB_MODE="${WANDB_MODE:-disabled}" PYTHONUNBUFFERED=1
PY="${PYTHON:-.venv/bin/python}"

seeds() {   # MODEL_SEED and WEATHER_SEED of repetition $1 (results/seeds.json)
    "$PY" -c "import json,sys; s=json.load(open('results/seeds.json'))['repetitions'][sys.argv[1]]; print(f\"MODEL_SEED={s['model_seed']} WEATHER_SEED={s['weather_seed']}\")" "$1"
}
run() {     # $1 results version, $2 repetition, $3 extra settings, $4 models
    local v="$1" r="$2" extra="$3" models="$4" c
    for c in $CITIES; do
        echo "== $(date '+%F %T') $v rep $r | $c | $models | $extra"
        env PROTOCOL=paper1r REPETITION="$r" $(seeds "$r") RESULTS_VERSION="${v}_2184h_rep$r" \
            TRAIN_HOURS=2184 N_FOLDS=52 TUNE_FOLDS=91 SCALE_ON_HISTORY=1 DIRECT_ORIGIN_STRIDE=6 TRAIN_LOSS=mae \
            $extra "$PY" forecasting/main.py --cities "$c" --models $models
    done
}

# 1. Settings tuned at each horizon (XGBoost, XGBoost-TS) and the 24-h-tuned baselines (results r1y25mae, r1y25base).
#    Models with simulated forecast errors run in every repetition; models without (deterministic) in repetition 0.
if [ "$GROUP" = all ] || [ "$GROUP" = baselines ]; then
    for r in 0 1 2; do
        run r1y25mae "$r" "ONLY_SCENARIOS=$WEATHER_SC" "xgboost_direct xgboost_ts_calfix neuralprophet"
        run r1y25mae "$r" "ONLY_SCENARIOS=clean_only" "xgboost_direct_noweather xgboost_direct_weatheronly xgboost_ts_calfix_noweather xgboost_ts_calfix_weatheronly neuralprophet_noweather"
        if [ "$r" = 0 ]; then
            run r1y25base 0 "ONLY_SCENARIOS=clean_only" "seasonal_naive seasonal_naive_weekly arima prophet"
            run r1y25base 0 "ONLY_SCENARIOS=$WEATHER_SC" "sarimax"
        else
            run r1y25mae "$r" "ONLY_SCENARIOS=degraded,degraded_x150,degraded_x200" "sarimax"
        fi
    done
fi

# 2. ARIMA, SARIMAX, Prophet and NeuralProphet at 6, 48 and 168 h with the settings tuned at that horizon (r1y25perh).
#    Where these settings equal the 24-h ones, the run is skipped and the analysis uses the results of step 1.
if [ "$GROUP" = all ] || [ "$GROUP" = perhorizon ]; then
    for h in 6 48 168; do
        P="ONLY_HORIZONS=$h STAT_PER_HORIZON=1"
        run r1y25perh 0 "$P ONLY_SCENARIOS=clean_only" "arima prophet"
        for r in 0 1 2; do
            run r1y25perh "$r" "$P ONLY_SCENARIOS=clean_only" "neuralprophet_noweather"
            if [ "$r" = 0 ]; then run r1y25perh 0 "$P ONLY_SCENARIOS=$WEATHER_SC" "sarimax neuralprophet"
            else run r1y25perh "$r" "$P ONLY_SCENARIOS=degraded,degraded_x150,degraded_x200" "sarimax"
                 run r1y25perh "$r" "$P ONLY_SCENARIOS=$WEATHER_SC" "neuralprophet"; fi
        done
    done
fi

# 3. The covariate sets of SARIMAX, Prophet and NeuralProphet (_NC, _WO, all covariates), tuned per horizon (r1y25cov).
if [ "$GROUP" = all ] || [ "$GROUP" = covariates ]; then
    for h in 6 24 48 168; do
        P="ONLY_HORIZONS=$h STAT_PER_HORIZON=1"
        run r1y25cov 0 "$P ONLY_SCENARIOS=clean_only" "sarimax_noweather sarimax_weatheronly prophet_weatheronly"
        run r1y25cov 0 "$P ONLY_SCENARIOS=$WEATHER_SC" "prophet_covariates"
        for r in 0 1 2; do
            run r1y25cov "$r" "$P ONLY_SCENARIOS=clean_only" "neuralprophet_weatheronly"
            [ "$r" = 0 ] || run r1y25cov "$r" "$P ONLY_SCENARIOS=degraded,degraded_x150,degraded_x200" "prophet_covariates"
        done
    done
fi

# 4. TabPFN-TS (TabPFN-3.5, corrected calendar encoding; second environment, a GPU is strongly advised; r1y25t35).
if [ "$GROUP" = all ] || [ "$GROUP" = tabpfn ]; then
    for r in 0 1 2; do
        run r1y25t35 "$r" "ONLY_SCENARIOS=$WEATHER_SC" "tabpfn35t_calfix"
        run r1y25t35 "$r" "ONLY_SCENARIOS=clean_only" "tabpfn35t_calfix_noweather tabpfn35t_calfix_weatheronly"
    done
fi

# 5. TabPFN-2.5 (first environment, tabpfn 6.4.1; the version check, Table E.10): all covariates with observed
#    weather and errors x1, x1.5, x2; no covariates; weather only (observed weather).
if [ "$GROUP" = all ] || [ "$GROUP" = version ]; then
    for r in 0 1 2; do
        run r1y25mae "$r" "ONLY_SCENARIOS=$WEATHER_SC" "tabpfn_calfix"
        run r1y25mae "$r" "ONLY_SCENARIOS=clean_only,degraded" "tabpfn_calfix_noweather"
        run r1y25mae "$r" "ONLY_SCENARIOS=clean_only" "tabpfn_calfix_weatheronly"
    done
fi

# 6. TabPFN-3.5 with the calendar encoding as released (second environment; Table E.9), repetition 0,
#    observed weather and errors x1.
if [ "$GROUP" = all ] || [ "$GROUP" = calenc ]; then
    run r1y25t35 0 "ONLY_SCENARIOS=clean_only,degraded" "tabpfn35t tabpfn35t_noweather"
fi
echo "Done $(date '+%F %T'). Analysis: bash analysis/run_all.sh results paper_check"
