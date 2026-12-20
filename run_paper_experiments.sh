#!/bin/bash
# All forecasting runs of the paper, one after another, on one machine (no SLURM needed).
# Run from the repository root, after the setup of README.md (both environments):
#
#   bash run_paper_experiments.sh              everything (several weeks on one machine)
#   bash run_paper_experiments.sh statistical  one group only: tabpfn_ts | gradient_boosting | statistical |
#                                              neural | appendix
#
# Groups (one results file per group and repetition):
#   tabpfn_ts          TabPFN-TS (TabPFN-3.5, corrected calendar encoding; second environment, GPU advised)
#   gradient_boosting  XGBoost and XGBoost-TS
#   statistical        seasonal naive, ARIMA, SARIMAX, Prophet
#   neural             NeuralProphet
#   appendix           TabPFN-2.5 (Table E.10) and TabPFN-3.5 with the released calendar encoding (Table E.9)
# Every model runs with the settings tuned at each horizon (results/tuning; the tuning is not repeated, see
# README.md, "Tuning"). Results go to results/detailed_results_master_<group>_2184h_rep<r>.csv, the files the
# analysis reads.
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

# ARIMA, SARIMAX, Prophet and NeuralProphet: 24 h with the 24-h tuning; 6, 48 and 168 h with the tuning of that
# horizon (STAT_PER_HORIZON=1; where it found the same settings as at 24 h, the model is the same).
PERH="6 48 168"

if [ "$GROUP" = all ] || [ "$GROUP" = tabpfn_ts ]; then
    for r in 0 1 2; do
        run tabpfn_ts "$r" "ONLY_SCENARIOS=$WEATHER_SC" "tabpfn35t_calfix"
        run tabpfn_ts "$r" "ONLY_SCENARIOS=clean_only" "tabpfn35t_calfix_noweather tabpfn35t_calfix_weatheronly"
    done
fi

if [ "$GROUP" = all ] || [ "$GROUP" = gradient_boosting ]; then
    for r in 0 1 2; do
        run gradient_boosting "$r" "ONLY_SCENARIOS=$WEATHER_SC" "xgboost_direct xgboost_ts_calfix"
        run gradient_boosting "$r" "ONLY_SCENARIOS=clean_only" "xgboost_direct_noweather xgboost_direct_weatheronly xgboost_ts_calfix_noweather xgboost_ts_calfix_weatheronly"
    done
fi

# Deterministic models (no random seed) in repetition 0; SARIMAX and Prophet with all covariates also in
# repetitions 1-2 with forecast errors (other simulated errors in each repetition).
if [ "$GROUP" = all ] || [ "$GROUP" = statistical ]; then
    run statistical 0 "ONLY_SCENARIOS=clean_only" "seasonal_naive seasonal_naive_weekly"
    run statistical 0 "ONLY_HORIZONS=24 ONLY_SCENARIOS=clean_only" "arima prophet"
    run statistical 0 "ONLY_HORIZONS=24 ONLY_SCENARIOS=$WEATHER_SC" "sarimax"
    for r in 1 2; do run statistical "$r" "ONLY_HORIZONS=24 ONLY_SCENARIOS=degraded,degraded_x150,degraded_x200" "sarimax"; done
    for h in $PERH; do
        P="ONLY_HORIZONS=$h STAT_PER_HORIZON=1"
        run statistical 0 "$P ONLY_SCENARIOS=clean_only" "arima prophet"
        run statistical 0 "$P ONLY_SCENARIOS=$WEATHER_SC" "sarimax"
        for r in 1 2; do run statistical "$r" "$P ONLY_SCENARIOS=degraded,degraded_x150,degraded_x200" "sarimax"; done
    done
    # covariate sets (no covariates, weather only, all covariates for Prophet): tuned at every horizon
    for h in 6 24 48 168; do
        P="ONLY_HORIZONS=$h STAT_PER_HORIZON=1"
        run statistical 0 "$P ONLY_SCENARIOS=clean_only" "sarimax_noweather sarimax_weatheronly prophet_weatheronly"
        run statistical 0 "$P ONLY_SCENARIOS=$WEATHER_SC" "prophet_covariates"
        for r in 1 2; do run statistical "$r" "$P ONLY_SCENARIOS=degraded,degraded_x150,degraded_x200" "prophet_covariates"; done
    done
fi

if [ "$GROUP" = all ] || [ "$GROUP" = neural ]; then
    for r in 0 1 2; do
        run neural "$r" "ONLY_HORIZONS=24 ONLY_SCENARIOS=$WEATHER_SC" "neuralprophet"
        run neural "$r" "ONLY_HORIZONS=24 ONLY_SCENARIOS=clean_only" "neuralprophet_noweather"
        for h in $PERH; do
            P="ONLY_HORIZONS=$h STAT_PER_HORIZON=1"
            run neural "$r" "$P ONLY_SCENARIOS=$WEATHER_SC" "neuralprophet"
            run neural "$r" "$P ONLY_SCENARIOS=clean_only" "neuralprophet_noweather"
        done
        for h in 6 24 48 168; do
            run neural "$r" "ONLY_HORIZONS=$h STAT_PER_HORIZON=1 ONLY_SCENARIOS=clean_only" "neuralprophet_weatheronly"
        done
    done
fi

# TabPFN-2.5 (first environment, tabpfn 6.4.1; Table E.10): all covariates and weather only with observed
# weather and errors x1, x1.5, x2; no covariates; also with the calendar encoding as released (TABPFN_TS=2.5
# analysis). TabPFN-3.5 with the calendar encoding as released (second environment; Table E.9): repetition 0,
# observed weather and errors x1.
if [ "$GROUP" = all ] || [ "$GROUP" = appendix ]; then
    for r in 0 1 2; do
        run appendix "$r" "ONLY_SCENARIOS=$WEATHER_SC" "tabpfn_calfix tabpfn_calfix_weatheronly"
        run appendix "$r" "ONLY_SCENARIOS=clean_only,degraded" "tabpfn_calfix_noweather tabpfn tabpfn_noweather"
    done
    run appendix 0 "ONLY_SCENARIOS=clean_only,degraded" "tabpfn35t tabpfn35t_noweather"
fi
echo "Done $(date '+%F %T'). Analysis: bash analysis/run_all.sh results paper_check"
