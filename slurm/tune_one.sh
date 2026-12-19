#!/bin/bash
# One tuning of a covariate variant , skipped if its tuning file exists:
#   bash slurm/tune_one.sh <key> <city> <horizon>
# key: sarimax_noweather | sarimax_weatheronly | neuralprophet_weatheronly | prophet_covariates | prophet_weatheronly
# FOLD_WORKERS: parallel worker processes of the SARIMAX tuning (default: the job's CPUs).
set -o pipefail
cd "$(dirname "$0")/.."
KEY="${1:?key}"; CITY="${2:?city}"; H="${3:?horizon}"
case "$KEY" in
    sarimax_noweather)         P=sarimax;       SC=no_weather;   ARGS=(forecasting/models/tuning/tune_sarimax.py --scenario no_weather) ;;
    sarimax_weatheronly)       P=sarimax;       SC=weather_only; ARGS=(forecasting/models/tuning/tune_sarimax.py --scenario weather_only) ;;
    neuralprophet_weatheronly) P=neuralprophet; SC=weather_only; ARGS=(forecasting/models/tuning/tune_neuralprophet.py --scenario weather_only) ;;
    prophet_covariates)        P=prophet;       SC=clean_only;   ARGS=(forecasting/models/tuning/tune_prophet.py --scenario clean_only) ;;
    prophet_weatheronly)       P=prophet;       SC=weather_only; ARGS=(forecasting/models/tuning/tune_prophet.py --scenario weather_only) ;;
    *) echo "Unknown key $KEY"; exit 2 ;;
esac
HT=""; [ "$H" = 24 ] || HT="_h$H"
if ls results/tuning/${P}_best_params_${CITY}_${SC}_2184${HT}_2*.json >/dev/null 2>&1; then
    echo "$(date '+%F %T') tuning exists: $KEY $CITY h=$H"; exit 0
fi
unset PROTOCOL REPETITION MODEL_SEED WEATHER_SEED ONLY_HORIZONS ONLY_SCENARIOS STAT_PER_HORIZON R1_LIST
export TRAIN_HOURS=2184 N_FOLDS=52 TUNE_FOLDS=91 SCALE_ON_HISTORY=1 DIRECT_ORIGIN_STRIDE=6 TRAIN_LOSS=mae \
       TUNE_HORIZON="$H" RESULTS_VERSION=r1_2184h_tune PYTHONUNBUFFERED=1 WANDB_MODE="${WANDB_MODE:-offline}"
echo "$(date '+%F %T') tuning $KEY $CITY h=$H | commit $(git rev-parse --short HEAD)"
"${PY:-.venv/bin/python}" "${ARGS[@]}" --city "$CITY"
