#!/bin/bash
# One tuning of ARIMA, SARIMAX, Prophet or NeuralProphet in the revision this study (submitted by
# slurm/run_experiments.sh y25_stat or y25_stat_perh as an array job): line SLURM_ARRAY_TASK_ID of R1_TASKS =
# "<model key> <city> [<horizon>]". The horizon (default 24) is the tuning horizon (TUNE_HORIZON).
# The design settings (TRAIN_HOURS, N_FOLDS, TUNE_FOLDS, SCALE_ON_HISTORY) come from the submitting script.
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -o pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
read -r KEY CITY H < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${R1_TASKS:?submit with slurm/run_experiments.sh y25_stat}")
[ -n "$CITY" ] || { echo "no task $SLURM_ARRAY_TASK_ID in $R1_TASKS"; exit 1; }
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" \
       MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" PYTHONUNBUFFERED=1 WANDB_MODE="${WANDB_MODE:-offline}"
unset PROTOCOL REPETITION MODEL_SEED
export TUNE_HORIZON="${H:-24}"
export RESULTS_VERSION="r1_${TRAIN_HOURS}h_tune"   # config.py: a results_version with "<TRAIN_HOURS>h"
T=forecasting/models/tuning
case "$KEY" in
    arima)                   ARGS=("$T/tune_arima.py") ;;
    sarimax)                 ARGS=("$T/tune_sarimax.py" --scenario clean_only) ;;
    prophet)                 ARGS=("$T/tune_prophet.py") ;;
    neuralprophet)           ARGS=("$T/tune_neuralprophet.py" --scenario clean_only) ;;
    neuralprophet_noweather) ARGS=("$T/tune_neuralprophet.py" --scenario no_weather) ;;
    *) echo "Unknown model key: $KEY"; exit 2 ;;
esac
echo "$(hostname) | CPUs ${SLURM_CPUS_PER_TASK:-1} | $KEY $CITY h=$TUNE_HORIZON | TRAIN_HOURS=$TRAIN_HOURS N_FOLDS=$N_FOLDS TUNE_FOLDS=$TUNE_FOLDS | commit $(git rev-parse --short HEAD) | $(date '+%F %T')"
if .venv/bin/python "${ARGS[@]}" --city "$CITY"; then
    echo "$(date '+%F %T') | OK     $KEY $CITY h=$TUNE_HORIZON" >> "${R1_STATUS:-/dev/null}"
else
    echo "$(date '+%F %T') | FAILED $KEY $CITY h=$TUNE_HORIZON (log $(basename "${R1_TASKS%.txt}")_${SLURM_ARRAY_TASK_ID}.log)" >> "${R1_STATUS:-/dev/null}"
    exit 1
fi
