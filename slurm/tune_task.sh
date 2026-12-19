#!/bin/bash
# One Optuna study of the revision tuning (submitted by slurm/tune.sh as an array job):
# line SLURM_ARRAY_TASK_ID of R1_TASKS = "<family> <scenario> <horizon> <city>".
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -o pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
read -r FAM SC H CITY < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${R1_TASKS:?submit with slurm/tune.sh}")
[ -n "$CITY" ] || { echo "no task $SLURM_ARRAY_TASK_ID in $R1_TASKS"; exit 1; }
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" \
       MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}" PYTHONUNBUFFERED=1 WANDB_MODE="${WANDB_MODE:-offline}"
# no PROTOCOL / REPETITION / MODEL_SEED here: tuning always uses seed 42 (as in the paper)
unset PROTOCOL REPETITION MODEL_SEED RESULTS_VERSION
# config.py needs a results_version with "exp" for TRAIN_WINDOW=expanding (tuning writes no results files)
[ "${TRAIN_WINDOW:-rolling}" = expanding ] && export RESULTS_VERSION=r1exp_tune
# likewise a results_version with "<TRAIN_HOURS>h" for a longer rolling window (TRAIN_HOURS)
[ "${TRAIN_HOURS:-0}" != 0 ] && [ "${TRAIN_HOURS}" != 720 ] && export RESULTS_VERSION="r1_${TRAIN_HOURS}h_tune"
echo "$(hostname) | CPUs ${SLURM_CPUS_PER_TASK:-1} | $FAM $SC ${H} h $CITY | TRAIN_WINDOW=${TRAIN_WINDOW:-rolling} EXPANDING_START=${EXPANDING_START:-data} | $(date '+%F %T')"
case "$FAM" in
    xgboost)           CMD=(forecasting/models/tuning/tune_xgboost.py) ;;
    xgboost_direct)    CMD=(forecasting/models/tuning/tune_direct.py --library xgboost) ;;
    xgboost_perlead)   CMD=(forecasting/models/tuning/tune_direct.py --library xgboost --per-lead) ;;
    xgboost_ts_calfix) CMD=(forecasting/models/tuning/tune_xgboost_ts.py --calfix) ;;
    *) echo "unknown family $FAM"; exit 2 ;;
esac
if .venv/bin/python "${CMD[@]}" --city "$CITY" --scenario "$SC" --horizon "$H" --trials 100; then
    echo "$(date '+%F %T') | OK     $FAM $SC $H $CITY" >> "${R1_STATUS:-/dev/null}"
else
    echo "$(date '+%F %T') | FAILED $FAM $SC $H $CITY (log logs/r1/tune_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.log)" >> "${R1_STATUS:-/dev/null}"
    exit 1
fi
