#!/bin/bash
# Revision this study, everything in priority order, with ONE command (from the repository root):
#   bash slurm/run_all_experiments.sh
# 1 core: tuning of direct XGBoost and XGBoost-TS (all covariates and none), then the runs of those and
#   TabPFN-TS (observed weather, errors x1; repetitions 0, 1, 2; TabPFN starts at once on the GPU)
# 2 other models: tuning and runs (Seasonal Naive daily and weekly, ARIMA, Prophet, SARIMAX, NeuralProphet)
# 3 weather ablations: weather-only and holiday-season sets, errors x1.5 and x2 (TabPFN-TS, direct XGBoost,
#   XGBoost-TS)
# 4 recursive XGBoost (all sets, all error sizes)
# 5 runtime measurement
# Each step waits for the CPU work of the step before: never more than 32 CPUs, one GPU at a time.
# Refuses to run if you have jobs in the queue (so it cannot be submitted twice by accident).
set -eo pipefail
cd "$(dirname "$0")/.."
if [ -n "$(squeue -u "$USER" -h 2>/dev/null)" ] && [ "${FORCE:-0}" != 1 ]; then
    echo "You still have jobs in the queue (squeue -u \$USER). Nothing submitted."
    echo "Cancel them first (scancel -u \$USER), then run this again."; exit 1
fi
num() { grep -oP "$1=\K[0-9]+" | tail -1; }
echo "== 1 core: tuning"
A="$(Y25_PHASE=core bash slurm/tune.sh y25 | tee /dev/stderr | num R1_TUNE_JOB)"
echo "== 1 core: runs"
C="$(Y25_PHASE=core bash slurm/run_experiments.sh y25 "$A" | tee /dev/stderr | num R1_XGB_LAST_JOB)"
bash slurm/after_core.sh "$C"
