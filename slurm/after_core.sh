#!/bin/bash
# everything after the core phase, in priority order (from the repository root):
#   bash slurm/after_core.sh <last job of the core XGBoost runs>
# 2 other models (x1, x1.5)   3 weather ablations and x1.5   4 recursive XGBoost (x1, x1.5)
# 5 errors x2 for every model with weather inputs   6 runtime measurement
# Each step waits for the CPU work of the step before: never more than 32 CPUs, one GPU at a time.
set -eo pipefail
cd "$(dirname "$0")/.."
C="${1:?usage: bash slurm/after_core.sh <last job of the core XGBoost runs>}"
num() { grep -oP "$1=\K[0-9]+" | tail -1; }
echo "== 2 other models (after $C)"
S="$(bash slurm/run_experiments.sh y25_stat "$C" | tee /dev/stderr | num R1_STAT_LAST_JOB)"
echo "== 3 weather ablations and errors x1.5: tuning (after $S)"
B="$(Y25_PHASE=abl TUNE_AFTER="$S" bash slurm/tune.sh y25 | tee /dev/stderr | num R1_TUNE_JOB)"
echo "== 3 weather ablations and errors x1.5: runs"
D="$(Y25_GPU_REPS="${Y25_GPU_REPS_ABL:-${Y25_GPU_REPS:-0 1 2}}" Y25_PHASE=abl bash slurm/run_experiments.sh y25 "$B" | tee /dev/stderr | num R1_XGB_LAST_JOB)"
echo "== 4 recursive XGBoost: tuning (after $D)"
E="$(Y25_PHASE=rec TUNE_AFTER="$D" bash slurm/tune.sh y25 | tee /dev/stderr | num R1_TUNE_JOB)"
echo "== 4 recursive XGBoost: runs"
F="$(Y25_PHASE=rec bash slurm/run_experiments.sh y25 "$E" | tee /dev/stderr | num R1_XGB_LAST_JOB)"
echo "== 5 errors x2 (after $F)"
G="$(Y25_GPU_REPS="${Y25_GPU_REPS_X2:-${Y25_GPU_REPS:-0 1 2}}" Y25_PHASE=x2 bash slurm/run_experiments.sh y25 "$F" | tee /dev/stderr | num R1_XGB_LAST_JOB)"
echo "R1_LAST_CPU_JOB=$G"
if [ "${SKIP_TIMING:-0}" = 1 ]; then echo "Done (runtime measurement not submitted: SKIP_TIMING=1)."; exit 0; fi
echo "== 6 runtime measurement (after $G)"
bash slurm/run_experiments.sh y25_timing "$G"
echo "Done."
