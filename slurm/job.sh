#!/bin/bash
# One job of the revision runs (submitted by slurm/run_experiments.sh). Runs every line of R1_LINES
# as its own process, all at the same time, and waits for them:
#     <environment assignments>|<city>|<model keys>
# e.g. "PROTOCOL=paper1r REPETITION=0 MODEL_SEED=42 RESULTS_VERSION=r1_rep0|seoul|xgboost xgboost_noweather"
# A GPU job runs several processes on its one GPU (one GPU per user on DAH2; TabPFN with 720 rows uses a
# small part of an H100). Results, checkpoints and forecasts are locked while written
# (run_experiments.file_lock), so processes of the same results_version do not overwrite each other.
# 10 min before the time limit the processes are stopped; the next part of the chain resumes from the
# checkpoints. Once all lines have finished, later parts exit at once.
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --signal=B:USR1@600
set -o pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
# Array jobs (run_experiments.sh y25): R1_LIST has one line "<lines file> <state dir>" per array task
if [ -n "${R1_LIST:-}" ]; then
    read -r R1_LINES R1_STATE < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$R1_LIST")
fi
LINES="${R1_LINES:?submit with slurm/run_experiments.sh}"
STATE="${R1_STATE:?submit with slurm/run_experiments.sh}"
mkdir -p "$STATE"
echo "Job ${SLURM_JOB_ID:-local} | $(hostname) | CPUs ${SLURM_CPUS_PER_TASK:-1} | GPU ${CUDA_VISIBLE_DEVICES:-none} | part ${R1_PART:-1} | $(date '+%F %T')"
echo "Commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
[ -f "$STATE/DONE" ] && { echo "Finished in an earlier part. Nothing to do."; exit 0; }

N="$(grep -c . "$LINES")"
THREADS="${R1_THREADS:-$(( ${SLURM_CPUS_PER_TASK:-1} / N ))}"; [ "$THREADS" -ge 1 ] || THREADS=1
export OMP_NUM_THREADS="$THREADS" OPENBLAS_NUM_THREADS="$THREADS" MKL_NUM_THREADS="$THREADS"
export PYTHONUNBUFFERED=1 WANDB_MODE="${WANDB_MODE:-offline}"
command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

PIDS=()
on_time_limit() {
    echo "Time limit in 10 min ($(date '+%F %T')): stopping; the next part resumes from the checkpoints."
    for p in "${PIDS[@]}"; do pkill -KILL -P "$p" 2>/dev/null; kill -KILL "$p" 2>/dev/null; done
}
trap on_time_limit USR1

i=0
while IFS='|' read -r ENVS CITY MODELS; do
    [ -n "$CITY" ] || continue
    i=$((i + 1))
    LOG="$STATE/line${i}_${CITY}.log"
    echo "line $i: $ENVS | $CITY | $MODELS  (log $LOG)"
    # shellcheck disable=SC2086
    env $ENVS .venv/bin/python forecasting/main.py --cities "$CITY" --models $MODELS >> "$LOG" 2>&1 &
    PIDS+=($!)
done < "$LINES"

RC=0
for p in "${PIDS[@]}"; do wait "$p" || RC=1; done
if [ "$RC" = 0 ]; then
    touch "$STATE/DONE"
    echo "All $N processes finished $(date '+%F %T')."
else
    echo "At least one process failed or was stopped ($(date '+%F %T')); see $STATE/line*.log. The next part retries."
fi
exit "$RC"
