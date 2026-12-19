#!/bin/bash
# One task of the covariate variants (slurm/cov_submit.sh): line SLURM_ARRAY_TASK_ID of
# R1_TASKS = "<keys to tune, comma-separated> <city> <horizon> <lines file> <state dir>". Tunes the keys side
# by side (skipped if tuned), then runs the lines like slurm/job.sh. No time-limit parts (6-day limit).
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -o pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
read -r KEYS CITY H LINES STATE < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${R1_TASKS:?submit with slurm/cov_submit.sh}")
mkdir -p "$STATE"
echo "Job ${SLURM_JOB_ID:-local} | $(hostname) | CPUs ${SLURM_CPUS_PER_TASK:-1} | $KEYS $CITY h=$H | $(date '+%F %T')"
echo "Commit: $(git rev-parse --short HEAD)"
[ -f "$STATE/DONE" ] && { echo "Finished earlier. Nothing to do."; exit 0; }
K=(${KEYS//,/ }); C="${SLURM_CPUS_PER_TASK:-4}"; W=$(( C / ${#K[@]} )); [ "$W" -ge 1 ] || W=1
PIDS=()
for k in "${K[@]}"; do
    FOLD_WORKERS="$W" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        bash slurm/tune_one.sh "$k" "$CITY" "$H" > "$STATE/tune_${k}.log" 2>&1 &
    PIDS+=($!)
done
RC=0; for p in "${PIDS[@]}"; do wait "$p" || RC=1; done
[ "$RC" = 0 ] || { echo "A tuning failed ($(date '+%F %T')): see $STATE/tune_*.log"; exit 1; }
echo "Tuning done $(date '+%F %T')"
unset R1_LIST
R1_LINES="$LINES" R1_STATE="$STATE" R1_THREADS= bash slurm/job.sh
