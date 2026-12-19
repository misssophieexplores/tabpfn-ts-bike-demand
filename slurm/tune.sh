#!/bin/bash
# Revision: tuning of the three XGBoost variants at EACH horizon, as one SLURM
# array job. Submit from the repository root on the login node (nothing computes here):
#
#   bash slurm/tune.sh              # main design: 4 variants x 4 covariate sets x 4 horizons x cities
#                                      # = 192 Optuna studies (100 trials each), 2 CPUs each, 12 at a time
#   bash slurm/tune.sh h120         # longer history: fixed 120-day window, London and Washington, all covariates
#                                      # and none, 24 h (used for every horizon), 4 CPUs each, 6 at a time
#   bash slurm/tune.sh y25          # REVISION DESIGN: 2024-2025 data, evaluation 2025, 91-day history,
#                                      # 3 XGBoost versions x 4 covariate sets x 4 horizons x 3 cities = 144 studies
#   bash slurm/tune.sh expanding    # expanding-window sensitivity (replaced by h120): 3 variants x {all covariates, none}
#                                      # x 24 h x cities = 24 studies, 8 CPUs each, 4 at a time
#
# Variants: xgboost (lagged demand, recursive), xgboost_direct (lagged demand, one model for all lead
# times, lead time as a feature), xgboost_perlead (lagged demand, one model per lead time),
# xgboost_ts_calfix (the TabPFN-TS features, corrected calendar encoding).
# Covariate sets: clean_only (weather + holiday + season), no_weather, holiday_season, weather_only.
# Tuning period: the same 90 days before the evaluation period for every horizon
# (TimeSeriesCV.tune_fold_indices_for_horizon). Writes
#   results/tuning/<prefix>_best_params_<city>_<scenario>_<720|expanding>_h<H>_<timestamp>.json
# Finished studies are skipped: after a time-out or a failure, submit the same command again.
# Status:   cat logs/r1/tune_STATUS_<run>.txt          Stop: scancel -n r1_tune
set -eo pipefail
cd "$(dirname "$0")/.."
MODE="${1:-rolling}"
CITY_LIST="${CITIES:-$(grep -oP '^    "\K[a-z_]+(?=": dict\()' forecasting/cities.py | paste -sd' ' -)}"
case "$MODE" in
    rolling)   SCENS="clean_only no_weather holiday_season weather_only"; HORIZONS="6 24 48 168"
               CPUS="${TUNE_CPUS:-2}"; PARALLEL="${TUNE_PARALLEL:-12}"; TW=rolling ;;   # 24 CPUs: 8 left for the TabPFN GPU job
    expanding) SCENS="clean_only no_weather"; HORIZONS="24"; export EXPANDING_START=period   # 30 days before the period
               CPUS="${TUNE_CPUS:-8}"; PARALLEL="${TUNE_PARALLEL:-4}"; TW=expanding ;;
    h120)      # longer history: fixed 120-day window (2,880 h), London and Washington (option 1 of the plan)
               SCENS="clean_only no_weather"; HORIZONS="24"; export TRAIN_HOURS=2880
               CITY_LIST="${CITIES:-london washington}"
               CPUS="${TUNE_CPUS:-4}"; PARALLEL="${TUNE_PARALLEL:-6}"; TW=rolling ;;
    y25)       # revision design: 2024-2025 data, evaluation year 2025 (52 weeks), 91-day history, 91-day tuning
               # period; XGBoost recursive, direct (one model, lead time as input) and TS features
               SCENS="clean_only no_weather weather_only"; HORIZONS="6 24 48 168"
               export TRAIN_HOURS=2184 N_FOLDS=52 TUNE_FOLDS=91 SCALE_ON_HISTORY=1 DIRECT_ORIGIN_STRIDE=6 TUNE_TIMEOUT_H=42 TRAIN_LOSS=mae
               CITY_LIST="${CITIES:-seoul_2024_2025 london_2024_2025 washington_2024_2025}"
               SKIP_FAMILIES="xgboost_perlead ${SKIP_FAMILIES:-}"
               # Y25_PHASE=core: direct XGBoost and XGBoost-TS, all covariates and none (the core comparison)
                              # Y25_PHASE=abl:  their weather-only and holiday-season sets
               # Y25_PHASE=rec:  recursive XGBoost, all four sets (last)
               case "${Y25_PHASE:-}" in
                   core) SKIP_FAMILIES="xgboost $SKIP_FAMILIES"; SCENS="clean_only no_weather" ;;
                   direct) SKIP_FAMILIES="xgboost xgboost_ts_calfix $SKIP_FAMILIES"; SCENS="clean_only no_weather" ;;
                   abl)  SKIP_FAMILIES="xgboost $SKIP_FAMILIES"; SCENS="weather_only" ;;   # holiday-season only: dropped 1 Dec
                   rec)  SKIP_FAMILIES="xgboost_direct xgboost_ts_calfix $SKIP_FAMILIES"; SCENS="clean_only no_weather weather_only" ;;
                   "")   ;;
                   *) echo "Y25_PHASE must be core, direct, abl or rec"; exit 1 ;;
               esac
               CPUS="${TUNE_CPUS:-2}"; PARALLEL="${TUNE_PARALLEL:-12}"; TW=rolling ;;
    *) echo "Usage: bash slurm/tune.sh [expanding|h120|y25]"; exit 1 ;;
esac
FAMILIES="xgboost xgboost_direct xgboost_perlead xgboost_ts_calfix"
# SKIP_FAMILIES="xgboost_perlead" bash slurm/tune.sh ...: leave these variants out (e.g. XGBoost_PerLead dropped)
for f in ${SKIP_FAMILIES:-}; do FAMILIES="$(tr ' ' '\n' <<< "$FAMILIES" | grep -vx "$f" | paste -sd' ' -)"; done

if [ -n "$(git status --porcelain --untracked-files=no -- forecasting slurm 2>/dev/null)" ] && [ "${FORCE:-0}" != 1 ]; then
    git status --short --untracked-files=no -- forecasting slurm
    echo "Uncommitted CODE changes (forecasting/, slurm/): commit first (or FORCE=1)."; exit 1
fi

# The task list: one line per study that has no tuning file yet with this run's training loss (TRAIN_LOSS;
# a file without "train_loss" was tuned with the default loss)
tuned_with_loss() {
    local f got
    for f in "$@"; do
        [ -e "$f" ] || continue
        got="$(grep -oP '"train_loss":\s*"\K[a-z]+' "$f" | head -1)"
        [ "${got:-default}" = "${TRAIN_LOSS:-default}" ] && return 0
    done
    return 1
}
RUN="$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p logs/r1 results/tuning
TASKS="logs/r1/tune_tasks_${RUN}.txt"
: > "$TASKS"
TAG=$([ "$TW" = expanding ] && echo expperiod || echo "${TRAIN_HOURS:-720}")
for fam in $FAMILIES; do for sc in $SCENS; do for h in $HORIZONS; do for c in $CITY_LIST; do
    if tuned_with_loss results/tuning/${fam}_best_params_${c}_${sc}_${TAG}_h${h}_2*.json; then continue; fi
    echo "$fam $sc $h $c" >> "$TASKS"
done; done; done; done
N="$(wc -l < "$TASKS")"
[ "$N" -gt 0 ] || { echo "All studies are tuned already. Nothing submitted."; exit 0; }

STATUS="logs/r1/tune_STATUS_${RUN}.txt"
echo "$(date '+%F %T') | $N studies ($MODE) | tasks: $TASKS" > "$STATUS"
# TUNE_AFTER=<job>: start only after that job has ended (CPU cap: no overlap with other CPU work)
JOB="$(sbatch --parsable ${TUNE_AFTER:+--dependency=afterany:$TUNE_AFTER} --job-name=r1_tune --array="0-$((N - 1))%${PARALLEL}" --cpus-per-task="$CPUS" \
       --mem="$([ "$TW" = expanding ] && echo 48G || echo 8G)" --time=48:00:00 \
       --output="logs/r1/tune_%A_%a.log" \
       --export="ALL,R1_TASKS=$TASKS,R1_STATUS=$STATUS,TRAIN_WINDOW=$TW,EXPANDING_START=${EXPANDING_START:-data},TRAIN_HOURS=${TRAIN_HOURS:-0},N_FOLDS=${N_FOLDS:-35},TUNE_FOLDS=${TUNE_FOLDS:-90},SCALE_ON_HISTORY=${SCALE_ON_HISTORY:-0},DIRECT_ORIGIN_STRIDE=${DIRECT_ORIGIN_STRIDE:-1},TUNE_TIMEOUT_H=${TUNE_TIMEOUT_H:-0},TRAIN_LOSS=${TRAIN_LOSS:-default}" slurm/tune_task.sh)"
JOB="${JOB%%;*}"
echo "Tuning: array job $JOB, $N studies, $CPUS CPUs each, $PARALLEL at a time" | tee -a "$STATUS"
echo "$TASKS" > "logs/r1/tune_job_${JOB}.tasks"   # slurm/run_experiments.sh finds the task list of this job here
echo "R1_TUNE_JOB=$JOB"
echo "Status: cat $STATUS"
