#!/bin/bash
# covariate variants (every model with every covariate set), cluster part:
#   SARIMAX_NC and SARIMAX_WO at 6 h and 24 h (London, Washington) and NeuralProphet_WO (3 seeds, all cities,
#   6/24/48/168 h): tuning at that horizon, then the runs (version r1y25cov). The rest runs on a second machine
#   (second machine, the same settings: version r1y25covL). Nothing running is stopped.
# CPUs (never more than 32 = 8 tasks of 4): the new job gets the slot of each SARIMAX task (job 10038) as it
# finishes; the NeuralProphet runs (9792 -> 9793 -> 9794) keep 2 slots; when one of the two is done the other
# gets its slots (helper jobs slurm/cov_bump.sh, started by these events). The runtime measurement waits
# for everything.
#   bash slurm/cov_submit.sh 9792 9793 9794 9795 10038
set -eo pipefail
cd "$(dirname "$0")/.."
X1="${1:?usage: bash slurm/cov_submit.sh <np part1> <part2> <part3> <timing> <sarimax job>}"; X2="${2:?}"; X3="${3:?}"
TIM="${4:?}"; SAR="${5:?}"
for j in "$X1" "$X2" "$X3" "$TIM" "$SAR"; do
    [ -n "$(squeue -h -j "$j" 2>/dev/null)" ] || { echo "Job $j not in the queue. Nothing changed."; exit 1; }
done
if squeue -h -u "$USER" -o %j | grep -qx "r1_cov"; then echo "Already submitted (r1_cov exists). Nothing changed."; exit 1; fi
y25_seeds() {
    local py=.venv/bin/python; [ -x "$py" ] || py=python3
    "$py" -c "import json,sys; s=json.load(open('results/seeds.json'))['repetitions'][sys.argv[1]]; print(f\"MODEL_SEED={s['model_seed']} WEATHER_SEED={s['weather_seed']}\")" "$1"
}
E() { echo "PROTOCOL=paper1r REPETITION=$1 $(y25_seeds "$1") TRAIN_HOURS=2184 N_FOLDS=52 TUNE_FOLDS=91 SCALE_ON_HISTORY=1 DIRECT_ORIGIN_STRIDE=6 TRAIN_LOSS=mae RESULTS_VERSION=r1y25cov_2184h_rep$1 ONLY_HORIZONS=$2 STAT_PER_HORIZON=1"; }
ROOT="logs/r1/cov_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$ROOT"
TF="$ROOT/cov_tasks.txt"; : > "$TF"
# one task per SARIMAX variant: tuning and run each use all 4 CPUs (parallel folds)
for h in 6 24; do for c in london_2024_2025 washington_2024_2025; do for k in sarimax_noweather sarimax_weatheronly; do
    f="$ROOT/${k}_h${h}_${c}.txt"
    if [ "$k" = sarimax_noweather ]; then echo "$(E 0 "$h")|$c|$k" > "$f"
    else echo "$(E 0 "$h") ONLY_SCENARIOS=clean_only|$c|$k" > "$f"; fi
    echo "$k $c $h $f ${f%.txt}" >> "$TF"
done; done; done
for h in 6 24 48 168; do for c in seoul_2024_2025 london_2024_2025 washington_2024_2025; do
    f="$ROOT/npwo_h${h}_${c}.txt"; : > "$f"
    for r in 0 1 2; do echo "$(E "$r" "$h") ONLY_SCENARIOS=clean_only|$c|neuralprophet_weatheronly" >> "$f"; done
    echo "neuralprophet_weatheronly $c $h $f ${f%.txt}" >> "$TF"
done; done
NT="$(wc -l < "$TF")"
sub() { local out; out="$(sbatch --parsable "$@")"; echo "${out%%;*}"; }
N="$(sub --hold --job-name=r1_cov --array="0-$((NT - 1))%1" --cpus-per-task=4 --mem=32G --time=6-00:00:00 \
        --output="$ROOT/cov_%A_%a.log" --export="ALL,R1_TASKS=$TF" slurm/cov_task.sh)"
for j in "$X2" "$X3"; do scontrol update JobId="$j" ArrayTaskThrottle=2; done
scontrol update JobId="$TIM" Dependency="afterany:$X3:$SAR:$N"
B=()
for dep in "${SAR}_1" "${SAR}_2" "${SAR}_10" "${SAR}_11" "${SAR}_19" "${SAR}_20" "$N" "$X3"; do
    B+=("$(sub --job-name=r1_bump --dependency="afterany:$dep" --cpus-per-task=1 --mem=200M --time=00:05:00 \
           --output="$ROOT/bump_%j.log" slurm/cov_bump.sh "$N" "$SAR" "$X1" "$X2" "$X3")")
done
echo "New job $N: $NT tasks (SARIMAX_NC/_WO 6 h and 24 h London/Washington first, then NeuralProphet_WO)."
echo "It starts in the slot of the first SARIMAX task that finishes. Logs: $ROOT/"
echo "Timing $TIM waits for $X3, $SAR and $N. Helper jobs: ${B[*]}"
