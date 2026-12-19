#!/bin/bash
# SLURM submission of the experiment runs (our cluster: 32 CPUs and one GPU per user; partition and GPU
# names are those of that cluster). Submit from the repository root on the login node; nothing computes here.
# On one machine without SLURM, use run_paper_experiments.sh instead (same settings).
#
# Modes of the paper (data 2024-2025, evaluation year 2025, 2,184-h history; results version in brackets):
#   Y25_PHASE=core|abl|x2 bash slurm/run_experiments.sh y25 <tuning job>   XGBoost and XGBoost-TS, all covariate sets
#                                          and scenarios, repetitions 0-2 (r1y25mae)
#   bash slurm/run_experiments.sh y25_stat <job>    NeuralProphet and SARIMAX (r1y25mae; ARIMA, Prophet, SARIMAX rep. 0 and the
#                                          seasonal naive forecasts ran on a second machine: r1y25base)
#   bash slurm/run_experiments.sh y25_stat_perh     ARIMA, SARIMAX, Prophet, NeuralProphet tuned at 6/48/168 h (r1y25perh)
#   bash slurm/cov_submit.sh               SARIMAX_NC/_WO, NeuralProphet_WO, Prophet with all covariates and _WO (r1y25cov)
#   bash slurm/run_experiments.sh y25_t35_pilot     short GPU check of TabPFN-TS before y25_t35
#   bash slurm/run_experiments.sh y25_t35           TabPFN-TS (TabPFN-3.5), all covariate sets and scenarios (r1y25t35)
#   bash slurm/run_experiments.sh y25_timing <job>  runtime benchmark, after <job>
# slurm/run_all_experiments.sh submits y25 (core) and the phases after it; y25_t35, y25_stat_perh and cov_submit.sh were
# submitted separately. The other modes (main, expanding, h120, pilot, timing,
# stat_reps) belong to an earlier design with other data and are not part of the paper.
#
# TUNE_JOB: the array job of slurm/tune.sh; the XGBoost jobs start after it.
# Each job is a chain of PARTS (default 3) parts of 48 h; a part that runs out of time is resumed by the
# next from the checkpoints. Status of every job: logs/r1/<run>/<job>/line*.log; stop: scancel -n r1
set -eo pipefail
cd "$(dirname "$0")/.."
MODE="${1:?Usage: bash slurm/run_experiments.sh main|y25|y25_t35|y25_t35_pilot|y25_stat|y25_stat_perh|y25_timing|stat_reps|h120|expanding|timing|pilot [TUNE_JOB]}"
TUNE_JOB="${2:-}"
# The task list of the tuning job (written by slurm/tune.sh): each XGBoost job then waits only for the
# tuning of ITS variant and city, not for the whole tuning job.
TUNE_TASKS=""
[ -n "$TUNE_JOB" ] && [ -f "logs/r1/tune_job_${TUNE_JOB}.tasks" ] && TUNE_TASKS="$(cat "logs/r1/tune_job_${TUNE_JOB}.tasks")"
tune_dep_of() {   # $1 tuning job, $2 family, $3 city -> its array tasks that tune them (whole job if no task list)
    local job="$1" list=""
    [ -n "$job" ] || { echo ""; return; }
    [ -f "logs/r1/tune_job_${job}.tasks" ] && list="$(cat "logs/r1/tune_job_${job}.tasks")"
    if [ -z "$list" ] || [ ! -f "$list" ]; then echo "$job"; return; fi
    awk -v f="$2" -v c="$3" -v j="$job" '$1 == f && $4 == c {printf "%s%s_%d", (n++ ? ":" : ""), j, NR - 1}' "$list"
}
tune_dep() { tune_dep_of "$TUNE_JOB" "$1" "$2"; }   # $1 family, $2 city
CITY_LIST="${CITIES:-$(grep -oP '^    "\K[a-z_]+(?=": dict\()' forecasting/cities.py | paste -sd' ' -)}"
PARTS="${PARTS:-3}"

if [ -n "$(git status --porcelain --untracked-files=no -- forecasting slurm 2>/dev/null)" ] && [ "${FORCE:-0}" != 1 ]; then
    git status --short --untracked-files=no -- forecasting slurm
    echo "Uncommitted CODE changes (forecasting/, slurm/): commit first (or FORCE=1)."; exit 1
fi
RUN="$(date +%Y%m%d_%H%M%S)_$$"
ROOT="logs/r1/$RUN"
mkdir -p "$ROOT" results

XGB_FAMS="xgboost xgboost_direct xgboost_perlead xgboost_ts_calfix"
# SKIP_FAMILIES="xgboost_perlead" bash slurm/run_experiments.sh ...: leave these variants out (e.g. XGBoost_PerLead dropped)
for f in ${SKIP_FAMILIES:-}; do XGB_FAMS="$(tr ' ' '\n' <<< "$XGB_FAMS" | grep -vx "$f" | paste -sd' ' -)"; done
EXP_FAMS="$XGB_FAMS"
variants() {   # $1 family -> the family with its four covariate variants (or two with $2=two)
    if [ "${2:-}" = two ]; then echo "$1 ${1}_noweather"
    else echo "$1 ${1}_noweather ${1}_holseason ${1}_weatheronly"; fi
}

# submit <name> <cpus> <gpu 0|1> <mem> <dependency or ""> <lines file>: a chain of PARTS parts
# Seeds of repetition r in this study (results/seeds.json, drawn once by forecasting/draw_seeds.py):
# "MODEL_SEED=<m> WEATHER_SEED=<w>"
y25_seeds() {
    local py=.venv/bin/python; [ -x "$py" ] || py=python3
    "$py" -c "import json,sys; s=json.load(open('results/seeds.json'))['repetitions'][sys.argv[1]]; print(f\"MODEL_SEED={s['model_seed']} WEATHER_SEED={s['weather_seed']}\")" "$1"
}

submit() {
    local name="$1" cpus="$2" gpu="$3" mem="$4" dep="$5" lines="$6" prev="$5" part out gres=()
    if [ "$gpu" = 1 ]; then
        gres=(--partition=gpu --gres=gpu:h100:1)
        # DAH2 policy: one GPU per user at a time. A GPU chain starts only after ALL of this user's GPU jobs
        # that are queued or running now (as slurm/submit_extra.sh does).
        local gpu_jobs
        gpu_jobs="$(squeue -u "$USER" -h -p gpu -o %i 2>/dev/null | paste -sd: - || true)"
        if [ -n "$gpu_jobs" ]; then
            prev="${prev:+$prev:}$gpu_jobs"
            echo "  $name waits for your GPU jobs $gpu_jobs (one GPU per user)"
        fi
    fi
    for part in $(seq 1 "$PARTS"); do
        out="$(sbatch --parsable ${prev:+--dependency="afterany:$prev"} "${gres[@]}" --job-name=r1 \
               --cpus-per-task="$cpus" --mem="$mem" --time=48:00:00 --output="$ROOT/${name}_%j.log" \
               --export="ALL,R1_LINES=$lines,R1_STATE=$ROOT/$name,R1_PART=$part,R1_THREADS=${JOB_THREADS:-}" slurm/job.sh)"
        prev="${out%%;*}"
    done
    echo "  $name: $PARTS parts, last job $prev$([ -n "$dep" ] && echo " (after $dep)")"
    LAST_JOB="$prev"
}

# SARIMAX (weather, deterministic) and NeuralProphet (weather, random training) in repetition $1:
# SARIMAX from repetition 1 on only with forecast weather (observed weather gives the same result as repetition 0)
weather_stat_reps() {
    local r="$1" c="$2" envs="$3" f
    f="$ROOT/sarimax_rep${r}_${c}.txt"
    if [ "$r" = 0 ]; then echo "$envs|$c|sarimax" > "$f"
    else echo "$envs ONLY_SCENARIOS=degraded,degraded_x150,degraded_x200|$c|sarimax" > "$f"; fi
    submit "sarimax_rep${r}_${c}" 8 0 32G "" "$f"
    f="$ROOT/neuralprophet_rep${r}_${c}.txt"; echo "$envs|$c|neuralprophet neuralprophet_noweather" > "$f"
    submit "neuralprophet_rep${r}_${c}" 4 0 16G "" "$f"
}

case "$MODE" in
y25)
    # Revision design: 2024-2025 data, evaluation year 2025 (52 weeks), 91-day rolling history, 91-day tuning
    # period; simulated errors (only forecasts known at the issue time); repetitions 0, 1, 2.
    #   Y25_PHASE=core bash slurm/run_experiments.sh y25 <core tuning job>   the core comparison: TabPFN-TS, direct XGBoost
    #       and XGBoost-TS, all covariates and none, observed weather and errors x1
    #   Y25_PHASE=abl bash slurm/run_experiments.sh y25 <abl tuning job>     weather-only and holiday-season sets, and errors
    #       x1.5 and x2, of TabPFN-TS, direct XGBoost and XGBoost-TS
    #   Y25_PHASE=rec bash slurm/run_experiments.sh y25 <rec tuning job>     recursive XGBoost (all sets, all error sizes)
    # (slurm/run_all_experiments.sh submits everything in the right order.)
    # Results: RESULTS_VERSION=r1y25mae_2184h_rep<r> (XGBoost and NeuralProphet trained with absolute error,
    # TRAIN_LOSS=mae). TabPFN-2.5 results are in r1y25_2184h_rep<r>; their XGBoost and
    # NeuralProphet rows (squared error / default loss) are not used. Y25_NO_GPU=1: CPU jobs only.
    # CPU cap (32 CPUs per user on DAH2): the XGBoost runs are ONE array job (4 CPUs per task, at most
    # Y25_PARALLEL = 6 at a time = 24 CPUs) that starts only when the WHOLE tuning job has ended, plus the
    # TabPFN GPU jobs (8 CPUs, 1 GPU, one after the other): never more than 32 CPUs. Repetition 0 first.
    PHASE="${Y25_PHASE:?set Y25_PHASE=core, direct, abl, rec, x2 or calenc}"
    # calenc: TabPFN-TS with the calendar encoding as released (tabpfn-time-series 1.0.9; models "tabpfn",
    # "tabpfn_noweather"), all covariates and none, observed weather and errors x1 (the robustness check of the
    # corrected encoding). GPU only, no tuning: Y25_PHASE=calenc bash slurm/run_experiments.sh y25
    [ -n "$TUNE_JOB" ] || [ "$PHASE" = calenc ] || { echo "Usage: Y25_PHASE=core|direct|abl|rec|x2 bash slurm/run_experiments.sh y25 <tuning job>"; exit 1; }
    Y25_CITIES="${CITIES:-seoul_2024_2025 london_2024_2025 washington_2024_2025}"
    LIST="$ROOT/xgb_tasks.txt"; : > "$LIST"
    for r in ${REPS:-0 1 2}; do
        ENVS="PROTOCOL=paper1r REPETITION=$r $(y25_seeds "$r") RESULTS_VERSION=r1y25mae_2184h_rep$r TRAIN_HOURS=2184 N_FOLDS=52 TUNE_FOLDS=91 SCALE_ON_HISTORY=1 DIRECT_ORIGIN_STRIDE=6 TRAIN_LOSS=mae"
        CORE_SC="ONLY_SCENARIOS=clean_only,degraded"; BIG_SC="ONLY_SCENARIOS=degraded_x150"
        NO_X2="ONLY_SCENARIOS=clean_only,degraded,degraded_x150"; X2="ONLY_SCENARIOS=degraded_x200"
        GL="$ROOT/gpu_lines_rep$r.txt"; : > "$GL"
        # Y25_GPU_REPS="1 2": TabPFN-TS only for these repetitions (the others are done)
        case " ${Y25_GPU_REPS:-${REPS:-0 1 2}} " in *" $r "*) ;; *) GL=/dev/null ;; esac
        for c in $Y25_CITIES; do
            if [ "$PHASE" = core ]; then
                for fam in xgboost_direct xgboost_ts_calfix; do
                    f="$ROOT/y25_${fam}_core_rep${r}_${c}.txt"; echo "$ENVS $CORE_SC|$c|$fam ${fam}_noweather" > "$f"
                    echo "$f $ROOT/y25_${fam}_core_rep${r}_${c}" >> "$LIST"
                done
                echo "$ENVS $CORE_SC|$c|tabpfn_calfix tabpfn_calfix_noweather" >> "$GL"
            elif [ "$PHASE" = direct ]; then   # direct XGBoost, core comparison (after its own tuning)
                f="$ROOT/y25_xgboost_direct_core_rep${r}_${c}.txt"; echo "$ENVS $CORE_SC|$c|xgboost_direct xgboost_direct_noweather" > "$f"
                echo "$f $ROOT/y25_xgboost_direct_core_rep${r}_${c}" >> "$LIST"
            elif [ "$PHASE" = abl ]; then
                for fam in xgboost_direct xgboost_ts_calfix; do
                    f="$ROOT/y25_${fam}_abl_rep${r}_${c}.txt"
                    { echo "$ENVS ONLY_SCENARIOS=clean_only|$c|${fam}_weatheronly"; echo "$ENVS $BIG_SC|$c|$fam"; } > "$f"
                    echo "$f $ROOT/y25_${fam}_abl_rep${r}_${c}" >> "$LIST"
                done
                { echo "$ENVS $NO_X2|$c|tabpfn_calfix_weatheronly"; echo "$ENVS $BIG_SC|$c|tabpfn_calfix"; } >> "$GL"
            elif [ "$PHASE" = rec ]; then
                f="$ROOT/y25_xgboost_rep${r}_${c}.txt"; { echo "$ENVS $CORE_SC|$c|xgboost xgboost_noweather"; echo "$ENVS ONLY_SCENARIOS=clean_only|$c|xgboost_weatheronly"; } > "$f"
                echo "$f $ROOT/y25_xgboost_rep${r}_${c}" >> "$LIST"
            elif [ "$PHASE" = x2 ]; then
                # errors x2 (last): every model with weather inputs
                f="$ROOT/y25_x2_rep${r}_${c}.txt"
                echo "$ENVS $X2|$c|xgboost_direct xgboost_ts_calfix" > "$f"
                echo "$f $ROOT/y25_x2_rep${r}_${c}" >> "$LIST"
                echo "$ENVS $X2|$c|tabpfn_calfix tabpfn_calfix_weatheronly" >> "$GL"
            elif [ "$PHASE" = calenc ]; then
                echo "$ENVS $CORE_SC|$c|tabpfn tabpfn_noweather" >> "$GL"
            else
                echo "Y25_PHASE must be core, direct, abl, rec, x2 or calenc"; exit 1
            fi
        done
    done
    N="$(wc -l < "$LIST")"
    prev="$TUNE_JOB"
    for part in $(seq 1 "$PARTS"); do
        [ "$N" -gt 0 ] || break                  # calenc: no CPU runs
        out="$(sbatch --parsable --dependency="afterany:$prev" --job-name=r1 --array="0-$((N - 1))%${Y25_PARALLEL:-6}" \
               --cpus-per-task=4 --mem="$([ "$PHASE" = x2 ] && echo 32G || echo 24G)" --time=48:00:00 --output="$ROOT/xgb_%A_%a.log" \
               --export="ALL,R1_LIST=$LIST,R1_PART=$part,R1_THREADS=" slurm/job.sh)"
        prev="${out%%;*}"
        echo "  XGBoost runs ($PHASE) part $part: array job $prev, $N tasks, 4 CPUs each, ${Y25_PARALLEL:-6} at a time (after $([ "$part" = 1 ] && echo "the whole tuning job $TUNE_JOB" || echo "part $((part - 1))"))"
    done
    echo "R1_XGB_LAST_JOB=$prev"
    # TabPFN: repetition 0, then repetitions 1 and 2 (one GPU job at a time; also after all earlier GPU jobs)
    cat "$ROOT/gpu_lines_rep1.txt" "$ROOT/gpu_lines_rep2.txt" > "$ROOT/gpu_lines_rep12.txt" 2>/dev/null || true
    AFTER0=""
    if [ "${Y25_NO_GPU:-0}" = 1 ]; then   # TabPFN jobs of this phase already queued or done: CPU work only
        echo "  TabPFN (GPU): not submitted (Y25_NO_GPU=1)"
    elif [ -s "$ROOT/gpu_lines_rep0.txt" ]; then
        JOB_THREADS=1 submit "y25_tabpfn_${PHASE}_rep0" "${GPU_CPUS:-8}" 1 128G "${GPU_AFTER:-}" "$ROOT/gpu_lines_rep0.txt"; AFTER0="$LAST_JOB"
    fi
    if [ "${Y25_NO_GPU:-0}" != 1 ] && [ -s "$ROOT/gpu_lines_rep12.txt" ]; then
        JOB_THREADS=1 submit "y25_tabpfn_${PHASE}_rep12" "${GPU_CPUS:-8}" 1 128G "$AFTER0" "$ROOT/gpu_lines_rep12.txt"
    fi
    ;;
y25_t35_pilot)
    # TabPFN-3.5 check before y25_t35 (about 15-30 min on the GPU): Seoul, 168 h only (52 windows), the three
    # TabPFN-3.5 variants, observed weather and errors x1; own results files r1y25t35pilot_2184h_rep0.
    # Look at: $ROOT/y25_t35_pilot/line*_seoul_2024_2025.log (no errors; runtime_s in the results file
    # results/.../results_master_r1y25t35pilot_2184h_rep0.csv gives the time per window)
    PARTS=1
    ENVS="PROTOCOL=paper1r REPETITION=0 $(y25_seeds 0) RESULTS_VERSION=r1y25t35pilot_2184h_rep0 TRAIN_HOURS=2184 N_FOLDS=52 TUNE_FOLDS=91 SCALE_ON_HISTORY=1 ONLY_HORIZONS=168"
    f="$ROOT/y25_t35_pilot_lines.txt"
    { echo "$ENVS ONLY_SCENARIOS=clean_only,degraded|seoul_2024_2025|tabpfn35t_calfix tabpfn35t_calfix_noweather"
      echo "$ENVS ONLY_SCENARIOS=clean_only|seoul_2024_2025|tabpfn35t_calfix_weatheronly"; } > "$f"
    JOB_THREADS=1 submit y25_t35_pilot 4 1 64G "${GPU_AFTER:-}" "$f"
    echo "R1_T35_PILOT_JOB=$LAST_JOB"
    ;;
y25_t35)
    # with TabPFN-3.5, the TabPFN-TS of the revision ("TabPFN35T_CalFix*": TabPFN-3.5, the
    # checkpoint that tabpfn-time-series 1.4.0 pins, on the tabpfn-time-series 1.0.9 feature table with the
    # corrected calendar encoding; .tabpfn35_venv). GPU only, no tuning. Same seeds, lookback and simulated
    # weather errors as the TabPFN-2.5 runs (r1y25_2184h_rep<r>), which stay as the model-version check.
    # About 1 min per window per process with 9 processes (the GPU is the limit), so the runs are ordered by
    # priority, one GPU job after the other, each 9 processes (3 settings x 3 cities):
    #   core = S1 (_noweather), S3 (clean_only), S4 (degraded)    rest = S2 (_weatheronly), S5 (x1.5), S6 (x2)
    #   T35_ORDER (default): "0:core 0:rest 1:core 2:core 1:rest 2:rest"   (repetition:part)
    # Results: RESULTS_VERSION=r1y25t35_2184h_rep<r>.
    #   bash slurm/run_experiments.sh y25_t35                 (GPU_AFTER=<job>: start after that job)
    #   T35_ORDER="0:calenc" bash slurm/run_experiments.sh y25_t35   (released calendar encoding, repetition 0)
    Y25_CITIES="${CITIES:-seoul_2024_2025 london_2024_2025 washington_2024_2025}"
    prev="${GPU_AFTER:-}"
    for item in ${T35_ORDER:-0:core 0:rest 1:core 2:core 1:rest 2:rest}; do
        r="${item%%:*}"; part_="${item##*:}"
        ENVS="PROTOCOL=paper1r REPETITION=$r $(y25_seeds "$r") RESULTS_VERSION=r1y25t35_2184h_rep$r TRAIN_HOURS=2184 N_FOLDS=52 TUNE_FOLDS=91 SCALE_ON_HISTORY=1"
        GL="$ROOT/y25_t35_${part_}_rep$r.txt"; : > "$GL"
        for c in $Y25_CITIES; do
            case "$part_" in
            core) { echo "$ENVS ONLY_SCENARIOS=clean_only|$c|tabpfn35t_calfix"
                    echo "$ENVS ONLY_SCENARIOS=degraded|$c|tabpfn35t_calfix"
                    echo "$ENVS ONLY_SCENARIOS=clean_only|$c|tabpfn35t_calfix_noweather"; } >> "$GL" ;;
            rest) { echo "$ENVS ONLY_SCENARIOS=degraded_x150|$c|tabpfn35t_calfix"
                    echo "$ENVS ONLY_SCENARIOS=degraded_x200|$c|tabpfn35t_calfix"
                    echo "$ENVS ONLY_SCENARIOS=clean_only|$c|tabpfn35t_calfix_weatheronly"; } >> "$GL" ;;
            # calenc: the calendar encoding as released (tabpfn-time-series 1.0.9; TabPFN35T, TabPFN35T_NoWeather),
            # S1, S3, S4: the check of the corrected encoding with TabPFN-3.5 (T35_ORDER="0:calenc")
            calenc) { echo "$ENVS ONLY_SCENARIOS=clean_only|$c|tabpfn35t"
                    echo "$ENVS ONLY_SCENARIOS=degraded|$c|tabpfn35t"
                    echo "$ENVS ONLY_SCENARIOS=clean_only|$c|tabpfn35t_noweather"; } >> "$GL" ;;
            *) echo "T35_ORDER: part must be core, rest or calenc, not '$part_'"; exit 1 ;;
            esac
        done
        JOB_THREADS=1 submit "y25_t35_${part_}_rep$r" "${GPU_CPUS:-8}" 1 128G "$prev" "$GL"; prev="$LAST_JOB"
    done
    echo "R1_T35_LAST_JOB=$prev"
    ;;
y25_stat)
    # the other models (after XGBoost and TabPFN): tuning of ARIMA, SARIMAX, Prophet and
    # NeuralProphet (with and without covariates), then all their runs (Seasonal Naive daily and weekly,
    # ARIMA, Prophet: repetition 0; SARIMAX and NeuralProphet: repetitions 0, 1, 2).
    #   bash slurm/run_experiments.sh y25_stat <job to wait for: the last XGBoost run array of y25 (part 3)>
    # CPU cap: the tuning starts after that job has ended (no overlap with the XGBoost runs); tuning and runs
    # are array jobs with 4 CPUs per task, at most 6 at a time (24 CPUs; + 8 of the TabPFN GPU job = 32).
    AFTER="${2:?usage: bash slurm/run_experiments.sh y25_stat <job to wait for>}"
    Y25_CITIES="${CITIES:-seoul_2024_2025 london_2024_2025 washington_2024_2025}"
    export TRAIN_HOURS=2184 N_FOLDS=52 TUNE_FOLDS=91 SCALE_ON_HISTORY=1 DIRECT_ORIGIN_STRIDE=6 TRAIN_LOSS=mae
    TT="$ROOT/stat_tune_tasks.txt"; : > "$TT"
    # Y25_STAT_ONLY_NP=1: NeuralProphet only (the other baselines run on a second machine)
    STAT_KEYS="arima sarimax prophet neuralprophet neuralprophet_noweather"
    [ "${Y25_STAT_ONLY_NP:-0}" = 1 ] && STAT_KEYS="neuralprophet neuralprophet_noweather"
    for k in $STAT_KEYS; do
        for c in $Y25_CITIES; do echo "$k $c" >> "$TT"; done
    done
    STATUS="$ROOT/stat_tune_STATUS.txt"; : > "$STATUS"
    NT="$(wc -l < "$TT")"
    if [ "${Y25_STAT_NO_TUNE:-0}" = 1 ]; then   # repetitions after the first: the tuning files exist already
        TJ="$AFTER"; echo "  tuning: not submitted (Y25_STAT_NO_TUNE=1); runs after job $AFTER"
    else
    TJ="$(sbatch --parsable --dependency="afterany:$AFTER" --job-name=r1_stat_tune --array="0-$((NT - 1))%${Y25_PARALLEL:-6}" \
          --cpus-per-task=4 --mem=32G --time=48:00:00 --output="$ROOT/stat_tune_tasks_%a.log" \
          --export="ALL,R1_TASKS=$TT,R1_STATUS=$STATUS" slurm/stat_tune_task.sh)"
    TJ="${TJ%%;*}"
    echo "  tuning: array job $TJ, $NT tasks, 4 CPUs each, ${Y25_PARALLEL:-6} at a time (after job $AFTER). Status: cat $STATUS"
    fi
    LIST="$ROOT/stat_tasks.txt"; : > "$LIST"
    for r in ${REPS:-0 1 2}; do
        ENVS="PROTOCOL=paper1r REPETITION=$r $(y25_seeds "$r") RESULTS_VERSION=r1y25mae_2184h_rep$r TRAIN_HOURS=2184 N_FOLDS=52 TUNE_FOLDS=91 SCALE_ON_HISTORY=1 DIRECT_ORIGIN_STRIDE=6 TRAIN_LOSS=mae"
        for c in $Y25_CITIES; do
            if [ "${Y25_STAT_ONLY_NP:-0}" != 1 ]; then
            if [ "$r" = 0 ]; then
                f="$ROOT/y25_stat_${c}.txt"; echo "$ENVS|$c|seasonal_naive seasonal_naive_weekly arima prophet" > "$f"
                echo "$f $ROOT/y25_stat_${c}" >> "$LIST"
                f="$ROOT/y25_sarimax_rep${r}_${c}.txt"; echo "$ENVS ONLY_SCENARIOS=clean_only,degraded,degraded_x150|$c|sarimax" > "$f"
            else
                f="$ROOT/y25_sarimax_rep${r}_${c}.txt"; echo "$ENVS ONLY_SCENARIOS=degraded,degraded_x150|$c|sarimax" > "$f"
            fi
            echo "$f $ROOT/y25_sarimax_rep${r}_${c}" >> "$LIST"
            fi
            f="$ROOT/y25_neuralprophet_rep${r}_${c}.txt"; { echo "$ENVS ONLY_SCENARIOS=clean_only,degraded,degraded_x150|$c|neuralprophet"; echo "$ENVS|$c|neuralprophet_noweather"; } > "$f"
            echo "$f $ROOT/y25_neuralprophet_rep${r}_${c}" >> "$LIST"
        done
    done
    N="$(wc -l < "$LIST")"
    prev="$TJ"
    for part in $(seq 1 "$PARTS"); do
        out="$(sbatch --parsable --dependency="afterany:$prev" --job-name=r1 --array="0-$((N - 1))%${Y25_PARALLEL:-6}" \
               --cpus-per-task=4 --mem=32G --time=48:00:00 --output="$ROOT/stat_%A_%a.log" \
               --export="ALL,R1_LIST=$LIST,R1_PART=$part,R1_THREADS=" slurm/job.sh)"
        prev="${out%%;*}"
        echo "  runs part $part: array job $prev, $N tasks, 4 CPUs each, ${Y25_PARALLEL:-6} at a time (after $([ "$part" = 1 ] && echo "the tuning $TJ" || echo "part $((part - 1))"))"
    done
    echo "R1_STAT_LAST_JOB=$prev"
    ;;
y25_stat_x2)
    # forecast weather with errors x2 (S6) for SARIMAX and NeuralProphet, repetitions 0, 1, 2
    # (missing in y25_stat, which runs errors x1 and x1.5 only). Uses the tuning files of y25_stat.
    #   bash slurm/run_experiments.sh y25_stat_x2 <job to wait for: R1_STAT_LAST_JOB of y25_stat>
    # Array tasks with 4 CPUs, at most 6 at a time (24 CPUs).
    AFTER="${2:?usage: bash slurm/run_experiments.sh y25_stat_x2 <job to wait for>}"
    Y25_CITIES="${CITIES:-seoul_2024_2025 london_2024_2025 washington_2024_2025}"
    LIST="$ROOT/stat_x2_tasks.txt"; : > "$LIST"
    for r in ${REPS:-0 1 2}; do
        ENVS="PROTOCOL=paper1r REPETITION=$r $(y25_seeds "$r") RESULTS_VERSION=r1y25mae_2184h_rep$r TRAIN_HOURS=2184 N_FOLDS=52 TUNE_FOLDS=91 SCALE_ON_HISTORY=1 DIRECT_ORIGIN_STRIDE=6 TRAIN_LOSS=mae ONLY_SCENARIOS=degraded_x200"
        for c in $Y25_CITIES; do
            for k in sarimax neuralprophet; do
                f="$ROOT/y25_${k}_x2_rep${r}_${c}.txt"; echo "$ENVS|$c|$k" > "$f"
                echo "$f $ROOT/y25_${k}_x2_rep${r}_${c}" >> "$LIST"
            done
        done
    done
    N="$(wc -l < "$LIST")"
    prev="$AFTER"
    for part in $(seq 1 "$PARTS"); do
        out="$(sbatch --parsable --dependency="afterany:$prev" --job-name=r1 --array="0-$((N - 1))%${Y25_PARALLEL:-6}" \
               --cpus-per-task=4 --mem=32G --time=48:00:00 --output="$ROOT/stat_x2_%A_%a.log" \
               --export="ALL,R1_LIST=$LIST,R1_PART=$part,R1_THREADS=" slurm/job.sh)"
        prev="${out%%;*}"
        echo "  x2 runs part $part: array job $prev, $N tasks, 4 CPUs each, ${Y25_PARALLEL:-6} at a time (after $([ "$part" = 1 ] && echo "job $AFTER" || echo "part $((part - 1))"))"
    done
    echo "R1_STAT_X2_LAST_JOB=$prev"
    ;;
y25_stat_perh)
    # ARIMA, SARIMAX, Prophet and NeuralProphet tuned at 6, 48 and 168 h too (as XGBoost), all
    # repetitions and scenarios. Replaces the jobs of y25_stat (seeds 1-2) and y25_stat_x2 (cancel them first).
    #   bash slurm/run_experiments.sh y25_stat_perh
    # A tuning: 45 tasks (SARIMAX first), 4 CPUs, 6 at a time (24 CPUs).
    # B 24-h runs still missing (24-h tuning, ONLY_HORIZONS=24, version r1y25mae; finished parts are skipped),
    #   alongside A: 4 CPUs, 2 at a time (8 CPUs).
    # C after A: runs at 6, 48, 168 h with the tuning of that horizon (STAT_PER_HORIZON=1), version
    #   r1y25perh_2184h_rep<r>; one task per model, repetition, city and horizon, SARIMAX first; 6 at a time.
    # D after B and C: runtime measurement on the CPU (y25_timing, per-horizon tuning).
    Y25_CITIES="${CITIES:-seoul_2024_2025 london_2024_2025 washington_2024_2025}"
    export TRAIN_HOURS=2184 N_FOLDS=52 TUNE_FOLDS=91 SCALE_ON_HISTORY=1 DIRECT_ORIGIN_STRIDE=6 TRAIN_LOSS=mae
    TT="$ROOT/stat_tune_tasks.txt"; : > "$TT"
    for k in sarimax neuralprophet neuralprophet_noweather prophet arima; do
        for h in 6 48 168; do for c in $Y25_CITIES; do echo "$k $c $h" >> "$TT"; done; done
    done
    STATUS="$ROOT/stat_tune_STATUS.txt"; : > "$STATUS"
    NT="$(wc -l < "$TT")"
    TJ="$(sbatch --parsable --job-name=r1_tune_h --array="0-$((NT - 1))%6" --cpus-per-task=4 --mem=32G --time=48:00:00 \
          --output="$ROOT/stat_tune_tasks_%a.log" --export="ALL,R1_TASKS=$TT,R1_STATUS=$STATUS" slurm/stat_tune_task.sh)"
    TJ="${TJ%%;*}"
    echo "  A tuning: array job $TJ, $NT tasks, 6 at a time. Status: cat $STATUS"
    base() { echo "PROTOCOL=paper1r REPETITION=$1 $(y25_seeds "$1") TRAIN_HOURS=2184 N_FOLDS=52 TUNE_FOLDS=91 SCALE_ON_HISTORY=1 DIRECT_ORIGIN_STRIDE=6 TRAIN_LOSS=mae"; }
    # B: 24-h runs still missing
    LB="$ROOT/fill24_tasks.txt"; : > "$LB"
    for r in 0 1 2; do
        E="$(base "$r") RESULTS_VERSION=r1y25mae_2184h_rep$r ONLY_HORIZONS=24"
        for c in $Y25_CITIES; do
            f="$ROOT/fill24_rep${r}_${c}.txt"
            if [ "$r" = 0 ]; then
                { echo "$E ONLY_SCENARIOS=degraded_x200|$c|sarimax"; echo "$E ONLY_SCENARIOS=degraded_x200|$c|neuralprophet"; } > "$f"
            else
                { echo "$E ONLY_SCENARIOS=degraded,degraded_x150,degraded_x200|$c|sarimax"
                  echo "$E ONLY_SCENARIOS=clean_only,degraded,degraded_x150,degraded_x200|$c|neuralprophet"
                  echo "$E|$c|neuralprophet_noweather"; } > "$f"
            fi
            echo "$f $ROOT/fill24_rep${r}_${c}" >> "$LB"
        done
    done
    NB="$(wc -l < "$LB")"; prev=""
    for part in $(seq 1 "$PARTS"); do
        out="$(sbatch --parsable ${prev:+--dependency="afterany:$prev"} --job-name=r1_24 --array="0-$((NB - 1))%2" \
               --cpus-per-task=4 --mem=32G --time=48:00:00 --output="$ROOT/fill24_%A_%a.log" \
               --export="ALL,R1_LIST=$LB,R1_PART=$part,R1_THREADS=" slurm/job.sh)"
        prev="${out%%;*}"
    done
    BJ="$prev"; echo "  B 24-h runs: $NB tasks, 2 at a time, $PARTS parts, last job $BJ"
    # C: per-horizon runs (SARIMAX first: the longest)
    LC="$ROOT/perh_tasks.txt"; : > "$LC"
    for k in sarimax neuralprophet arima_prophet; do
      for r in 0 1 2; do
        [ "$k" = arima_prophet ] && [ "$r" != 0 ] && continue
        for h in 6 48 168; do for c in $Y25_CITIES; do
            E="$(base "$r") RESULTS_VERSION=r1y25perh_2184h_rep$r ONLY_HORIZONS=$h STAT_PER_HORIZON=1"
            f="$ROOT/perh_${k}_rep${r}_h${h}_${c}.txt"
            case "$k" in
                sarimax) if [ "$r" = 0 ]; then SC="clean_only degraded degraded_x150 degraded_x200"; else SC="degraded degraded_x150 degraded_x200"; fi
                         : > "$f"; for sc in $SC; do echo "$E ONLY_SCENARIOS=$sc|$c|sarimax" >> "$f"; done ;;
                neuralprophet) { echo "$E ONLY_SCENARIOS=clean_only,degraded,degraded_x150,degraded_x200|$c|neuralprophet"
                                 echo "$E|$c|neuralprophet_noweather"; } > "$f" ;;
                arima_prophet) { echo "$E|$c|arima"; echo "$E|$c|prophet"; } > "$f" ;;
            esac
            echo "$f $ROOT/perh_${k}_rep${r}_h${h}_${c}" >> "$LC"
        done; done
      done
    done
    NC="$(wc -l < "$LC")"; prev="$TJ"
    for part in $(seq 1 "$PARTS"); do
        out="$(sbatch --parsable --dependency="afterany:$prev" --job-name=r1_perh --array="0-$((NC - 1))%6" \
               --cpus-per-task=4 --mem=32G --time=48:00:00 --output="$ROOT/perh_%A_%a.log" \
               --export="ALL,R1_LIST=$LC,R1_PART=$part,R1_THREADS=" slurm/job.sh)"
        prev="${out%%;*}"
    done
    echo "  C per-horizon runs: $NC tasks, 6 at a time, after the tuning $TJ, $PARTS parts, last job $prev"
    STAT_PER_HORIZON=1 TIMING_DEVICES=cpu bash slurm/run_experiments.sh y25_timing "$prev:$BJ"
    ;;
y25_timing)
    # runtime of every model on the same windows (forecasting/timing_benchmark.py), after the
    # TabPFN-3.5 runs (appendix only). TabPFN-TS = TabPFN-3.5 (TabPFN35T_CalFix*). Both jobs start after
    # <job>; the GPU job also after all of this user's GPU jobs (one GPU per user):
    #   CPU job (16 CPUs): every model on the CPU;  GPU job (16 CPUs, 1 GPU): TabPFN-3.5 on the GPU.
    #   bash slurm/run_experiments.sh y25_timing <job to wait for: R1_T35_LAST_JOB of y25_t35>
    # TIMING_DEVICES=cpu: the CPU job only (the GPU job is already queued).
    # The CPU job times all models, also those whose results were run on a second machine (ARIMA, SARIMAX, Prophet)
    # and NeuralProphet: their tuning files must be in results/tuning on the cluster.
    AFTER="${2:?usage: bash slurm/run_experiments.sh y25_timing <job to wait for>}"
    Y25_CITIES="${CITIES:-seoul_2024_2025 london_2024_2025 washington_2024_2025}"
    TENV="ALL,PROTOCOL=paper1r,REPETITION=0,MODEL_SEED=42,RESULTS_VERSION=r1y25mae_2184h_timing_rep0,TRAIN_HOURS=2184,N_FOLDS=52,TUNE_FOLDS=91,SCALE_ON_HISTORY=1,DIRECT_ORIGIN_STRIDE=6,TRAIN_LOSS=mae,PYTHONUNBUFFERED=1,WANDB_MODE=offline,OMP_NUM_THREADS=16,STAT_PER_HORIZON=${STAT_PER_HORIZON:-0}"
    T35_KEYS="tabpfn35t_calfix tabpfn35t_calfix_noweather"
    CPU_KEYS="seasonal_naive seasonal_naive_weekly arima sarimax prophet neuralprophet neuralprophet_noweather xgboost_direct xgboost_direct_noweather xgboost_ts_calfix xgboost_ts_calfix_noweather $T35_KEYS"
    for k in arima sarimax prophet; do   # tuning files of the laptop baselines (2,184-h history)
        for c in $Y25_CITIES; do
            ls results/tuning/${k}_best_params_${c}_*2184_2*.json >/dev/null 2>&1 \
                || { echo "missing tuning file of $k for $c in results/tuning (copy it from the laptop)"; exit 1; }
        done
    done
    C="$(sbatch --parsable --dependency="afterany:$AFTER" --job-name=r1_timing --cpus-per-task=16 --mem=32G --time=48:00:00 \
         --output="$ROOT/timing_cpu_%j.log" --export="$TENV" \
         --wrap=".venv/bin/python forecasting/timing_benchmark.py --device cpu --cities $Y25_CITIES --models $CPU_KEYS --out results/timing_cpu.csv")"
    C="${C%%;*}"
    if [ "${TIMING_DEVICES:-cpu gpu}" = cpu ]; then echo "  timing: CPU job $C after $AFTER (no GPU job)"; exit 0; fi
    GJ="$(squeue -u "$USER" -h -p gpu -o %i 2>/dev/null | paste -sd: - || true)"   # one GPU per user
    G="$(sbatch --parsable --dependency="afterany:$AFTER${GJ:+:$GJ}" --job-name=r1_timing --cpus-per-task=16 --mem=32G --time=24:00:00 \
         --partition=gpu --gres=gpu:h100:1 --output="$ROOT/timing_gpu_%j.log" --export="$TENV" \
         --wrap=".venv/bin/python forecasting/timing_benchmark.py --device gpu --cities $Y25_CITIES --models $T35_KEYS --out results/timing_gpu.csv")"
    echo "  timing: CPU job $C and GPU job ${G%%;*}, both after $AFTER"
    ;;
stat_reps)
    # Repetitions 1 and 2 of SARIMAX and NeuralProphet for runs that were submitted when "main" ran them in
    # repetition 0 only (the original data, submitted 26 Nov)
    for r in ${REPS:-1 2}; do
        for c in $CITY_LIST; do
            weather_stat_reps "$r" "$c" "PROTOCOL=paper1r REPETITION=$r MODEL_SEED=$((42 + r)) RESULTS_VERSION=r1_rep$r"
        done
    done
    ;;
main)
    # R1_GROUPS: which model groups to submit (default all): xgb (XGBoost versions), tabpfn, stat
    # (Seasonal Naive, ARIMA, Prophet, SARIMAX, NeuralProphet; they need their tuning files first), e.g.
    #   R1_GROUPS="xgb tabpfn" bash slurm/run_experiments.sh main <tuning job>    and later    R1_GROUPS=stat bash slurm/run_experiments.sh main
    GROUPS_="${R1_GROUPS:-xgb tabpfn stat}"
    has() { [[ " $GROUPS_ " == *" $1 "* ]]; }
    REPS="${REPS:-0 1 2}"
    GPU_LINES="$ROOT/gpu_lines.txt"; : > "$GPU_LINES"
    for r in $REPS; do
        ENVS="PROTOCOL=paper1r REPETITION=$r MODEL_SEED=$((42 + r)) RESULTS_VERSION=r1_rep$r"
        for c in $CITY_LIST; do
            if has xgb; then
                for fam in $XGB_FAMS; do
                    f="$ROOT/${fam}_rep${r}_${c}.txt"; echo "$ENVS|$c|$(variants "$fam")" > "$f"
                    submit "${fam}_rep${r}_${c}" 4 0 16G "$(tune_dep "$fam" "$c")" "$f"
                done
            fi
            if has stat; then
                if [ "$r" = 0 ]; then   # no weather, deterministic: identical in every repetition
                    f="$ROOT/stat_${c}.txt"; echo "$ENVS|$c|seasonal_naive seasonal_naive_weekly arima prophet" > "$f"
                    submit "stat_${c}" 4 0 16G "" "$f"
                fi
                weather_stat_reps "$r" "$c" "$ENVS"
            fi
            has tabpfn && echo "$ENVS|$c|$(variants tabpfn_calfix)" >> "$GPU_LINES"
        done
    done
    # all TabPFN processes in one GPU job (one GPU per user), 1 CPU thread each, 8 CPUs: the tuning
    # (24 CPUs) and this job fit together into the 32-CPU limit per user on DAH2
    if has tabpfn; then JOB_THREADS=1 submit tabpfn_gpu "${GPU_CPUS:-8}" 1 96G "${GPU_AFTER:-}" "$GPU_LINES"; fi
    ;;
expanding)
    ENVS="PROTOCOL=paper1r REPETITION=0 MODEL_SEED=42 RESULTS_VERSION=r1exp_rep0 TRAIN_WINDOW=expanding EXPANDING_START=period FM_CONTEXT_H=0 PARAMS_HORIZON=24 ONLY_SCENARIOS=clean_only,degraded"
    GPU_LINES="$ROOT/gpu_lines.txt"; : > "$GPU_LINES"
    for c in $CITY_LIST; do
        for fam in $EXP_FAMS; do
            f="$ROOT/exp_${fam}_${c}.txt"; echo "$ENVS|$c|$(variants "$fam" two)" > "$f"
            submit "exp_${fam}_${c}" 8 0 64G "$(tune_dep "$fam" "$c")" "$f"
        done
        echo "$ENVS|$c|$(variants tabpfn_calfix two)" >> "$GPU_LINES"
    done
    JOB_THREADS=4 submit exp_tabpfn_gpu 12 1 128G "${GPU_AFTER:-}" "$GPU_LINES"
    ;;
h120)
    # Longer history (option 1 of the plan): fixed 120-day window (2,880 h), London and Washington; TabPFN and the
    # XGBoost variants with all covariates and with none; observed weather and forecast weather x1; repetitions 0, 1, 2;
    # XGBoost with the parameters tuned at 24 h for every horizon (slurm/tune.sh h120).
    # Its 30-day counterpart for XGBoost (the same 24-h parameter rule, so only the history differs): the 30-day
    # runs with PARAMS_HORIZON=24, results r1_p24_rep0.
    # TabPFN at 30 days: the main runs (r1_rep0).
    H120_CITIES="${CITIES:-london washington}"
    GPU_LINES="$ROOT/gpu_lines.txt"; : > "$GPU_LINES"
    for r in ${REPS:-0 1 2}; do
    ENVS="PROTOCOL=paper1r REPETITION=$r MODEL_SEED=$((42 + r)) RESULTS_VERSION=r1_2880h_rep$r TRAIN_HOURS=2880 PARAMS_HORIZON=24 ONLY_SCENARIOS=clean_only,degraded"
    ENVS30="PROTOCOL=paper1r REPETITION=$r MODEL_SEED=$((42 + r)) RESULTS_VERSION=r1_p24_rep$r PARAMS_HORIZON=24 ONLY_SCENARIOS=clean_only,degraded"
    for c in $H120_CITIES; do
        for fam in $XGB_FAMS; do
            f="$ROOT/h120_${fam}_rep${r}_${c}.txt"; echo "$ENVS|$c|$(variants "$fam" two)" > "$f"
            submit "h120_${fam}_rep${r}_${c}" 4 0 32G "$(tune_dep "$fam" "$c")" "$f"
            f="$ROOT/p24_${fam}_rep${r}_${c}.txt"; echo "$ENVS30|$c|$(variants "$fam" two)" > "$f"
            submit "p24_${fam}_rep${r}_${c}" 4 0 16G "$(tune_dep_of "${3:-}" "$fam" "$c")" "$f"
        done
        echo "$ENVS|$c|$(variants tabpfn_calfix two)" >> "$GPU_LINES"
    done
    done
    JOB_THREADS=2 submit h120_tabpfn_gpu 4 1 64G "${GPU_AFTER:-}" "$GPU_LINES"
    ;;
pilot)
    # Quick check on the GPU before the long runs (no tuning needed, about 15-30 min): TabPFN, all four
    # covariate variants, Seoul, 168 h only (35 windows), all error sizes; own results files r1pilot_rep0.
    # Look at: $ROOT/pilot/line1_seoul.log (no errors, "gpu" column filled in results_master_r1pilot_rep0.csv)
    PARTS=1
    f="$ROOT/pilot_lines.txt"
    echo "PROTOCOL=paper1r REPETITION=0 MODEL_SEED=42 RESULTS_VERSION=r1pilot_rep0 ONLY_HORIZONS=168|seoul|$(variants tabpfn_calfix)" > "$f"
    JOB_THREADS=2 submit pilot 4 1 32G "" "$f"
    ;;
timing)
    # Runtime benchmark (forecasting/timing_benchmark.py): the same sample of windows for every model, on
    # one node at a time, nothing else of this run on it. CPU job: all models on CPU (16 CPUs);
    # GPU job: TabPFN on the GPU.
    for dev in cpu gpu; do
        GPU_DEP=""
        if [ "$dev" = gpu ]; then   # one GPU per user: after all of this user's GPU jobs
            J="$(squeue -u "$USER" -h -p gpu -o %i 2>/dev/null | paste -sd: - || true)"
            [ -n "$J" ] && GPU_DEP="--dependency=afterany:$J"
        fi
        sbatch --job-name=r1_timing --cpus-per-task=16 --mem=32G --time=24:00:00 $GPU_DEP \
            $([ "$dev" = gpu ] && echo "--partition=gpu --gres=gpu:h100:1") \
            --output="$ROOT/timing_${dev}_%j.log" \
            --export="ALL,PROTOCOL=paper1r,REPETITION=0,MODEL_SEED=42,RESULTS_VERSION=r1_rep0,PYTHONUNBUFFERED=1,WANDB_MODE=offline,OMP_NUM_THREADS=16" \
            --wrap=".venv/bin/python forecasting/timing_benchmark.py --device $dev --out results/timing_r1_${dev}.csv"
    done
    ;;
*) echo "Usage: bash slurm/run_experiments.sh main|y25|y25_stat|y25_timing|stat_reps|h120|expanding|timing|pilot [TUNE_JOB]"; exit 1 ;;
esac
echo "Submitted run $RUN. Logs: $ROOT/      Stop: scancel -n r1"
