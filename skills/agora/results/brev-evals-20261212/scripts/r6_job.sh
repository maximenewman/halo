#!/bin/bash
# R6 option B on the Brev box, within Astra's $8: one reply from round 4 at each of the 73 exact prefixes in
# data/r6/branches.jsonl (r6_split.py's: the 66 histories to sample and the validation split's 7 ready-made ones),
# 8 samples each, at the frozen eval's settings with one turn and no auto-submit (graders on GPU 1 and beside vLLM on
# GPU 0); then each reply's own kernel, and each reply of the 13 training ready-made groups in
# data/r6/ready.jsonl, tested on the visible shapes where sampling did not already, and graded at the shared hidden
# seeds 101 to 103 once it passes (r6_requests.py: group by group, rank-varied and wrong-shape groups first), each
# candidate's requests dealt whole to one GPU in turn and graded by r6_grade.py, which stops a candidate at its first
# failed grade (Astra's rule); r6_groups.py then counts the mixed groups, also when a stop cuts it short,
# with the validation tasks of data/r6/validation.csv counted apart as round 4's validation baseline, and r6_samples.py
# writes the validation and tracked histories' replies as round ROUND (default 0, round 4) of researcher_max's readout.
# From round 1 on (ROUND >= 1) those readout replies are graded first, test then hidden, and the summary runs once
# they are done ("readout graded" in the log) before the rest are graded (Astra).
# Sampling saves nothing until it ends, so it gets its own cap, and counts each finished reply in progress.tsv
# (PROGRESS=1; r6_progress.py reads it): its code is 3e53c46e, whose only change from 3917ce68 to what sampling runs is
# that opt-in counter. Everything stops DEADLINE_MIN minutes after the start.
# Later rounds of the loop (r6_loop.sh) set RUN (the results' name, default r6), MODEL (default round 4), ROUND,
# BRANCHES (default data/r6/branches.jsonl; branches-all.jsonl samples every history), READY (default
# data/r6/ready.jsonl; empty for none), TASKS (default data/r6/tasks.jsonl) and COACH (the coach histories' own
# histories.csv, whose samples go to samples-round<n>-coach.csv; empty for none).
#   r6_job.sh [DEADLINE_MIN, default 158: Astra's $15 at $5.69 an hour] [SAMPLE_CAP_MIN, default 70]
set -uo pipefail
R=/data/halo-competition
D=$R/data/r6
RUN=${RUN:-r6}
MODEL=${MODEL:-$R/data/models/r4-sr-seed0}
BRANCHES=${BRANCHES:-$D/branches.jsonl}
TASKS=${TASKS:-$D/tasks.jsonl}
COACH=${COACH:-}
READY=${READY-$D/ready.jsonl}
ready=(); [ -n "$READY" ] && ready=(--ready "$READY")
G=$R/results/$RUN-grade
start=$(date +%s)
deadline=$(( start + ${1:-158} * 60 ))
cd "$R/src" || exit 1
mkdir -p "$G"

stop_containers() {  # stop_containers <pattern>: every container whose command or mounts match, which a killed client leaves up
    for c in $(docker ps -q); do
        docker inspect --format '{{.Config.Cmd}} {{range .Mounts}}{{.Source}} {{end}}' "$c" | grep -q -- "$1" \
            && docker kill "$c" > /dev/null && echo "stopped container $c"
    done
}

sed 's/--max_workers "\$WORKERS"/--max_workers "$WORKERS" --max_turns 1/' skills/agora/cluster/kernel_env_eval.sbatch \
    > "$D/r6_sample.sbatch"
[ "$(grep -c -- '--max_turns 1' "$D/r6_sample.sbatch")" = 1 ] || { echo "MAX_TURNS_NOT_SET"; exit 1; }
echo "$RUN sample start $(date -u +%T)"
timeout $(( ${2:-70} * 60 )) env SCRATCH=/data HALOC_EXEC=$R/src/skills/agora/cluster/halo_exec_docker.sh \
    VSIF=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 REF=3e53c46e PROGRESS=1 MODEL_DIR=$MODEL \
    TASKS=$TASKS BRANCHES=$BRANCHES ARM=timing TIMING=train EFFORT=medium SAMPLES=8 MAX_TOKENS=30000 \
    WORKERS=32 GRADER_GPUS="1 0" DROP_PREFIX= FALLBACK=0 KEEP_REASONING=1 SLURM_JOB_ID=$RUN-sample \
    SLURM_TMPDIR=$R/tmp/$RUN-sample bash "$D/r6_sample.sbatch" > "$R/logs/$RUN-sample.out" 2>&1
code=$?
stop_containers "$R/tmp/$RUN-sample/checkout"
echo "$RUN sample end $(date -u +%T) exit $code"
T=$R/results/$RUN-sample/trajectories.jsonl
[ -s "$T" ] || { echo "R6_SAMPLE_MISSING"; exit 1; }

grade() {  # grade <dir>: candidates dealt in turn to GPU 0 and 1, all of one's requests to one GPU, in order;
           # records-<g>.jsonl answers keys-<g>.txt line for line
    local dir=$1 left
    : > "$dir/keys-0.txt"; : > "$dir/keys-1.txt"; : > "$dir/requests-0.jsonl"; : > "$dir/requests-1.jsonl"
    paste -d '\t' "$dir/keys.txt" "$dir/requests.jsonl" | awk -F '\t' -v d="$dir" '
        !($1 in gpu) { gpu[$1] = n++ % 2 }
        { print $1 > (d "/keys-" gpu[$1] ".txt"); print substr($0, length($1) + 2) > (d "/requests-" gpu[$1] ".jsonl") }'
    left=$(( deadline - $(date +%s) ))
    [ "$left" -gt 0 ] || { echo "R6_BUDGET_STOP before $dir"; return 1; }
    for g in 0 1; do
        [ -s "$dir/requests-$g.jsonl" ] || { : > "$dir/records-$g.jsonl"; continue; }
        CUDA_VISIBLE_DEVICES=$g SCRATCH=/data timeout "$left" skills/agora/cluster/halo_exec_docker.sh bash -c \
            "cd skills/assay && PYTHONPATH=. python ../agora/results/r6-counts-20261212/r6_grade.py \
                $TASKS $dir/requests-$g.jsonl $dir/keys-$g.txt" \
            > "$dir/records-$g.jsonl" 2> "$dir/grader-$g.log" &
    done
    wait
    stop_containers "r6_grade.py"
    cat "$dir/records-0.jsonl" "$dir/records-1.jsonl" > "$dir/records.jsonl"
    cat "$dir/keys-0.txt" "$dir/keys-1.txt" > "$dir/keys-graded.txt"
    for g in 0 1; do
        [ "$(wc -l < "$dir/records-$g.jsonl")" = "$(wc -l < "$dir/keys-$g.txt")" ] \
            || { echo "R6_BUDGET_STOP in $dir: GPU $g graded $(wc -l < "$dir/records-$g.jsonl") of $(wc -l < "$dir/keys-$g.txt")"; return 1; }
    done
}

summary() {
    python3 skills/agora/results/r6-counts-20261212/r6_groups.py "$G" --groups "$G/groups.csv" --validation "$D/validation.csv"
    python3 skills/agora/results/r6-counts-20261212/r6_samples.py "$G" "$D/histories.csv" --round "${ROUND:-0}" \
        > "$G/samples-round${ROUND:-0}.csv"
    [ -z "$COACH" ] || python3 skills/agora/results/r6-counts-20261212/r6_samples.py "$G" "$COACH" \
        --round "${ROUND:-0}" > "$G/samples-round${ROUND:-0}-coach.csv"
}

part() {  # part <step dir> <out dir> <readout|rest>: the step's requests whose group is a readout history, or the rest
    mkdir -p "$2"
    paste -d '\t' "$1/keys.txt" "$1/requests.jsonl" | awk -F '\t' -v want="$3" -v k="$2/keys.txt" \
        -v q="$2/requests.jsonl" '
        NR == FNR { readout[$1] = 1; next }
        { split($1, key, "#") }
        (want == "readout") == (key[1] in readout) { print $1 > k; print substr($0, length($1) + 2) > q }' \
        "$G/readout.txt" -
    touch "$2/keys.txt" "$2/requests.jsonl"
}

assemble() {  # assemble <step dir> <part dir> ...: the parts' keys and records, GPU by GPU in part order, as the step's
    local step=$1 g p
    shift
    for g in 0 1; do
        : > "$step/keys-$g.txt"; : > "$step/records-$g.jsonl"
        for p in "$@"; do
            cat "$p/keys-$g.txt" >> "$step/keys-$g.txt"
            cat "$p/records-$g.jsonl" >> "$step/records-$g.jsonl"
        done
    done
    cat "$step/records-0.jsonl" "$step/records-1.jsonl" > "$step/records.jsonl"
    cat "$step/keys-0.txt" "$step/keys-1.txt" > "$step/keys-graded.txt"
}

hidden_requests() {  # hidden_requests: the hidden seeds' requests for every reply the test step has passed so far
    mkdir -p "$G/hidden-pending"
    python3 skills/agora/results/r6-counts-20261212/r6_requests.py hidden "$T" "${ready[@]}" \
        --visible "$G/test/visible.csv" --records "$G/test/records.jsonl" --keys "$G/test/keys-graded.txt" \
        --out "$G/hidden-pending"
}

python3 skills/agora/results/r6-counts-20261212/r6_requests.py test "$T" "${ready[@]}" --out "$G/test" || exit 1
if [ "${ROUND:-0}" -ge 1 ]; then
    # Astra: the validation and tracked histories' replies graded first, test then hidden, so their readout lands
    # while the rest grade.
    python3 -c 'import csv, sys; [print(r["branch"]) for r in csv.DictReader(open(sys.argv[1]))
        if r["split"] == "VAL" or r["tracked"] == "1"]' "$D/histories.csv" > "$G/readout.txt" || exit 1
    part "$G/test" "$G/test-readout" readout
    part "$G/test" "$G/test-rest" rest
    echo "$RUN test start $(date -u +%T), readout first: $(wc -l < "$G/test-readout/requests.jsonl") then" \
        "$(wc -l < "$G/test-rest/requests.jsonl") requests"
    grade "$G/test-readout" || { assemble "$G/test" "$G/test-readout"; summary; exit 1; }
    assemble "$G/test" "$G/test-readout"
    hidden_requests || exit 1
    part "$G/hidden-pending" "$G/hidden-readout" readout
    echo "$RUN readout hidden start $(date -u +%T), $(wc -l < "$G/hidden-readout/requests.jsonl") requests"
    grade "$G/hidden-readout" || { assemble "$G/hidden" "$G/hidden-readout"; summary; exit 1; }
    mkdir -p "$G/hidden" && assemble "$G/hidden" "$G/hidden-readout"
    summary
    echo "$RUN readout graded $(date -u +%T)"
    grade "$G/test-rest" || { assemble "$G/test" "$G/test-readout" "$G/test-rest"; summary; exit 1; }
    assemble "$G/test" "$G/test-readout" "$G/test-rest"
    hidden_requests || exit 1
    part "$G/hidden-pending" "$G/hidden-rest" rest
    echo "$RUN hidden start $(date -u +%T), $(wc -l < "$G/hidden-rest/requests.jsonl") requests"
    grade "$G/hidden-rest" || { assemble "$G/hidden" "$G/hidden-readout" "$G/hidden-rest"; summary; exit 1; }
    assemble "$G/hidden" "$G/hidden-readout" "$G/hidden-rest"
    cat "$G/hidden-readout/keys.txt" "$G/hidden-rest/keys.txt" > "$G/hidden/keys.txt"
    cat "$G/hidden-readout/requests.jsonl" "$G/hidden-rest/requests.jsonl" > "$G/hidden/requests.jsonl"
else
    echo "$RUN test start $(date -u +%T), $(wc -l < "$G/test/requests.jsonl") requests"
    grade "$G/test" || { summary; exit 1; }
    python3 skills/agora/results/r6-counts-20261212/r6_requests.py hidden "$T" "${ready[@]}" \
        --visible "$G/test/visible.csv" --records "$G/test/records.jsonl" --keys "$G/test/keys-graded.txt" \
        --out "$G/hidden" || exit 1
    echo "$RUN hidden start $(date -u +%T), $(wc -l < "$G/hidden/requests.jsonl") requests"
    grade "$G/hidden" || { summary; exit 1; }
fi
echo "$RUN grade end $(date -u +%T), $(( ($(date +%s) - start) / 60 )) min"
summary
echo R6_DONE
