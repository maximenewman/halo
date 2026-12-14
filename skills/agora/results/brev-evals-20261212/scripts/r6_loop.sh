#!/bin/bash
# The R6 loop on the Brev box (Astra's iterative plan), beside the queue before it (PID $1: R6.1's data). For each
# round k from FIRST to LAST:
#   1. round k's training rows from its graded data, built as soon as the data ends (round 1's while the repair
#      benchmark runs, so the audit costs no idle GPU): r6_rows.py, grpo_rows.py --branch (round 1's data is run r6,
#      with its ready-made groups, a later round's is run r6.<k>), a check that every group still holds both rewards
#      after the loader's exclusions, and the step size (step_plan.py: from 28 to 36, closest to 32 with the last step
#      at least 75% full), whose count of groups after the trainer's own drops must equal the rows'; from round 2 the
#      rows hold the hard stream's groups too (Astra: split/coach, r6_rows.py --hard-stream), a mixed one as it is and
#      an all-fail one with one coached correction verified by hard_grade.sh; and the round audit (r6_audit.py), whose
#      integrity failures stop the loop, whose task-count and concentration findings only warn (Astra), and which
#      counts the groups holding a coached correction;
#   2. a wait for the go-ahead, the file data/r6/round-<k>/TRAIN_APPROVED, which round 1 writes itself once every check
#      above passes, the rows are not empty, no prompt or completion is over its cap or empty, and the last optimizer
#      step is at least 75% full (Astra), and for the queue's end;
#   3. training from the round before (round 4 for k = 1) with round 4's recipe at its training commit, the drift
#      gate, and the stochastic-rounding merge into data/models/r6.<k>-sr-seed0; while round 1 trains on GPU 0,
#      hard_grade.sh grades the coached corrections in rounds on GPU 1, then grader_pilot.sh steps one grader to
#      two and four on the same requests there (Astra's pilot, at most 15 minutes);
#   4. round k+1's data: every history sampled from the new weights and graded under the one protocol (r6_job.sh
#      with RUN=r6.<k+1>, ROUND=k), which is also round k's validation readout (samples-round<k>.csv): R6's but the
#      validation twins', and the hard stream's 15, each exact history once; then round k's report (r6_round_report.py:
#      validation against the round before, optimizer steps and gradient norms, training-group coverage, spend).
# A round from 2 on does not train when the round before's time from training start to its data's end, added to
# now, would pass FREEZE, Astra's checkpoint freeze. Any failure stops the loop, and round 4 stays the fallback.
# VALIDATION_ONLY=1 (Astra, 23:08 UTC: R6.2 waits on
# the validation review) samples in step 4 only the validation and tracked training histories, round k's readout and
# nothing for round k+1's training. Step 3's correction grading and pilot never delay step 4: whatever of them still
# runs when the merge ends is stopped there.
#   [VALIDATION_ONLY=1] r6_loop.sh <PID to wait for> [FIRST, default 1] [LAST, default 3]
set -uo pipefail
R=/data/halo-competition
D=$R/data/r6
M=$R/data/models
C=$R/src/skills/agora/results/r6-counts-20261212
SINCE=2026-12-12T16:56:00+00:00  # the box's creation (09:56 PST), a dmz.h100x2.pcie at $5.69 an hour
RATE=5.69
VALIDATION_ONLY=${VALIDATION_ONLY:-0}
FREEZE=2026-12-13T18:00:00Z
cd "$R/src" || exit 1
stop_tree() {  # stop_tree <pid>: the process and everything under it
    local child
    for child in $(pgrep -P "$1"); do stop_tree "$child"; done
    kill "$1" 2> /dev/null
}
echo "loop start $(date -u +%T)"

for k in $(seq "${2:-1}" "${3:-3}"); do
    W=$D/round-$k
    run=$([ "$k" = 1 ] && echo r6 || echo "r6.$k")
    base=$([ "$k" = 1 ] && echo "$M/r4-sr-seed0" || echo "$M/r6.$((k - 1))-sr-seed0")
    ready=(); [ "$k" = 1 ] && ready=(--ready "$D/ready.jsonl")
    over=(); [ -s "$W/over-cap.txt" ] && over=(--over-cap "$W/over-cap.txt")  # groups step_plan.py found over the cap
    corrections=()
    if [ "$k" -ge 2 ]; then
        if [ -s "$R/results/hard-corrections-grade/round-1/test/visible.csv" ]; then
            corrections=(--hard-stream --corrections "$D/coached.jsonl" \
                --correction-grades "$R/results/hard-corrections-grade")
        else
            corrections=(--hard-stream)
            echo "HARD_CORRECTIONS_MISSING: hard_grade.sh left no grades, so no hard-stream group takes a correction"
        fi
    fi
    mkdir -p "$W"
    [ "$k" = 1 ] && until grep -q "r6 job end" "$R/logs/run-after-repair-r4.log"; do sleep 30; done
    [ -s "$R/results/$run-sample/trajectories.jsonl" ] || { echo "ROUND_${k}_DATA_MISSING"; exit 1; }

    python3 "$C/r6_rows.py" "$R/results/$run-sample/trajectories.jsonl" --grades "$R/results/$run-grade" \
        --histories "$D/histories.csv" "$C/split/coach/histories.csv" --tasks "$D/tasks.jsonl" \
        "$C/split/coach/tasks.jsonl" "${ready[@]}" --out "$W/episodes.jsonl" --manifest "$W/groups.csv" \
        --speeds "$W/speeds.csv" "${corrections[@]}" "${over[@]}" || { echo "ROUND_${k}_ROWS_FAILED"; exit 1; }
    python3 skills/agora/cluster/grpo_rows.py "$W/episodes.jsonl" --branch \
        --held-out skills/agora/results/hill-climb-28780657/tasks.jsonl --out "$W/rows.jsonl" 2> "$W/rows-stats.json" \
        || { echo "ROUND_${k}_ROWS_FAILED"; cat "$W/rows-stats.json"; exit 1; }
    cat "$W/rows-stats.json"
    python3 - "$W/rows.jsonl" "$W/groups.csv" <<'EOF' || { echo "ROUND_${k}_ROWS_CHECK_FAILED"; exit 1; }
import csv, json, sys
rows = [json.loads(line) for line in open(sys.argv[1])]
if not rows:
    sys.exit("no training row")
groups = sum(r["status"].startswith("train") for r in csv.DictReader(open(sys.argv[2])))
flat = [r["group"] for r in rows if set(r["rewards"]) != {0.0, 1.0}]
if flat or len(rows) != groups:
    sys.exit(f"groups without both rewards {flat}; {len(rows)} rows for {groups} manifest groups")
print(f"rows check: {len(rows)} groups, {sum(len(r['rewards']) for r in rows)} completions, each group both rewards")
EOF
    python3 "$C/r6_audit.py" "$W/groups.csv" --held-out skills/agora/results/hill-climb-28780657/tasks.jsonl \
        --histories "$D/histories.csv" --tasks "$D/tasks.jsonl" "$C/split/coach/tasks.jsonl" > "$W/audit.txt" 2>&1
    audit=$?
    cat "$W/audit.txt"
    [ "$audit" = 0 ] || { echo "ROUND_${k}_AUDIT_FAILED"; exit 1; }
    HALOC_CHECKOUT=$R/src-r4train CUDA_VISIBLE_DEVICES= SCRATCH=/data skills/agora/cluster/halo_exec_docker.sh \
        python "$C/step_plan.py" "$W/rows.jsonl" "$base" jinja-templates/gpt-oss/gpt-oss-harmony.jinja \
        > "$W/step-plan.txt" 2> "$W/step-plan.log"
    plan=$?
    cat "$W/step-plan.txt"
    [ "$plan" = 0 ] || { echo "ROUND_${k}_STEP_PLAN_FAILED"; tail -3 "$W/step-plan.log"; exit 1; }
    acc=$(sed -n 's/^pick \([0-9]*\):.*/\1/p' "$W/step-plan.txt")
    [ -n "$acc" ] || { echo "ROUND_${k}_NO_STEP_SIZE"; exit 1; }
    fill=$(sed -n 's/^pick [0-9]*: last step \([0-9]*\)% full.*/\1/p' "$W/step-plan.txt")
    [ -n "$fill" ] && [ "$fill" -ge 75 ] || { echo "ROUND_${k}_LAST_STEP_UNDER_75"; exit 1; }
    [ "$(sed -n '1s/.* in \([0-9]*\) groups.*/\1/p' "$W/step-plan.txt")" = "$(wc -l < "$W/rows.jsonl")" ] \
        || { echo "ROUND_${k}_TRAINER_DROPS_GROUPS"; exit 1; }

    echo "round $k rows ready $(date -u +%T): $(wc -l < "$W/rows.jsonl") groups, accumulate $acc"
    [ "$k" = 1 ] && echo "Astra 2026-12-12 21:20 UTC: R6.1's training follows its validation directly;" \
        "every check passed $(date -u +%T)" > "$W/TRAIN_APPROVED"
    echo "waiting for $W/TRAIN_APPROVED"
    until [ -e "$W/TRAIN_APPROVED" ]; do sleep 30; done
    while kill -0 "$1" 2>/dev/null; do sleep 30; done
    if [ "$k" -ge 2 ]; then
        took=$(cat "$D/round-$((k - 1))/round-seconds.txt" 2>/dev/null) || { echo "ROUND_${k}_NO_ROUND_TIME"; exit 1; }
        end=$(( $(date +%s) + took ))
        [ "$end" -le "$(date -u -d "$FREEZE" +%s)" ] \
            || { echo "ROUND_${k}_PAST_FREEZE: projected end $(date -u -d "@$end" +%FT%T) after $FREEZE"; exit 1; }
    fi
    started=$(date +%s)

    mkdir -p "$W/train" && ln -sfn "$base" "$W/train/base" && cp "$W/rows.jsonl" "$W/train/rows.jsonl"
    echo "train r6.$k start $(date -u +%T), rows $(sha256sum < "$W/train/rows.jsonl" | cut -c1-16)"
    hard_grade=
    if [ "$k" = 1 ]; then
        (
            bash skills/agora/results/brev-evals-20261212/scripts/hard_grade.sh 1 60 > "$R/logs/hard-grade.log" 2>&1
            code=$?
            timeout 900 bash skills/agora/results/brev-evals-20261212/scripts/grader_pilot.sh 1 48 \
                > "$R/logs/grader-pilot.log" 2>&1
            for c in $(docker ps -q); do  # a pilot cut by the timeout leaves its graders' containers up
                docker inspect --format '{{.Config.Cmd}}' "$c" | grep -q grader-pilot && docker kill "$c" > /dev/null
            done
            exit "$code"
        ) &
        hard_grade=$!
    fi
    HALOC_CHECKOUT=$R/src-r4train WORK=$W/train METHOD=grpo ADVANTAGE=mean_center EPOCHS=1 LR=1e-5 LORA_R=32 \
        ACCUMULATE=$acc MAX_LENGTH=30000 KL_BETA=0.0 MIN_LOG_PROB=null PG_FORMULATION=reinforce GPU=0 SCRATCH=/data \
        bash skills/agora/cluster/kernel_train_docker.sh > "$R/logs/train-r6.$k.out" 2>&1 \
        || { echo "ROUND_${k}_TRAIN_FAILED $(date -u +%T)"; exit 1; }
    echo "train r6.$k end $(date -u +%T)"
    python3 skills/agora/results/kernel-rl-r2-retrain-20261209/gate.py "$W/train/train.log" > "$W/gate.txt" 2>&1
    gate=$?
    cat "$W/gate.txt"
    [ "$gate" = 0 ] || { echo "ROUND_${k}_GATE_FAILED"; exit 1; }

    last=$(ls -d "$W/train/run"/checkpoint-* | sort -V | tail -1)
    echo "merge r6.$k start $(date -u +%T), adapter $(sha256sum < "$last/resume_adapter/adapter_model.safetensors" | cut -c1-16)"
    SCRATCH=/data CUDA_VISIBLE_DEVICES=0 skills/agora/cluster/halo_exec_docker.sh \
        python skills/agora/cluster/merge_adapter_sr.py "$base" "$last/resume_adapter" --out "$M/r6.$k-sr-seed0" \
        --seed 0 > "$R/logs/merge-r6.$k.log" 2>&1 \
        || { echo "ROUND_${k}_MERGE_FAILED $(date -u +%T)"; exit 1; }
    (cd "$M/r6.$k-sr-seed0" && sha256sum model-0000*-of-00009.safetensors) > "$W/merge-sha.txt"
    echo "merge r6.$k end $(date -u +%T)"

    # A copy, so a pull of the checkout cannot change the job under the running shell. From round 2 on every
    # history is sampled but a validation twin's (Astra: no future training samples of an excluded task), Astra's
    # hard-stream histories with them (split/coach, tracked apart).
    [ -z "$hard_grade" ] || {
        if kill -0 "$hard_grade" 2>/dev/null; then
            echo "hard grade or pilot still running at merge end $(date -u +%T): stopped, so they add no delay"
            stop_tree "$hard_grade"
            for c in $(docker ps -q); do
                docker inspect --format '{{.Config.Cmd}}' "$c" | grep -q -e grader-pilot -e hard-corrections-grade \
                    && docker kill "$c" > /dev/null
            done
        fi
        wait "$hard_grade"
        echo "hard grade exit $?"
        tail -2 "$R/logs/hard-grade.log"
        tail -4 "$R/logs/grader-pilot.log"
    }
    cp skills/agora/results/brev-evals-20261212/scripts/r6_job.sh "$W/r6_job.sh"
    python3 - "$C" "$D" "$VALIDATION_ONLY" <<'EOF' || { echo "ROUND_$((k + 1))_BRANCHES_FAILED"; exit 1; }
import csv, gzip, json, sys
sys.path.insert(0, sys.argv[1])
from r6_rows import validation_twins
C, D, only = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
histories = list(csv.DictReader(open(f"{D}/histories.csv")))
validation = {r["task"] for r in histories if r["split"] == "VAL"}
readout = {r["branch"] for r in histories if r["split"] == "VAL" or r["tracked"] == "1"}
twins = validation_twins([f"{D}/tasks.jsonl", f"{C}/split/coach/tasks.jsonl"], validation) - validation
lines = [*open(f"{D}/branches-all.jsonl")]
if not only:
    lines += gzip.open(f"{C}/split/coach/branches.jsonl.gz", "rt")
kept, seen, repeats = [], set(), 0
for line in lines:
    branch = json.loads(line)
    if branch["id"] in twins:
        continue
    if only and f"{branch['id']}@{branch['sample_index']}@{branch['decision']}" not in readout:
        continue
    keys = ("role", "content", "name", "tool_calls", "tool_call_id")
    prompt = branch["messages"][: branch["decision"]]
    history = json.dumps([{k: m[k] for k in keys if m.get(k) is not None} for m in prompt])
    repeats += history in seen
    if history not in seen:
        seen.add(history)
        kept.append(line)
open(f"{D}/branches-plus.jsonl", "w").writelines(kept)
print(f"branches-plus: {len(kept)} histories{' (validation and tracked only)' if only else ''}; validation twins "
      f"{sorted(twins)} not sampled; {repeats} exact repeats")
EOF
    cat "$D/tasks.jsonl" "$C/split/coach/tasks.jsonl" > "$D/tasks-plus.jsonl"
    RUN=r6.$((k + 1)) MODEL=$M/r6.$k-sr-seed0 ROUND=$k BRANCHES=$D/branches-plus.jsonl READY= \
        TASKS=$D/tasks-plus.jsonl COACH=$([ "$VALIDATION_ONLY" = 1 ] || echo "$C/split/coach/histories.csv") \
        bash "$W/r6_job.sh" > "$R/logs/r6.$((k + 1))-job.log" 2>&1
    echo "round $((k + 1)) data end $(date -u +%T) exit $?"
    echo $(( $(date +%s) - started )) > "$W/round-seconds.txt"
    tail -6 "$R/logs/r6.$((k + 1))-job.log"
    python3 "$C/r6_round_report.py" --round "$k" --before "$R/results/$run-grade/samples-round$((k - 1)).csv" \
        --after "$R/results/r6.$((k + 1))-grade/samples-round$k.csv" --train-log "$W/train/train.log" \
        --step-plan "$W/step-plan.txt" --manifest "$W/groups.csv" --since "$SINCE" --rate "$RATE" \
        > "$W/report.txt" 2>&1
    echo "round $k report $(date -u +%T)"
    cat "$W/report.txt"
done
echo LOOP_DONE
