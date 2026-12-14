#!/bin/bash
# The ft-gpt-oss eval: one model on the 37 held-out kernel tasks, 4 attempts each, at one repeat of the paired seed
# schedule (seed_schedule.py), from this checkout on the public Halo images. One node with Docker and 2 H100s and
# nothing else on them: vLLM serves the model on GPU 0 and one grader times kernels on GPU 1. The settings are the
# final eval's (final_eval.sh): timing arm at train timing, medium effort, temperature 1.0, top_p 1.0, 30,000 max
# tokens, up to 12 turns, auto-submit (an attempt that ends without a submit is graded on its last kernel that passed
# test), reasoning kept. Repeats 1, 2 and 3 are the final eval's seeds, the same for every model.
#   bash skills/agora/cluster/heldout_eval.sh <model: Hub id or local directory> [repeat, default 1]
# SCRATCH names a large volume (default: the largest local mount with over 100 GB free). The model and the results
# go under $SCRATCH/halo-competition; the last lines printed are the score.
set -uo pipefail
MODEL=${1:?usage: heldout_eval.sh <model: Hub id or local directory> [repeat]}
REPEAT=${2:-1}
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(git -C "$HERE" rev-parse --show-toplevel) || exit 1
SCRATCH=${SCRATCH:-$(findmnt -rbno TARGET,AVAIL,FSTYPE | awk '$1!="/" && $3!~/tmpfs|overlay|squashfs|nfs|fuse|autofs/ && $2+0>100e9{print $2,$1}' | sort -rn | head -1 | awk '{print $2}')}
[ -n "$SCRATCH" ] || { echo "HELDOUT_EVAL_REFUSED: no local volume with 100 GB free; set SCRATCH"; exit 1; }
export SCRATCH
R=$SCRATCH/halo-competition
IMAGE=public.ecr.aws/whitecircle/halo:hopper-1.3.0
VSIF=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0
TASKS=$REPO/skills/agora/results/hill-climb-28780657/tasks.jsonl
busy=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
[ "$busy" = 0 ] || { echo "HELDOUT_EVAL_REFUSED: $busy processes already on the GPUs; grading must run alone"; exit 1; }
mkdir -p "$R/logs" "$R/tmp" "$R/data/models" "$R/results" || exit 1

# kernel_env_eval.sbatch runs a commit of a bare repository: this checkout's HEAD.
REF=$(git -C "$REPO" rev-parse HEAD) || exit 1
[ -d "$R/halo-private.git" ] || git init --quiet --bare "$R/halo-private.git" || exit 1
git -C "$R/halo-private.git" fetch --quiet "$REPO" "+HEAD:refs/heads/heldout-eval" || exit 1

if [ -s "$MODEL/config.json" ]; then
    MODEL_DIR=$(cd "$MODEL" && pwd)
else  # a public Hub model, without the original/ and metal/ copies of the weights
    MODEL_DIR=$R/data/models/$(echo "$MODEL" | tr '/' '_')
    HALOC_SIF=$IMAGE HALOC_CHECKOUT=$REPO SLURM_TMPDIR=$R/tmp bash "$HERE/halo_exec_docker.sh" \
        python -c 'import sys; from huggingface_hub import snapshot_download; snapshot_download(sys.argv[1], local_dir=sys.argv[2], ignore_patterns=["original/*", "metal/*"])' \
        "$MODEL" "$MODEL_DIR" || { echo "HELDOUT_EVAL_REFUSED: could not download $MODEL"; exit 1; }
fi
[ -s "$MODEL_DIR/config.json" ] || { echo "HELDOUT_EVAL_REFUSED: no model at $MODEL_DIR"; exit 1; }

name=heldout-$(basename "$MODEL_DIR")-r$REPEAT-$(date -u +%Y%m%d-%H%M%S)
OUT=$R/results/$name
# vLLM binds a socket at <job temp>/ht/<36-character id>, and a socket path holds at most 107 characters.
mkdir -p "$OUT" || exit 1
TMPD=$(mktemp -d "$R/tmp/h$REPEAT-XXXXXX") || exit 1
[ ${#TMPD} -le 67 ] || { rmdir "$TMPD"; echo "HELDOUT_EVAL_REFUSED: $TMPD leaves too little of vLLM's 107-character socket path; set SCRATCH to a shorter path"; exit 1; }
job=
cleanup() {  # on any exit: the job, its containers, which can outlive it, and its copy of the weights
    [ -z "$job" ] || kill "$job" 2> /dev/null
    for c in $(docker ps -q); do
        docker inspect --format '{{range .Mounts}}{{.Source}} {{end}}' "$c" | grep -q "$TMPD/checkout" \
            && docker kill "$c" > /dev/null
    done
    rm -rf "$TMPD/eval/model"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
python3 "$HERE/seed_schedule.py" write "$TASKS" --repeat "$REPEAT" --attempts 4 --out "$OUT/schedule-planned.tsv" \
    > /dev/null || exit 1
echo "$name start $(date -u +%T): $MODEL at repeat $REPEAT, checkout $REF"
env SCRATCH="$SCRATCH" HALOC_EXEC="$HERE/halo_exec_docker.sh" VSIF="$VSIF" REF="$REF" \
    MODEL_DIR="$MODEL_DIR" TASKS="$TASKS" ARM=timing TIMING=train EFFORT=medium SAMPLES=1 MAX_TOKENS=30000 WORKERS=32 \
    DROP_PREFIX= FALLBACK=1 KEEP_REASONING=1 PROGRESS=1 SCHEDULE="$OUT/schedule-planned.tsv" VLLM_GPU=0 \
    GRADER_GPUS=1 SLURM_JOB_ID="$name" SLURM_TMPDIR="$TMPD" \
    bash "$HERE/kernel_env_eval.sbatch" > "$R/logs/$name.out" 2>&1 &
job=$!
wait "$job"
code=$?
job=
cleanup
echo "$name end $(date -u +%T) exit $code, log $R/logs/$name.out"
[ "$code" = 0 ] || exit "$code"
python3 "$HERE/seed_schedule.py" used "$OUT/trajectories.jsonl" --repeat "$REPEAT" --out "$OUT/schedule-used.tsv" \
    > /dev/null && python3 "$HERE/seed_schedule.py" check "$OUT/schedule-planned.tsv" "$OUT/schedule-used.tsv" \
    || { echo "HELDOUT_EVAL_OFF_PLAN: the run did not use repeat $REPEAT's seeds"; exit 2; }
python3 - "$OUT/trajectories.jsonl" <<'EOF'
import json, sys
apart = "kb-16090-reduce_prod"  # reported apart from the score, as in every held-out eval of this submission
rows = {}
for line in map(json.loads, open(sys.argv[1], encoding="utf-8")):
    if line.get("type") == "episode":
        sub = (line.get("info") or {}).get("kernel_submission") or {}
        rows.setdefault(line["id"], []).append((sub.get("status") == "pass", sub.get("submitted_by") != "fallback"))
scored = [r for t, a in rows.items() if t != apart for r in a]
print(f"tasks {len(rows)}, attempts {sum(map(len, rows.values()))}")
print(f"score (auto-submit): {sum(p for p, _ in scored)} of {len(scored)}")
print(f"as the model submitted: {sum(p and own for p, own in scored)} of {len(scored)}")
print(f"{apart}: {sum(p for p, _ in rows.get(apart, []))} of {len(rows.get(apart, []))}")
EOF
