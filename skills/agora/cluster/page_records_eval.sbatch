#!/bin/bash
# Scores a model on held-out page-record rows, on one GPU. The rows are built here from a directory of collected
# pages, or read from ROWS, a directory that already holds heldout.jsonl.
#   REF=<ref> MODEL=<Hub id or path> PAGES=<dir under data/> BUILD_ARGS="--heldout_from 2026-10-01" \
#       SCORE_ARGS="--batch_size 2" sbatch --export=ALL page_records_eval.sbatch
#   REF=<ref> ROWS=<dir with heldout.jsonl> SCORE_ARGS="--batch_size 8" sbatch --export=ALL page_records_eval.sbatch
# The model is read from the HF cache a login node filled: compute nodes may have no network.
#SBATCH --job-name=halo-pagerecords
#SBATCH --time=01:00:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -uo pipefail
ROOT=$SCRATCH/halo-competition
X=$ROOT/bin/halo_exec.sh
REF=${REF:-x/ft-hf/page-records}
MODEL=${MODEL:-Qwen/Qwen3-4B-Instruct-2507}
PAGES=${PAGES:-$ROOT/data/ft/pilot-pages}
OUT=$ROOT/results/$SLURM_JOB_ID
mkdir -p "$OUT" "$SLURM_TMPDIR/rows"
git clone --quiet --branch "$REF" "$ROOT/halo-private.git" "$SLURM_TMPDIR/checkout" || exit 1
export HALOC_CHECKOUT=$SLURM_TMPDIR/checkout
export HF_HUB_OFFLINE=1
hostname; date; git -C "$HALOC_CHECKOUT" log --oneline -1
began=$(date +%s)
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
if [ -n "${ROWS:-}" ]; then
    cp "$ROWS/heldout.jsonl" "$SLURM_TMPDIR/rows/" || exit 1
    echo "rows from $ROWS: $(wc -l < "$SLURM_TMPDIR/rows/heldout.jsonl") held out, sha256 $(sha256sum "$SLURM_TMPDIR/rows/heldout.jsonl" | cut -c1-16)"
else
    echo "== build =="
    "$X" python scripts/before_training/prepare_page_records.py --pages "$PAGES" --output_dir "$SLURM_TMPDIR/rows" ${BUILD_ARGS:-} 2>&1 \
        | grep -v squashfuse_ll | tail -20
    echo "build exit: ${PIPESTATUS[0]}"
fi
echo "== score $MODEL =="
"$X" python scripts/inference/generation/score_page_records.py --model_id "$MODEL" \
    --dataset "$SLURM_TMPDIR/rows/heldout.jsonl" --output_path "$SLURM_TMPDIR/rows/scores.json" ${SCORE_ARGS:-} 2>&1 \
    | grep -v squashfuse_ll | tail -40
echo "score exit: ${PIPESTATUS[0]}"
cp "$SLURM_TMPDIR"/rows/scores.json "$OUT/"
[ -n "${ROWS:-}" ] || cp "$SLURM_TMPDIR"/rows/*.jsonl "$OUT/"
ls -la "$OUT"; date; echo "seconds in the job: $(( $(date +%s) - began ))"; echo PAGERECORDS_DONE
