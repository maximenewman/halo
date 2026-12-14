#!/bin/bash
# Page records end to end on one GPU: build the rows, train a LoRA on train.jsonl, merge it, and score the base and the
# merged model on heldout.jsonl.
#   REF=<ref> MODEL=<snapshot dir> PAGES=<dir under data/> BUILD_ARGS="--heldout_from 2026-10-01" EPOCHS=3 \
#       MAX_LENGTH=12288 sbatch --export=ALL page_records_sft.sbatch
#   REF=<ref> ROWS=<dir with train.jsonl and heldout.jsonl> SCORE_ARGS="--batch_size 8 --max_tokens 2048" \
#       sbatch --time=05:00:00 --export=ALL page_records_sft.sbatch
# With ROWS the job reads rows built elsewhere and needs no pages on the cluster. SMOKE=1 trains on every page and
# scores those same pages: a check that the loop runs and learns, never a number of record. The model is a snapshot
# directory of the HF cache a login node filled: compute nodes may have no network. KEEP_ADAPTER=1 copies the last
# adapter into the job's results.
#SBATCH --job-name=halo-pagesft
#SBATCH --time=02:00:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
set -uo pipefail
ROOT=$SCRATCH/halo-competition
X=$ROOT/bin/halo_exec.sh
REF=${REF:-x/ft-hf/page-records}
MODEL=${MODEL:-$(ls -d "$ROOT"/data/hf/hub/models--Qwen--Qwen3-4B-Instruct-2507/snapshots/*/ | head -1)}
MODEL=${MODEL%/}
PAGES=${PAGES:-$ROOT/data/ft/pilot-pages}
OUT=$ROOT/results/$SLURM_JOB_ID
WORK=$SLURM_TMPDIR/pagesft
mkdir -p "$OUT" "$WORK/rows"
git clone --quiet --branch "$REF" "$ROOT/halo-private.git" "$SLURM_TMPDIR/checkout" || exit 1
export HALOC_CHECKOUT=$SLURM_TMPDIR/checkout
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
hostname; date; git -C "$HALOC_CHECKOUT" log --oneline -1
began=$(date +%s)
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader

# A writable stand-in for the snapshot directory: the Hub cache keeps its large files read-only, tokenizer.json among
# them, and the merge tool copies the base's non-weight files with their modes before it saves the tokenizer over them.
BASE=$WORK/base
mkdir -p "$BASE"
for file in "$MODEL"/*; do
    case "$file" in
        *.safetensors) ln -s "$(readlink -f "$file")" "$BASE/$(basename "$file")" ;;
        *) cp -L "$file" "$BASE/" && chmod u+w "$BASE/$(basename "$file")" ;;
    esac
done
ls -la "$BASE" | head -20

run() { # run <label> <command...>: the command's last lines and its exit code
    local label=$1; shift
    echo "== $label =="
    "$X" "$@" 2>&1 | grep -v squashfuse_ll | tail -"${TAIL_LINES:-30}"
    local code=${PIPESTATUS[0]}
    echo "$label exit: $code | seconds since the job began: $(( $(date +%s) - began ))"
    return "$code"
}

if [ -n "${ROWS:-}" ]; then
    cp "$ROWS/train.jsonl" "$ROWS/heldout.jsonl" "$WORK/rows/" || exit 1
    HELDOUT=$WORK/rows/heldout.jsonl
    for file in train heldout; do
        echo "rows from $ROWS: $(wc -l < "$WORK/rows/$file.jsonl") in $file.jsonl, sha256 $(sha256sum "$WORK/rows/$file.jsonl" | cut -c1-16)"
    done
elif [ -n "${SMOKE:-}" ]; then
    run "build train (smoke: every page)" python scripts/before_training/prepare_page_records.py --pages "$PAGES" \
        --output_dir "$WORK/rows" --heldout_from 9999-12-31 || exit 1
    run "build held out (smoke: the same pages)" python scripts/before_training/prepare_page_records.py --pages "$PAGES" \
        --output_dir "$WORK/scored" --heldout_from 0001-01-01 || exit 1
    HELDOUT=$WORK/scored/heldout.jsonl
else
    run "build" python scripts/before_training/prepare_page_records.py --pages "$PAGES" --output_dir "$WORK/rows" \
        ${BUILD_ARGS:-} || exit 1
    HELDOUT=$WORK/rows/heldout.jsonl
fi

cat > "$WORK/sft.yaml" <<YAML
model_name_or_path: $BASE
dataset:
- $WORK/rows/train.jsonl
conversation_field: messages
assistant_message_template: "<|im_start|>assistant\n"
use_peft: true
lora_r: ${LORA_R:-64}
lora_alpha: ${LORA_ALPHA:-128}
lora_target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
per_device_train_batch_size: 1
gradient_accumulation_steps: ${ACCUMULATION:-1}
num_train_epochs: ${EPOCHS:-3}
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
learning_rate: ${LEARNING_RATE:-1.0e-04}
lr_scheduler_type: cosine
warmup_steps: ${WARMUP_STEPS:-0}
max_length: ${MAX_LENGTH:-12288}
packing: true
output_dir: $WORK/adapter
save_only_model: true
logging_steps: 1
logging_first_step: true
report_to: none
dataloader_num_workers: 2
YAML
cat "$WORK/sft.yaml"
run "train" python scripts/training/sft.py "$WORK/sft.yaml" ${TRAIN_ARGS:-} || exit 1
# The trainer saves the adapter in its last checkpoint directory, not in the output directory itself.
ADAPTER=$(ls -d "$WORK"/adapter/checkpoint-* | sort -V | tail -1)
echo "adapter: $ADAPTER"
run "merge" python scripts/after_training/merge_peft_adapters.py --adapter_dir "$ADAPTER" \
    --output_dir "$WORK/merged" || exit 1
if [ -z "${SKIP_BASE:-}" ]; then
    run "score base" python scripts/inference/generation/score_page_records.py --model_id "$BASE" \
        --dataset "$HELDOUT" --output_path "$WORK/scores-base.json" ${SCORE_ARGS:-}
fi
run "score merged" python scripts/inference/generation/score_page_records.py --model_id "$WORK/merged" \
    --dataset "$HELDOUT" --output_path "$WORK/scores-merged.json" ${SCORE_ARGS:-}
cp "$WORK"/scores-*.json "$WORK/sft.yaml" "$OUT/" 2>/dev/null
if [ -z "${ROWS:-}" ]; then
    cp "$WORK"/rows/*.jsonl "$OUT/" 2>/dev/null
    cp "$HELDOUT" "$OUT/scored-heldout.jsonl"
fi
if [ -n "${KEEP_ADAPTER:-}" ]; then cp -r "$ADAPTER" "$OUT/adapter"; fi
ls -la "$OUT"; date; echo "seconds in the job: $(( $(date +%s) - began ))"; echo PAGESFT_DONE
