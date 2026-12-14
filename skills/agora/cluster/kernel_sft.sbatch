#!/bin/bash
# gpt-oss-20b LoRA SFT on one H100 from sft_assemble.py's rows, one row per assistant turn: attention plus expert LoRA
# with live sinks on flex_attention, fused cross-entropy, each row's last turn trained alone, and the merged bf16 model
# of the last epoch written to data/models/sft-<job> (a few files, so scratch's file quota holds it). The recipe is
# kernel_sft_smoke.sbatch's, whose run checked memory to 32k-token rows, the merge and vLLM serving.
#   ROWS=$SCRATCH/halo-competition/data/sft/<rows>.jsonl sbatch --account=rrg-tayebi_gpu --export=ALL kernel_sft.sbatch
# Then score it in the RL tool format, beside the base on the same tasks:
#   MODEL_DIR=$SCRATCH/halo-competition/data/models/sft-<job> sbatch --dependency=afterok:<job> ... kernel_env_eval.sbatch
# METHOD=grpo runs one offline-GRPO pass over grpo_rows.py's groups instead, kernel_sft.py --method grpo's recipe, from
# a merged checkpoint as BF16_BASE; ADVANTAGE is required, and EPOCHS, LR, LORA_R, ACCUMULATE and MAX_LENGTH apply:
#   METHOD=grpo ADVANTAGE=mean_center MIN_LOG_PROB=null EPOCHS=1 LR=1e-5 LORA_R=32 ACCUMULATE=32 MAX_LENGTH=30000 \
#     BF16_BASE=<merged model> ROWS=<rows> sbatch --account=rrg-tayebi_gpu --export=ALL kernel_sft.sbatch
#SBATCH --job-name=kernel-sft
#SBATCH --time=06:00:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=192G
set -uo pipefail
module load apptainer
ROOT=$SCRATCH/halo-competition
X=$ROOT/bin/halo_exec.sh
REF=${REF:-work}
ROWS=${ROWS:?the assembled rows JSONL}
BF16_BASE=${BF16_BASE:-$ROOT/data/models/gpt-oss-20b-bf16-halo}
EPOCHS=${EPOCHS:-2}
LR=${LR:-1.0e-04}
LORA_R=${LORA_R:-16}
ACCUMULATE=${ACCUMULATE:-8}
MAX_LENGTH=${MAX_LENGTH:-32768}
METHOD=${METHOD:-sft}
ADVANTAGE=${ADVANTAGE:-}
KL_BETA=${KL_BETA:-0.0}
MIN_LOG_PROB=${MIN_LOG_PROB:--3.0}
PG_FORMULATION=${PG_FORMULATION:-reinforce}
case "$METHOD" in
    sft) SCRIPT=scripts/training/sft.py ;;
    grpo) SCRIPT=scripts/training/grpo/offline.py
          [ -n "$ADVANTAGE" ] || { echo "METHOD=grpo needs ADVANTAGE: the group advantage is a choice each run states"; exit 1; } ;;
    *) echo "METHOD is sft or grpo, got $METHOD"; exit 1 ;;
esac
OUT=$ROOT/results/$SLURM_JOB_ID
SAVE=$ROOT/data/models/sft-$SLURM_JOB_ID
WORK=$SLURM_TMPDIR/sft
mkdir -p "$OUT" "$WORK"
git clone --quiet --no-checkout "$ROOT/halo-private.git" "$SLURM_TMPDIR/checkout" || exit 1
git -C "$SLURM_TMPDIR/checkout" checkout --quiet "$REF" || exit 1  # a branch or a commit
export HALOC_CHECKOUT=$SLURM_TMPDIR/checkout
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cp "$ROWS" "$WORK/rows.jsonl" || exit 1
{ date; hostname; git -C "$HALOC_CHECKOUT" log --oneline -1
  echo "rows $ROWS ($(wc -l < "$WORK/rows.jsonl") rows, sha256 $(sha256sum "$WORK/rows.jsonl" | cut -c1-16)) base $BF16_BASE"
  echo "method $METHOD advantage ${ADVANTAGE:--} epochs $EPOCHS lr $LR r $LORA_R accumulate $ACCUMULATE max_length $MAX_LENGTH" \
       "kl_beta $KL_BETA min_log_prob $MIN_LOG_PROB pg_formulation $PG_FORMULATION"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; } | tee "$OUT/env.txt"
cp -r "$BF16_BASE" "$WORK/base" || exit 1

export WORK METHOD LORA_R ADVANTAGE PG_FORMULATION KL_BETA MIN_LOG_PROB MAX_LENGTH ACCUMULATE EPOCHS LR
bash "$ROOT/bin/kernel_train_yaml.sh" > "$WORK/sft.yaml" || exit 1  # bin/ holds this script's own recipe
cp "$WORK/sft.yaml" "$OUT/"
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > "$WORK/mem.txt" &
monitor=$!
# Each epoch's merged checkpoint leaves the node's disk once complete (trainer_state.json is written last), with the
# base's tokenizer files where the save left them out, minus its adapter: a run the time limit ends keeps its last
# finished epoch as $SAVE-checkpoint-<step>.
keep_checkpoints() {
    local dir copy file
    for dir in $(ls -d "$WORK/run"/checkpoint-* 2>/dev/null | sort -V); do
        copy=$SAVE-$(basename "$dir")
        [ -f "$dir/trainer_state.json" ] && [ ! -e "$copy" ] || continue
        cp -r "$dir" "$copy.partial" || return 1
        rm -rf "$copy.partial/resume_adapter"
        for file in "$WORK/base"/tokenizer* "$WORK/base"/special_tokens_map.json "$WORK/base"/chat_template.jinja; do
            [ -e "$file" ] && [ ! -e "$copy.partial/$(basename "$file")" ] && cp "$file" "$copy.partial/"
        done
        mv "$copy.partial" "$copy" && echo "kept $(basename "$dir") as $copy $(date +%T)"
    done
}
echo "=== train $(date +%T)"
"$X" torchrun --nproc_per_node=1 --master_port=29511 "$SCRIPT" "$WORK/sft.yaml" > "$OUT/train.log" 2>&1 &
train=$!
while kill -0 "$train" 2>/dev/null; do keep_checkpoints; sleep 60; done
wait "$train"
code=$?
kill "$monitor" 2>/dev/null
grep -v squashfuse_ll "$OUT/train.log" | grep -E "max_length|rows|'loss'|\"loss\"|train_runtime" | tail -40
echo "train exit $code $(date +%T), peak GPU memory $(sort -n "$WORK/mem.txt" | tail -1) MiB"
[ "$code" = 0 ] || exit "$code"
keep_checkpoints || exit 1

# The last epoch's merged checkpoint becomes $SAVE; earlier epochs stay beside it.
last=$(ls -d "$SAVE"-checkpoint-* 2>/dev/null | grep -v partial | sort -V | tail -1)
[ -n "$last" ] || { echo "no checkpoint under $WORK/run"; exit 1; }
mv "$last" "$SAVE" || exit 1
ls -la "$SAVE" | tee "$OUT/merged_listing.txt"
echo "merged model of $(basename "$last") in $SAVE: $(find "$SAVE" -type f | wc -l) files"
date; echo KERNEL_SFT_DONE
