#!/bin/bash
# gpt-oss-20b LoRA SFT smoke on one H100: attention plus native expert LoRA, live frozen sinks on compiled
# flex_attention, a few steps at each row length of LENGTHS (and once on rows of mixed length unless MIXED=0, to see
# recompiles), then the merged save of the first length served by vLLM and scored on held trial replies against the
# base twice: the MXFP4 checkpoint, and the bf16 base at BF16_BASE. That bf16 base is the merged save of a run at
# learning rate 0 from the MXFP4 checkpoint (its LoRA B stays zero), written once by the same merge as the trained
# model and kept, and every other run trains from it. FLCE=1 (the default) fuses lm_head with the loss: otherwise the
# loss keeps fp32 logits, 24.6 GiB at 32k tokens over the 201k vocabulary. SERVE=0 skips the merged save and vLLM.
#   TRIAL=<hill-climb job whose a0/replies_r0.jsonl gives the text> LENGTHS="8192 16384 32768" \
#       sbatch --account=rrg-tayebi_gpu --export=ALL kernel_sft_smoke.sbatch
# The rows are gpt-oss-20b's own replies cut to length (kernel_sft_smoke.py): a check of memory, step time, the merge
# and serving, never a number about learning.
#SBATCH --job-name=kernel-sft-smoke
#SBATCH --time=04:00:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=192G
set -uo pipefail
module load apptainer
ROOT=$SCRATCH/halo-competition
X=$ROOT/bin/halo_exec.sh
REF=${REF:-work}
TRIAL=${TRIAL:-28780657}
LENGTHS=${LENGTHS:-8192 16384 32768}
STEPS=${STEPS:-5}
LORA_R=${LORA_R:-16}
MIXED=${MIXED:-1}
FLCE=${FLCE:-1}
SERVE=${SERVE:-1}
BF16_BASE=${BF16_BASE:-$ROOT/data/models/gpt-oss-20b-bf16-halo}
SRC=$ROOT/results/$TRIAL
OUT=$ROOT/results/$SLURM_JOB_ID
WORK=$SLURM_TMPDIR/sft
MODEL=$(ls -d "$ROOT"/data/hf/hub/models--openai--gpt-oss-20b/snapshots/*/ | head -1)
MODEL=${MODEL%/}
mkdir -p "$OUT" "$WORK" "$SLURM_TMPDIR/ht" "$SLURM_TMPDIR/triton"
git clone --quiet --branch "$REF" "$ROOT/halo-private.git" "$SLURM_TMPDIR/checkout" || exit 1
export HALOC_CHECKOUT=$SLURM_TMPDIR/checkout
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cp "$ROOT/bin/kernel_sft_smoke.py" "$SRC/tasks.jsonl" "$SRC/a0/replies_r0.jsonl" "$WORK/" || exit 1
{ date; hostname; git -C "$HALOC_CHECKOUT" log --oneline -1; echo "model $MODEL trial $TRIAL lengths $LENGTHS steps $STEPS r $LORA_R"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; } | tee "$OUT/env.txt"
began=$(date +%s)

# A writable copy of the snapshot on the node's disk: the Hub cache keeps its files read-only and the save copies them
# with their modes, and every load reads local disk rather than scratch.
BASE=$WORK/base
mkdir -p "$BASE"
for file in "$MODEL"/*; do cp -L "$file" "$BASE/" && chmod u+w "$BASE/$(basename "$file")"; done

run() { # run <label> <log> <command...>: the command's last lines and its exit code
    local label=$1 log=$2; shift 2
    echo "=== $label $(date +%T)"
    "$X" "$@" > "$log" 2>&1
    local code=$?
    grep -v squashfuse_ll "$log" | tail -"${TAIL_LINES:-25}"
    echo "exit $code $(date +%T) | seconds since the job began: $(( $(date +%s) - began ))"
    return "$code"
}

train() { # train <name> <length> <rows> <save: yes|no> [learning rate]
    local name=$1 length=$2 rows=$3 save=$4 rate=${5:-1.0e-04} strategy=no
    [ "$save" = yes ] && strategy=steps
    cat > "$WORK/$name.yaml" <<YAML
model_name_or_path: $TRAIN_FROM
dataset:
- $rows
conversation_field: messages
chat_template: jinja-templates/gpt-oss/gpt-oss-harmony.jinja
force_chat_template: true
assistant_message_template: "<|start|>assistant"
attn_implementation: flex_attention
reset_sinks: false
use_peft: true
lora_r: $LORA_R
lora_alpha: $(( 2 * LORA_R ))
lora_target_modules: [q_proj, k_proj, v_proj, o_proj, gate_up_proj, down_proj]
merge_expert_lora_on_save: true
per_device_train_batch_size: 1
gradient_accumulation_steps: 1
max_steps: $STEPS
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: false
learning_rate: $rate
lr_scheduler_type: constant
max_length: $length
output_dir: $WORK/$name
save_only_model: true
save_strategy: $strategy
save_steps: $STEPS
logging_steps: 1
logging_first_step: true
liger_kernel_config:
  fused_linear_cross_entropy: $([ "$FLCE" = 1 ] && echo true || echo false)
report_to: none
dataloader_num_workers: 1
seed: 0
YAML
    nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$WORK/$name.mem" &
    local monitor=$!
    run "train $name" "$OUT/$name.log" torchrun --nproc_per_node=1 --master_port=29511 scripts/training/sft.py \
        "$WORK/$name.yaml"
    local code=$?
    kill "$monitor" 2>/dev/null
    echo "peak GPU memory $name: $(sort -n "$WORK/$name.mem" | tail -1) MiB"
    grep -E "'loss'|\"loss\"|train_runtime|grad_norm" "$OUT/$name.log" | tail -n 8
    cp "$WORK/$name.yaml" "$OUT/"
    return "$code"
}

first=${LENGTHS%% *}
last_save() { # last_save <run>: its last checkpoint, with the base's tokenizer files where the save left them out
    local save
    save=$(ls -d "$WORK/$1"/checkpoint-* 2>/dev/null | sort -V | tail -1)
    [ -n "$save" ] || return 1
    for file in "$BASE"/tokenizer* "$BASE"/special_tokens_map.json "$BASE"/chat_template.jinja; do
        [ -e "$file" ] && [ ! -e "$save/$(basename "$file")" ] && cp "$file" "$save/"
    done
    echo "$save"
}
if [ ! -e "$BF16_BASE/config.json" ]; then
    run "rows L$first" "$OUT/rows_L$first.log" python "$WORK/kernel_sft_smoke.py" rows "$BASE" "$WORK/tasks.jsonl" \
        "$WORK/replies_r0.jsonl" "$WORK/rows_L$first.jsonl" "$first" "$STEPS" || exit 1
    TRAIN_FROM=$BASE
    train "zero_L$first" "$first" "$WORK/rows_L$first.jsonl" yes 0.0 || exit 1
    ZERO=$(last_save "zero_L$first") || { echo "no merged checkpoint under $WORK/zero_L$first"; exit 1; }
    mkdir -p "$(dirname "$BF16_BASE")" && cp -r "$ZERO" "$BF16_BASE.partial" && rm -rf "$BF16_BASE.partial/resume_adapter" \
        && mv "$BF16_BASE.partial" "$BF16_BASE" && echo "bf16 base written to $BF16_BASE from the learning-rate-0 run"
fi
ls -la "$BF16_BASE" | tee "$OUT/bf16_base_listing.txt"
cp -r "$BF16_BASE" "$WORK/bf16" || exit 1
TRAIN_FROM=$WORK/bf16
for length in $LENGTHS; do
    run "rows L$length" "$OUT/rows_L$length.log" python "$WORK/kernel_sft_smoke.py" rows "$BASE" "$WORK/tasks.jsonl" \
        "$WORK/replies_r0.jsonl" "$WORK/rows_L$length.jsonl" "$length" "$STEPS" || continue
    save=no
    [ "$length" = "$first" ] && [ "$SERVE" = 1 ] && save=yes
    train "L$length" "$length" "$WORK/rows_L$length.jsonl" "$save"
done
if [ "$MIXED" = 1 ]; then
    run "rows mixed L$first" "$OUT/rows_mixed.log" python "$WORK/kernel_sft_smoke.py" rows "$BASE" "$WORK/tasks.jsonl" \
        "$WORK/replies_r0.jsonl" "$WORK/rows_mixed.jsonl" "$first" "$STEPS" --vary \
        && train "mixed_L$first" "$first" "$WORK/rows_mixed.jsonl" no
fi

if [ "$SERVE" != 1 ]; then date; echo "seconds in the job: $(( $(date +%s) - began ))"; echo SFT_SMOKE_DONE; exit 0; fi
MERGED=$(last_save "L$first") || { echo "no merged checkpoint under $WORK/L$first"; exit 1; }
ls -la "$MERGED" | tee "$OUT/merged_listing.txt"
V=(apptainer exec --nv --cleanenv --bind "$ROOT:$ROOT" --bind "$SLURM_TMPDIR:$SLURM_TMPDIR" --pwd "$WORK"
   --env "TMPDIR=$SLURM_TMPDIR/ht" --env "TRITON_CACHE_DIR=$SLURM_TMPDIR/triton" --env HF_HUB_OFFLINE=1
   --env "HF_HOME=$ROOT/data/hf" --env VLLM_ENABLE_V1_MULTIPROCESSING=0 --env VLLM_ENFORCE_STRICT_TOOL_CALLING=0
   "$ROOT/images/halo-vllm-0.32.0-1.3.0.sif")
for label in base_mxfp4 base_bf16 merged; do
    case $label in base_mxfp4) path=$BASE ;; base_bf16) path=$WORK/bf16 ;; merged) path=$MERGED ;; esac
    echo "=== serve $label $(date +%T)"
    "${V[@]}" python3 kernel_sft_smoke.py serve "$path" tasks.jsonl replies_r0.jsonl "$OUT/serve_$label.json" \
        > "$OUT/serve_$label.log" 2>&1
    echo "exit $? $(date +%T)"; tail -n 3 "$OUT/serve_$label.log"
done
{ echo "trained (merged) against the bf16 base:"
  "${V[@]}" python3 kernel_sft_smoke.py compare "$OUT/serve_base_bf16.json" "$OUT/serve_merged.json"
  echo "bf16 base against the MXFP4 base (kernel and numerics alone):"
  "${V[@]}" python3 kernel_sft_smoke.py compare "$OUT/serve_base_mxfp4.json" "$OUT/serve_base_bf16.json"; } | tee "$OUT/compare.txt"
date; echo "seconds in the job: $(( $(date +%s) - began ))"; echo SFT_SMOKE_DONE
