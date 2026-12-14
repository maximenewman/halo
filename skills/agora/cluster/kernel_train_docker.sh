#!/bin/bash
# hf/train_job.sh's training half on a Docker host with GPUs, such as a Brev instance: one run of the recipe from
# kernel_train_yaml.sh in the Halo Hopper image through halo_exec_docker.sh, on one GPU. WORK holds base (the start
# model, a folder or a link to one) and rows.jsonl; the run goes to WORK/run, and env.txt, sft.yaml, train.log and
# result.txt beside it. OVERRIDES carries CLI overrides of the recipe's scalar fields, such as --max_prompt_length=9216,
# recorded in env.txt. Every knob kernel_train_yaml.sh reads is given by the caller; there are no defaults here.
# HALOC_CHECKOUT picks the code that trains, such as an earlier round's commit; env.txt records its commit.
#   WORK=<dir> METHOD=grpo ADVANTAGE=mean_center EPOCHS=1 LR=1e-5 LORA_R=32 ACCUMULATE=32 MAX_LENGTH=30000 KL_BETA=0.0 \
#   MIN_LOG_PROB=null PG_FORMULATION=reinforce GPU=0 SCRATCH=/data bash kernel_train_docker.sh
set -uo pipefail
: "${WORK:?}" "${METHOD:?}" "${GPU:?}" "${SCRATCH:?}"
OVERRIDES=${OVERRIDES:-}
case "$METHOD" in
    sft) SCRIPT=scripts/training/sft.py ;;
    grpo) SCRIPT=scripts/training/grpo/offline.py ;;
    *) echo "METHOD is sft or grpo, got $METHOD"; exit 1 ;;
esac
cd "$(dirname "$0")/../../.." || exit 1
{ date -u; hostname; echo "code $(git -C "${HALOC_CHECKOUT:-$PWD}" rev-parse HEAD), recipe $(git rev-parse --short HEAD)"
  echo "rows ($(wc -l < "$WORK/rows.jsonl") rows, sha256 $(sha256sum "$WORK/rows.jsonl" | cut -c1-16)) base $(readlink -f "$WORK/base")"
  echo "method $METHOD advantage ${ADVANTAGE:--} epochs $EPOCHS lr $LR r $LORA_R accumulate $ACCUMULATE max_length $MAX_LENGTH" \
       "kl_beta $KL_BETA min_log_prob $MIN_LOG_PROB pg_formulation $PG_FORMULATION overrides ${OVERRIDES:-none}"
  nvidia-smi -i "$GPU" --query-gpu=name,driver_version,memory.total --format=csv; } | tee "$WORK/env.txt"
bash skills/agora/cluster/kernel_train_yaml.sh > "$WORK/sft.yaml" || exit 1
printf 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True\nWANDB_MODE=disabled\nHF_HUB_OFFLINE=1\n' > "$WORK/train.env"

nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits -lms 1000 > "$WORK/mem.txt" &
monitor=$!
echo "=== train $(date -u +%T)"
# shellcheck disable=SC2086  # OVERRIDES is a list of --key=value words
CUDA_VISIBLE_DEVICES=$GPU HALOC_ENV_FILE=$WORK/train.env skills/agora/cluster/halo_exec_docker.sh \
    torchrun --nproc_per_node=1 --master_port=29511 "$SCRIPT" "$WORK/sft.yaml" $OVERRIDES > "$WORK/train.log" 2>&1
code=$?
kill "$monitor" 2>/dev/null
last=$(ls -d "$WORK/run"/checkpoint-* 2>/dev/null | sort -V | tail -1)
{ echo "train exit $code $(date -u +%T), peak GPU memory $(sort -n "$WORK/mem.txt" | tail -1) MiB"
  grep -o "'train_runtime': [0-9.]*\|'train_steps_per_second': [0-9.]*\|'global_step': [0-9]*" "$WORK/train.log" | tail -3
  [ -n "$last" ] && echo "checkpoint $(basename "$last")"
  [ -n "$last" ] && sha256sum "$last"/resume_adapter/adapter_model.safetensors; } | tee "$WORK/result.txt"
exit "$code"
