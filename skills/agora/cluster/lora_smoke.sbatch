#!/bin/bash
# LoRA parity test for gpt-oss-20b on rorqual: random-B PEFT adapters on the experts (and attention),
# HF + PEFT reference log-probs in the Halo image, the same adapters served by vLLM on the MXFP4
# checkpoint, plus a de-interleaved gate/up control that must fail. See lora_smoke.py.
#   sbatch --account=<rrg-account> lora_smoke.sbatch
#SBATCH --job-name=lora-smoke
#SBATCH --time=01:00:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
set -uo pipefail
module load apptainer

ROOT=$SCRATCH/halo-competition
OUT=$ROOT/results/${SLURM_JOB_ID}_lora_smoke
WS=$SLURM_TMPDIR/ws
mkdir -p "$OUT" "$WS" "$SLURM_TMPDIR/ht"

SNAP=$(ls -d "$ROOT"/data/hf/hub/models--openai--gpt-oss-20b/snapshots/* | head -1)
cp "$ROOT/bin/lora_smoke.py" "$WS/"
cp "$ROOT/images/halo-vllm-0.32.0-1.3.0.sif" "$SLURM_TMPDIR/vllm.sif" || exit 1
cp "$ROOT/images/halo-hopper-1.3.0.sif" "$SLURM_TMPDIR/halo.sif" || exit 1

{ date; hostname; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  echo "snapshot $SNAP"; sha256sum "$SLURM_TMPDIR/vllm.sif" "$SLURM_TMPDIR/halo.sif"; } | tee "$OUT/env.txt"

COMMON=(--nv --cleanenv --bind "$ROOT:$ROOT" --bind "$SLURM_TMPDIR:$SLURM_TMPDIR" --pwd "$WS"
        --env "TMPDIR=$SLURM_TMPDIR/ht")
H=(apptainer exec "${COMMON[@]}" --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1
   --env "HF_HOME=$ROOT/data/hf" "$SLURM_TMPDIR/halo.sif")
V=(apptainer exec "${COMMON[@]}" --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1
   --env "HF_HOME=$ROOT/data/hf" --env VLLM_USE_V2_MODEL_RUNNER=1
   --env VLLM_ENFORCE_STRICT_TOOL_CALLING=0 "$SLURM_TMPDIR/vllm.sif")

step() { local name=$1; shift; echo "=== $name $(date +%T)"; "$@" > "$OUT/$name.log" 2>&1; local rc=$?; echo "exit $rc $(date +%T)"; tail -n 8 "$OUT/$name.log"; return $rc; }

step hf_reference "${H[@]}" python3 lora_smoke.py --hf "$SNAP" "$OUT/adapter_work" || exit 1
step vllm_compare "${V[@]}" python3 lora_smoke.py --vllm "$SNAP" "$OUT/adapter_work" || exit 1

grep -q '"pass": true' "$OUT/adapter_work/smoke_result.json" && \
    echo "LORA_SMOKE_PASS" || { echo "LORA_SMOKE_FAIL"; exit 1; }
date
