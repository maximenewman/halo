#!/bin/bash
# Checkpoint-0 inference baseline of gpt-oss-20b on one H100: vLLM 0.32.0 as Halo runs rollouts (latency,
# throughput, prefill, a profiled pass) and the transformers eager forward in the Halo image (speed, per-module
# GPU time, greedy parity ids). Each step runs on its own; results/<job>/ keeps every output.
#SBATCH --job-name=infer-baseline
#SBATCH --time=01:30:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
set -uo pipefail
module load apptainer
ROOT=$SCRATCH/halo-competition
OUT=$ROOT/results/$SLURM_JOB_ID
WS=$SLURM_TMPDIR/ws
mkdir -p "$OUT" "$WS" "$SLURM_TMPDIR/ht"
SNAP=$(ls -d "$ROOT"/data/hf/hub/models--openai--gpt-oss-20b/snapshots/* | head -1)
cp "$ROOT"/bin/{vllm_profile.py,trace_kernel_summary.py,hf_inference_baseline.py} "$WS/"
cp "$ROOT/images/halo-vllm-0.32.0-1.3.0.sif" "$SLURM_TMPDIR/vllm.sif" || exit 1
cp "$ROOT/images/halo-hopper-1.3.0.sif" "$SLURM_TMPDIR/halo.sif" || exit 1

{ date; hostname; nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.sm,power.limit,memory.total --format=csv
  echo "snapshot $SNAP"; sha256sum "$SLURM_TMPDIR/vllm.sif" "$SLURM_TMPDIR/halo.sif"; } > "$OUT/env.txt" 2>&1
cat "$OUT/env.txt"

V=(apptainer exec --nv --cleanenv --bind "$ROOT:$ROOT" --bind "$SLURM_TMPDIR:$SLURM_TMPDIR" --pwd "$WS"
   --env HF_HUB_OFFLINE=1 --env "HF_HOME=$ROOT/data/hf" --env "TMPDIR=$SLURM_TMPDIR/ht" --env VLLM_USE_V2_MODEL_RUNNER=1
   --env VLLM_ENFORCE_STRICT_TOOL_CALLING=0 "$SLURM_TMPDIR/vllm.sif")
# Halo's rollout server flags that change speed; prefix caching off so repeated benchmark prompts cannot hit it.
ENGINE=(--moe-backend triton --gpu-memory-utilization 0.85 --no-enable-prefix-caching --max-model-len 10240 --dtype auto)

"${V[@]}" vllm bench latency --help=all > "$OUT/vllm_latency_help.txt" 2>&1
"${V[@]}" vllm bench throughput --help=all > "$OUT/vllm_throughput_help.txt" 2>&1

step() { local name=$1; shift; echo "=== $name $(date +%T)"; "$@" > "$OUT/$name.log" 2>&1; echo "exit $? $(date +%T)"; tail -n 6 "$OUT/$name.log"; }

for bs in 1 32; do
    step "vllm_latency_bs${bs}" "${V[@]}" vllm bench latency --model "$SNAP" "${ENGINE[@]}" --input-len 1024 --output-len 512 \
        --batch-size "$bs" --num-iters-warmup 3 --num-iters 10 --output-json "$OUT/vllm_latency_bs${bs}.json"
done
step vllm_prefill_bs4_in8192 "${V[@]}" vllm bench latency --model "$SNAP" "${ENGINE[@]}" --input-len 8192 --output-len 1 \
    --batch-size 4 --num-iters-warmup 3 --num-iters 10 --output-json "$OUT/vllm_prefill_bs4_in8192.json"
LEN=(--input-len 1024 --output-len 1024)
"${V[@]}" vllm bench throughput --help=all 2>/dev/null | grep -q -- "--random-input-len" && LEN=(--random-input-len 1024 --random-output-len 1024)
for rep in 1 2 3; do
    step "vllm_throughput_r$rep" "${V[@]}" vllm bench throughput --model "$SNAP" "${ENGINE[@]}" --dataset-name random \
        "${LEN[@]}" --num-prompts 512 --seed 0 --output-json "$OUT/vllm_throughput_r$rep.json"
done
step vllm_profile "${V[@]}" python3 vllm_profile.py "$SNAP" "$SLURM_TMPDIR/traces" moe_backend=triton \
    gpu_memory_utilization=0.85 enable_prefix_caching=false max_model_len=10240
step trace_summary "${V[@]}" bash -c "python3 trace_kernel_summary.py $OUT/vllm_kernel_families.json \$(find $SLURM_TMPDIR/traces -name '*.json*' -not -path '*/all/*' | sort)"
tar -czf "$OUT/vllm_traces.tar.gz" -C "$SLURM_TMPDIR" traces 2>/dev/null

export HALOC_SIF=$SLURM_TMPDIR/halo.sif HALOC_CHECKOUT=$WS HF_HUB_OFFLINE=1
step hf_eager "$ROOT/bin/halo_exec.sh" python hf_inference_baseline.py "$OUT/hf_eager.json" "$SNAP"
date
echo BASELINE_DONE
