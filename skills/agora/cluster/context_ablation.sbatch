#!/bin/bash
# Context ablation on base gpt-oss-20b: 4 card variants x 4 gpt-oss MoE tasks x 8 samples, generated with vLLM 0.32
# in Halo's vLLM image, then graded with the Assay kernel grader in the Halo hopper image (the Modal grader's image).
# Everything lands in results/<job>/.
#SBATCH --job-name=ctx-ablation
#SBATCH --time=02:30:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
set -uo pipefail
module load apptainer
ROOT=$SCRATCH/halo-competition
OUT=$ROOT/results/$SLURM_JOB_ID
WS=$SLURM_TMPDIR/ws
SAMPLES=${SAMPLES:-8}
mkdir -p "$OUT" "$WS" "$SLURM_TMPDIR/ht" "$SLURM_TMPDIR/triton"
SNAP=$(ls -d "$ROOT"/data/hf/hub/models--openai--gpt-oss-20b/snapshots/* | head -1)
cp "$ROOT"/bin/{moe_tasks.py,context_cards.py,ablation_generate.py,ablation_grade.py,ablation_summary.py} "$WS/"
cp -r "$ROOT/bin/assay" "$WS/assay_root"
cp "$ROOT/images/halo-vllm-0.32.0-1.3.0.sif" "$SLURM_TMPDIR/vllm.sif" || exit 1
cp "$ROOT/images/halo-hopper-1.3.0.sif" "$SLURM_TMPDIR/halo.sif" || exit 1
{ date; hostname; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; echo "snapshot $SNAP"
  echo "samples $SAMPLES"; sha256sum "$SLURM_TMPDIR/vllm.sif" "$SLURM_TMPDIR/halo.sif"; } > "$OUT/env.txt" 2>&1
cat "$OUT/env.txt"

COMMON=(--nv --cleanenv --bind "$ROOT:$ROOT" --bind "$SLURM_TMPDIR:$SLURM_TMPDIR" --pwd "$WS"
        --env "TMPDIR=$SLURM_TMPDIR/ht" --env "TRITON_CACHE_DIR=$SLURM_TMPDIR/triton")
V=(apptainer exec "${COMMON[@]}" --env HF_HUB_OFFLINE=1 --env "HF_HOME=$ROOT/data/hf" --env VLLM_USE_V2_MODEL_RUNNER=1
   --env VLLM_ENFORCE_STRICT_TOOL_CALLING=0 --env "PYTHONPATH=$WS/assay_root" "$SLURM_TMPDIR/vllm.sif")
G=(apptainer exec "${COMMON[@]}" --env "PYTHONPATH=$WS/assay_root:$SLURM_TMPDIR/pylib" "$SLURM_TMPDIR/halo.sif")

step() { local name=$1; shift; echo "=== $name $(date +%T)"; "$@" > "$OUT/$name.log" 2>&1; local rc=$?; echo "exit $rc $(date +%T)"; tail -n 8 "$OUT/$name.log"; return $rc; }

step versions "${G[@]}" bash -c "pip install -q --no-deps --target $SLURM_TMPDIR/pylib $ROOT/wheels/*.whl && python -c \"import importlib.metadata as md, torch, triton, helion; print('grader image: torch', torch.__version__, 'triton', triton.__version__, 'helion', md.version('helion'))\"" || exit 1
step tasks "${V[@]}" python3 moe_tasks.py "$OUT/tasks.jsonl" || exit 1
step cards "${V[@]}" python3 context_cards.py "$OUT/tasks.jsonl" "$OUT/prompts.jsonl" || exit 1
step generate "${V[@]}" python3 ablation_generate.py "$SNAP" "$OUT/prompts.jsonl" "$OUT/replies.jsonl" "$OUT/requests.jsonl" "$SAMPLES" 16000 || exit 1
step grade "${G[@]}" python ablation_grade.py "$OUT/tasks.jsonl" "$OUT/requests.jsonl" "$OUT/records.jsonl"
step summary "${V[@]}" python3 ablation_summary.py "$OUT/replies.jsonl" "$OUT/records.jsonl" "$OUT/summary.json"
cat "$OUT/summary.log"
date
echo ABLATION_DONE
