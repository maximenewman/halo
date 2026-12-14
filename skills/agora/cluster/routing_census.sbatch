#!/bin/bash
# Routing census on gpt-oss-20b: which experts each MoE layer picks on one-shot kernel replies, kernel fixes written
# after grader feedback, speedups written after a profile, general code and prose. Reads the context ablation's cards,
# replies and grader records (results/$ABLATION_JOB) and the profile-response conversations ($PROFILE_TURNS, a copy of
# skills/assay/assay/kernel/data/census_profile_turns.jsonl); writes counts and a summary to results/<job>/.
#SBATCH --job-name=routing-census
#SBATCH --time=01:30:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
set -uo pipefail
module load apptainer
ROOT=$SCRATCH/halo-competition
OUT=$ROOT/results/$SLURM_JOB_ID
SRC=$ROOT/results/${ABLATION_JOB:-28717491}
WS=$SLURM_TMPDIR/ws
SAMPLES=${SAMPLES:-4}
PROFILE_TURNS=${PROFILE_TURNS:-$ROOT/data/census_profile_turns.jsonl}
mkdir -p "$OUT" "$WS" "$SLURM_TMPDIR/ht" "$SLURM_TMPDIR/triton"
SNAP=$(ls -d "$ROOT"/data/hf/hub/models--openai--gpt-oss-20b/snapshots/* | head -1)
cp "$ROOT"/bin/{routing_census.py,census_summary.py} "$WS/"
cp "$ROOT/images/halo-vllm-0.32.0-1.3.0.sif" "$SLURM_TMPDIR/vllm.sif" || exit 1
{ date; hostname; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; echo "snapshot $SNAP"
  echo "source $SRC samples $SAMPLES profile turns $PROFILE_TURNS"; sha256sum "$PROFILE_TURNS"; sha256sum "$SLURM_TMPDIR/vllm.sif"; } > "$OUT/env.txt" 2>&1
cat "$OUT/env.txt"
V=(apptainer exec --nv --cleanenv --bind "$ROOT:$ROOT" --bind "$SLURM_TMPDIR:$SLURM_TMPDIR" --pwd "$WS"
   --env "TMPDIR=$SLURM_TMPDIR/ht" --env "TRITON_CACHE_DIR=$SLURM_TMPDIR/triton" --env HF_HUB_OFFLINE=1
   --env "HF_HOME=$ROOT/data/hf" --env VLLM_ENABLE_V1_MULTIPROCESSING=0 --env VLLM_ENFORCE_STRICT_TOOL_CALLING=0
   "$SLURM_TMPDIR/vllm.sif")
echo "=== census $(date +%T)"
"${V[@]}" python3 routing_census.py "$SNAP" "$SRC/prompts.jsonl" "$SRC/replies.jsonl" "$SRC/records.jsonl" \
  "$OUT/counts.json" "$SAMPLES" "$PROFILE_TURNS" > "$OUT/census.log" 2>&1
echo "exit $? $(date +%T)"; grep -E "hooked|phase|skip|Error|error" "$OUT/census.log" | tail -n 15
"${V[@]}" python3 census_summary.py "$OUT/counts.json" "$OUT/summary.json" | tee "$OUT/summary.txt"
date
echo CENSUS_DONE
