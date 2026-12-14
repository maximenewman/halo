#!/bin/bash
# Runs GPU reference rows of the kit: the base commit against one commit of ours. The defaults fit one H100.
#   HEAD_REF=<commit or branch> ROWS="<row>" RUN_ARGS="--points 4096x1,4096xmax" sbatch --gpus-per-node=h100:<n> --export=ALL gpu_rows.sbatch
# The data build and the first model load download from the Hub, so this runs as written on nibi only: rorqual's
# compute nodes have no network, and need the model and the dataset fetched on a login node first.
#SBATCH --job-name=halo-gpurows
#SBATCH --time=02:00:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
set -uo pipefail
ROOT=$SCRATCH/halo-competition
X=$ROOT/bin/halo_exec.sh
ROWS=${ROWS:-"qwen3-4b-sft-1gpu"}
HEAD_REF=${HEAD_REF:-work}
REF=$SLURM_TMPDIR/reference
OUT=$ROOT/results/$SLURM_JOB_ID
mkdir -p "$REF" "$OUT"

echo "== host =="; hostname; date
nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu --format=csv,noheader
echo "cpus this job may use: $(nproc) | load average: $(cut -d' ' -f1-3 /proc/loadavg) | node-local free: $(df -h "$SLURM_TMPDIR" | tail -1 | awk '{print $4}')"

git clone --quiet "$ROOT/halo-private.git" "$SLURM_TMPDIR/measure" || exit 1
# A branch of the mirror is origin/<branch> in the clone, and a bare branch name would not check out detached.
head=$(git -C "$SLURM_TMPDIR/measure" rev-parse --verify --quiet "origin/$HEAD_REF^{commit}" \
    || git -C "$SLURM_TMPDIR/measure" rev-parse --verify --quiet "$HEAD_REF^{commit}") || exit 1
git -C "$SLURM_TMPDIR/measure" checkout --quiet --detach "$head" || exit 1
base=${BASE:-$(sed -n 's/^base_commit: "\(.*\)"$/\1/p' "$SLURM_TMPDIR/measure/competition/submission.yaml")}
echo "measured checkout: $(git -C "$SLURM_TMPDIR/measure" log --oneline -1) | base: $base"
export HALOC_CHECKOUT=$SLURM_TMPDIR/measure

for row in $ROWS; do
    echo "================ $row ================"
    "$X" python scripts/benchmarks/reference/compare.py run "$row" --base "$base" --root "$REF" ${RUN_ARGS:-}
    echo "run exit code: $?"
    "$X" python scripts/benchmarks/reference/compare.py report "$REF/results/$row"
    echo "report exit code: $?"
done
tar -C "$REF" -czf "$OUT/results.tgz" --exclude='*.arrow' --exclude='*.safetensors' --exclude='checkpoint-*' \
    --exclude='halo' --exclude='canonical.jsonl' results
ls -la "$OUT"; date
echo GPUROWS_DONE
