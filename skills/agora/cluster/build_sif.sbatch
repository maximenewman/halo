#!/bin/bash
# Converts the OCI layout that fetch_image.py wrote into a SIF. The layers unpack on the node's local disk
# ($SLURM_TMPDIR): a login node's /tmp is memory-backed and capped at 16 GiB per user, and scratch has a
# file-count quota that the unpacked image would exhaust.
#SBATCH --job-name=halo-sif
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
set -euo pipefail
module load apptainer
ROOT=$SCRATCH/halo-competition
TAG=${1:-hopper-1.3.0}
SIF=$ROOT/images/halo-$TAG.sif
export APPTAINER_TMPDIR=$SLURM_TMPDIR/apptainer-tmp APPTAINER_CACHEDIR=$SLURM_TMPDIR/apptainer-cache
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
date
apptainer build --force "$SLURM_TMPDIR/halo-$TAG.sif" "oci://$ROOT/images/oci-$TAG:$TAG"
cp "$SLURM_TMPDIR/halo-$TAG.sif" "$SIF.partial"
mv "$SIF.partial" "$SIF"
ls -la "$SIF"
echo "--- the image starts and imports Halo (no GPU in this job) ---"
apptainer exec "$SIF" python -c "import sys, torch, transformers, halo; print('python', sys.version.split()[0], '| torch', torch.__version__, '| transformers', transformers.__version__, '| halo', getattr(halo, '__version__', '?'))"
echo "--- does this compute node reach the internet? ---"
curl -sS -m 15 -o /dev/null -w "huggingface.co: %{http_code}\n" https://huggingface.co || echo "huggingface.co: unreachable from this compute node"
date
echo SIF_DONE
