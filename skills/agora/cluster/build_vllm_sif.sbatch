#!/bin/bash
# Converts the Halo vLLM image (fetch_image.py's OCI layout) into a SIF on local disk, then records the engine
# build and the `vllm bench` options of this exact build, so the inference baseline uses flags that exist.
#SBATCH --job-name=vllm-sif
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
set -euo pipefail
module load apptainer
ROOT=$SCRATCH/halo-competition
TAG=${1:-vllm-0.32.0-1.3.0}
SIF=$ROOT/images/halo-$TAG.sif
export APPTAINER_TMPDIR=$SLURM_TMPDIR/apptainer-tmp APPTAINER_CACHEDIR=$SLURM_TMPDIR/apptainer-cache
mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
date
apptainer build --force "$SLURM_TMPDIR/halo-$TAG.sif" "oci://$ROOT/images/oci-$TAG:$TAG"
cp "$SLURM_TMPDIR/halo-$TAG.sif" "$SIF.partial"
mv "$SIF.partial" "$SIF"
ls -la "$SIF"
X="apptainer exec --cleanenv $SLURM_TMPDIR/halo-$TAG.sif"
$X python3 -c "import vllm, torch, triton; print('vllm', vllm.__version__, '| torch', torch.__version__, '| triton', triton.__version__)"
for sub in latency throughput; do
    echo "=== vllm bench $sub --help"
    $X vllm bench $sub --help 2>&1 | grep -E '^\s+--(input-len|output-len|batch-size|num-iters|num-prompts|dataset-name|random|seed|output-json|profile|moe-backend|attention-backend|enable-prefix|no-enable-prefix|gpu-memory|max-model-len|max-num-seqs|enforce-eager|disable-detokenize)' || true
done
$X vllm bench latency --help 2>&1 | grep -iE 'profil' || true
date
echo SIF_DONE
