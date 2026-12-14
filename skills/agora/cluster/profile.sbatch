#!/bin/bash
# Times each step of the tokenize stage in one process (bin/profile_tokenize.py), per tokenizer directory.
#   sbatch --export=ALL,MODELS="<hub cache dir name> ...",PROFILE_ROWS=4000 profile.sbatch
#SBATCH --job-name=halo-profile
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
set -uo pipefail
ROOT=$SCRATCH/halo-competition
X=$ROOT/bin/halo_exec.sh
SAMPLE=$(ls "$ROOT"/data/reference/data/samples/*.parquet | head -1)
cp "$SAMPLE" "$SLURM_TMPDIR/sample.parquet"
cp "$ROOT/bin/profile_tokenize.py" "$SLURM_TMPDIR/profile_tokenize.py"
export HF_HUB_OFFLINE=1
hostname; date; lscpu | grep "Model name"
for model in ${MODELS:-models--Qwen--Qwen3-4B-Instruct-2507}; do
    dir=$(ls -d "$ROOT"/data/hf/hub/"$model"/snapshots/*/ | head -1)
    echo "================ $model ================"
    "$X" python "$SLURM_TMPDIR/profile_tokenize.py" "$SLURM_TMPDIR/sample.parquet" "$dir" "${PROFILE_ROWS:-4000}" 2>&1 | grep -v "squashfuse_ll"
done
date; echo PROFILE_DONE
