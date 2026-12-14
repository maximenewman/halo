#!/bin/bash
# Profiles the tokenization row's clock on one ref (bin/${PROBE:-head_profile.py}): loads, queued map, return path.
#   REF=<ref> sbatch --export=ALL head_profile.sbatch
#SBATCH --job-name=halo-headprofile
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --account=rrg-tayebi
set -uo pipefail
ROOT=$SCRATCH/halo-competition
X=$ROOT/bin/halo_exec.sh
SAMPLE=$(ls "$ROOT"/data/reference/data/samples/*.parquet | head -1)
cp "$SAMPLE" "$SLURM_TMPDIR/sample.parquet"
cp "$ROOT/bin/${PROBE:-head_profile.py}" "$SLURM_TMPDIR/${PROBE:-head_profile.py}"
export HF_HUB_OFFLINE=1
hostname; date; lscpu | grep "Model name"; echo "load average: $(cut -d' ' -f1-3 /proc/loadavg)"
git clone --quiet "$ROOT/halo-private.git" "$SLURM_TMPDIR/src" || exit 1
git -C "$SLURM_TMPDIR/src" checkout --quiet --detach "${REF:-origin/x/opt-hf/queue-map}" || exit 1
export HALOC_CHECKOUT=$SLURM_TMPDIR/src
dir=$(ls -d "$ROOT"/data/hf/hub/${MODEL:-models--Qwen--Qwen3-4B-Instruct-2507}/snapshots/*/ | head -1)
echo "ref $(git -C "$HALOC_CHECKOUT" log --oneline -1) | tokenizer $dir"
"$X" python "$SLURM_TMPDIR/${PROBE:-head_profile.py}" "$SLURM_TMPDIR/sample.parquet" "$dir" 16 ${ROUNDS:-3} 2>&1 | grep --line-buffered -E "^\[|cpus pinned|Traceback|Error|^  File|PROFILE_DONE|^ +[0-9]"
date
