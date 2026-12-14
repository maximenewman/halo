#!/bin/bash
# Times the offset-free batch call at several BPE cache sizes in one process (bin/cache_probe.py), per tokenizer
# directory, and for the first one the loads of a launch.
#   sbatch --export=ALL,MODELS="<hub cache dir name> ...",PROBE_ROWS=6250 cache_probe.sbatch
#SBATCH --job-name=halo-cacheprobe
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
set -uo pipefail
ROOT=$SCRATCH/halo-competition
X=$ROOT/bin/halo_exec.sh
SAMPLE=$(ls "$ROOT"/data/reference/data/samples/*.parquet | head -1)
cp "$SAMPLE" "$SLURM_TMPDIR/sample.parquet"
cp "$ROOT/bin/cache_probe.py" "$SLURM_TMPDIR/cache_probe.py"
export HF_HUB_OFFLINE=1
hostname; date; lscpu | grep "Model name"
loads=loads
for model in ${MODELS:-models--Qwen--Qwen3-4B-Instruct-2507}; do
    dir=$(ls -d "$ROOT"/data/hf/hub/"$model"/snapshots/*/ | head -1)
    echo "================ $model ================"
    "$X" python "$SLURM_TMPDIR/cache_probe.py" "$SLURM_TMPDIR/sample.parquet" "$dir" "${PROBE_ROWS:-6250}" $loads 2>&1 | grep -v "squashfuse_ll"
    loads=
done
date; echo CACHEPROBE_DONE
