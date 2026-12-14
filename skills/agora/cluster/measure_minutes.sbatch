#!/bin/bash
# Times the manifest's one command, `compare.py measure <row>`, from an empty scratch root and an empty HF cache, in a
# checkout of the base commit and in one of our ref: what `run.minutes` asks for. The node must reach the Hub, as
# nibi's compute nodes do: the command downloads the tokenizer and builds the sample.
#   REF=<commit or branch> ROWS="<row> <row>" sbatch --export=ALL measure_minutes.sbatch
#SBATCH --job-name=halo-minutes
#SBATCH --time=01:00:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
set -uo pipefail
ROOT=$SCRATCH/halo-competition
X=$ROOT/bin/halo_exec.sh
ROWS=${ROWS:-"qwen3-4b-tokenization-cpu16"}
REF=${REF:?name the commit or branch to time}

hostname; date; lscpu | grep "Model name"; nvidia-smi --query-gpu=name --format=csv,noheader
echo "cpus this job may use: $(nproc) | load average: $(cut -d' ' -f1-3 /proc/loadavg)"
git clone --quiet "$ROOT/halo-private.git" "$SLURM_TMPDIR/head" || exit 1
head=$(git -C "$SLURM_TMPDIR/head" rev-parse --verify --quiet "origin/$REF^{commit}" \
    || git -C "$SLURM_TMPDIR/head" rev-parse --verify --quiet "$REF^{commit}") || exit 1
git -C "$SLURM_TMPDIR/head" checkout --quiet --detach "$head" || exit 1
base=$(sed -n 's/^base_commit: "\(.*\)"$/\1/p' "$SLURM_TMPDIR/head/competition/submission.yaml")
git clone --quiet "$ROOT/halo-private.git" "$SLURM_TMPDIR/base" || exit 1
git -C "$SLURM_TMPDIR/base" checkout --quiet --detach "$base" || exit 1

for row in $ROWS; do
    for side in base head; do
        # A new data root for each launch: its HF cache and the kit's scratch root both start empty.
        export HALOC_CHECKOUT=$SLURM_TMPDIR/$side HALOC_DATA=$SLURM_TMPDIR/data-$side-$row
        mkdir -p "$HALOC_DATA"
        echo "================ $row | $side $(git -C "$HALOC_CHECKOUT" log --oneline -1 | cut -c1-70) ================"
        began=$(date +%s.%N)
        "$X" python scripts/benchmarks/reference/compare.py measure "$row" --root "$HALOC_DATA/root" 2>&1 \
            | grep -v squashfuse_ll | tail -"${TAIL_LINES:-15}"
        code=${PIPESTATUS[0]}
        ended=$(date +%s.%N)
        echo "measure exit: $code | seconds from an empty root and HF cache: $(echo "$ended - $began" | bc)"
    done
done
date; echo MINUTES_DONE
