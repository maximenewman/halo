#!/bin/bash
# Runs CPU reference rows (data-processing, tokenization) of the kit: the base commit against each of our refs in turn.
#   sbatch --export=ALL,HEAD_REFS="<commit or branch> <commit or branch>",ROWS="<row> <row>" cpu_rows.sbatch
# The kit's scratch root and the measured checkouts live on the node's local disk: a launch writes a fresh datasets
# cache each time, and scratch has a file-count quota. The results come back as one archive, one folder per ref.
# Two of these jobs on one node disturb each other. For numbers of record, give every ref to one job and hold the
# node alone: add `--exclusive --mem=0`, and `RUN_ARGS="--repeats 5"` in front of `sbatch`.
#SBATCH --job-name=halo-cpurows
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
set -uo pipefail
ROOT=$SCRATCH/halo-competition
X=$ROOT/bin/halo_exec.sh
ROWS=${ROWS:-"qwen3-4b-tokenization-cpu16 qwen3-4b-data-processing-cpu16"}
HEAD_REFS=${HEAD_REFS:-${HEAD_REF:-work}}
OUT=$ROOT/results/$SLURM_JOB_ID
mkdir -p "$OUT" "$SLURM_TMPDIR/archive"

echo "== host =="; hostname; date; lscpu | grep -E "Model name|^CPU\(s\)|Thread|NUMA node\(s\)"
echo "cpus this job may use: $(nproc) | load average: $(cut -d' ' -f1-3 /proc/loadavg) | node-local free: $(df -h "$SLURM_TMPDIR" | tail -1 | awk '{print $4}')"
# The pinned text sample and the tokenizer files were fetched on a login node: compute nodes may have no network.
export HF_HUB_OFFLINE=1

for ref in $HEAD_REFS; do
    slug=${ref//\//-}
    REF=$SLURM_TMPDIR/reference-$slug
    mkdir -p "$REF"
    git clone --quiet "$ROOT/halo-private.git" "$SLURM_TMPDIR/measure-$slug" || exit 1
    # A branch of the mirror is origin/<branch> in the clone, and a bare branch name would not check out detached.
    head=$(git -C "$SLURM_TMPDIR/measure-$slug" rev-parse --verify --quiet "origin/$ref^{commit}" \
        || git -C "$SLURM_TMPDIR/measure-$slug" rev-parse --verify --quiet "$ref^{commit}") || exit 1
    git -C "$SLURM_TMPDIR/measure-$slug" checkout --quiet --detach "$head" || exit 1
    # The base is the one the ref's own manifest names, so a ref merged onto a newer competition tip is not measured
    # against an older kit.
    base=${BASE:-$(sed -n 's/^base_commit: "\(.*\)"$/\1/p' "$SLURM_TMPDIR/measure-$slug/competition/submission.yaml")}
    echo "################ $ref | measured checkout: $(git -C "$SLURM_TMPDIR/measure-$slug" log --oneline -1) | base: $base | load average: $(cut -d' ' -f1-3 /proc/loadavg)"
    export HALOC_CHECKOUT=$SLURM_TMPDIR/measure-$slug
    cp -r "$ROOT/data/reference/data" "$REF/" || exit 1
    for row in $ROWS; do
        echo "================ $ref | $row ================"
        "$X" python scripts/benchmarks/reference/compare.py run "$row" --base "$base" --root "$REF" ${RUN_ARGS:-}
        echo "run exit code: $?"
        "$X" python scripts/benchmarks/reference/compare.py report "$REF/results/$row"
        echo "report exit code: $?"
    done
    mv "$REF/results" "$SLURM_TMPDIR/archive/$slug"
    rm -rf "$REF" "$SLURM_TMPDIR/measure-$slug"
done
tar -C "$SLURM_TMPDIR/archive" -czf "$OUT/results.tgz" --exclude='*.arrow' --exclude='prepared' --exclude='hf-datasets*' .
ls -la "$OUT"; date
echo CPUROWS_DONE
