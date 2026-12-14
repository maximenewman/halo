#!/bin/bash
# Previews CPU rows at 2 repeats a side with the competition branch's relaxed_repeats.py (bin/relaxed_repeats.py), each
# ref of HEAD_REFS against BASE in turn. A preview is never a result for the manifest.
#   BASE=<commit> HEAD_REFS="<ref> ..." ROWS="<row> ..." sbatch --export=ALL preview_rows.sbatch
#SBATCH --job-name=halo-preview
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --account=rrg-tayebi
set -uo pipefail
ROOT=$SCRATCH/halo-competition
X=$ROOT/bin/halo_exec.sh
ROWS=${ROWS:-qwen3-4b-tokenization-cpu16}
OUT=$ROOT/results/$SLURM_JOB_ID
mkdir -p "$OUT" "$SLURM_TMPDIR/archive"
# Outside the checkout, on a path the container mounts at the same place.
cp "$ROOT/bin/relaxed_repeats.py" "$SLURM_TMPDIR/relaxed_repeats.py"
echo "== host =="; hostname; date; lscpu | grep -E "Model name|^CPU\(s\)"
echo "cpus this job may use: $(nproc) | load average: $(cut -d' ' -f1-3 /proc/loadavg)"
export HF_HUB_OFFLINE=1
for ref in $HEAD_REFS; do
    slug=${ref//\//-}
    REF=$SLURM_TMPDIR/reference-$slug
    mkdir -p "$REF"
    git clone --quiet "$ROOT/halo-private.git" "$SLURM_TMPDIR/measure-$slug" || exit 1
    head=$(git -C "$SLURM_TMPDIR/measure-$slug" rev-parse --verify --quiet "origin/$ref^{commit}" \
        || git -C "$SLURM_TMPDIR/measure-$slug" rev-parse --verify --quiet "$ref^{commit}") || exit 1
    git -C "$SLURM_TMPDIR/measure-$slug" checkout --quiet --detach "$head" || exit 1
    # KIT_TAR: a kit from another commit laid over the measured checkout, to see whether its checks pass.
    if [ -n "${KIT_TAR:-}" ]; then tar -C "$SLURM_TMPDIR/measure-$slug" -xf "$ROOT/bin/$KIT_TAR" || exit 1; git -C "$SLURM_TMPDIR/measure-$slug" status --short; fi
    echo "################ $ref | measured checkout: $(git -C "$SLURM_TMPDIR/measure-$slug" log --oneline -1) | base: $BASE | load average: $(cut -d' ' -f1-3 /proc/loadavg)"
    export HALOC_CHECKOUT=$SLURM_TMPDIR/measure-$slug
    cp -r "$ROOT/data/reference/data" "$REF/" || exit 1
    for row in $ROWS; do
        echo "================ $ref | $row ================"
        "$X" python "$SLURM_TMPDIR/relaxed_repeats.py" preview run "$row" --base "$BASE" --root "$REF" --out "$REF/results/$row" --repeats "${REPEATS:-2}"
        echo "preview exit code: $?"
        "$X" python scripts/benchmarks/reference/compare.py report "$REF/results/$row"
        echo "report exit code: $?"
    done
    mv "$REF/results" "$SLURM_TMPDIR/archive/$slug"
    rm -rf "$REF" "$SLURM_TMPDIR/measure-$slug"
done
tar -C "$SLURM_TMPDIR/archive" -czf "$OUT/results.tgz" --exclude='*.arrow' --exclude='prepared' --exclude='hf-datasets*' .
ls -la "$OUT"; date
echo PREVIEW_DONE
