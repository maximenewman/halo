#!/bin/bash
# Day-0 Helion check on one H100: unpack each vendored Helion tarball on local disk and run helion_probe.py in the
# Halo image against it. Writes results/<job>/<version>.json.
#SBATCH --job-name=helion-probe
#SBATCH --time=00:30:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
set -uo pipefail
ROOT=$SCRATCH/halo-competition
OUT=$ROOT/results/$SLURM_JOB_ID
WS=$SLURM_TMPDIR/ws
mkdir -p "$OUT" "$WS"
cp "$ROOT/vendor/helion_probe.py" "$WS/"
for t in "$ROOT"/vendor/helion-*.tar.gz; do tar -xzf "$t" -C "$WS"; done
cp "$ROOT/images/halo-hopper-1.3.0.sif" "$SLURM_TMPDIR/halo.sif" || exit 1
export HALOC_SIF=$SLURM_TMPDIR/halo.sif HALOC_CHECKOUT=$WS
nvidia-smi --query-gpu=name,driver_version,clocks.sm --format=csv
for d in "$WS"/v*; do
    v=$(basename "$d")
    echo "== $v"
    "$ROOT/bin/halo_exec.sh" python /workspace/helion_probe.py "/workspace/$v" > "$OUT/$v.json" 2> "$OUT/$v.err"
    echo "exit $?"; cat "$OUT/$v.json"; tail -5 "$OUT/$v.err"
done
