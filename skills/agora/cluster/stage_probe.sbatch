#!/bin/bash
# Runs the tokenize stage and its candidate variants at the kit's scale (bin/stage_probe.py), on 16 map workers.
#   sbatch --export=ALL,MODELS="<hub cache dir name> ...",ONLY=today:arrow,REFS="<ref> <ref>",ROUNDS=2 stage_probe.sbatch
# REFS are refs of the mirror, each cloned to the node's local disk and probed in turn, ROUNDS times over. `today` is
# then each ref's own stage, and the digest every line prints says whether two refs wrote the same ids.
#SBATCH --job-name=halo-stageprobe
#SBATCH --time=00:50:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
set -uo pipefail
ROOT=$SCRATCH/halo-competition
X=$ROOT/bin/halo_exec.sh
SAMPLE=$(ls "$ROOT"/data/reference/data/samples/*.parquet | head -1)
cp "$SAMPLE" "$SLURM_TMPDIR/sample.parquet"
cp "$ROOT/bin/stage_probe.py" "$SLURM_TMPDIR/stage_probe.py"
export HF_HUB_OFFLINE=1
# TIMING=1: every worker logs its batches, and each run prints when the workers started and finished.
if [ -n "${TIMING:-}" ]; then export HALO_PROBE_TIMING_DIR=$SLURM_TMPDIR/timing; mkdir -p "$HALO_PROBE_TIMING_DIR"; fi
hostname; date; lscpu | grep "Model name"
for ref in ${REFS:-work}; do
    git clone --quiet "$ROOT/halo-private.git" "$SLURM_TMPDIR/src-${ref//\//-}" || exit 1
    git -C "$SLURM_TMPDIR/src-${ref//\//-}" checkout --quiet --detach "origin/$ref" || exit 1
done
for round in $(seq "${ROUNDS:-1}"); do
    for ref in ${REFS:-work}; do
        export HALOC_CHECKOUT=$SLURM_TMPDIR/src-${ref//\//-}
        for model in ${MODELS:-models--Qwen--Qwen3-4B-Instruct-2507}; do
            dir=$(ls -d "$ROOT"/data/hf/hub/"$model"/snapshots/*/ | head -1)
            echo "================ round $round | $ref $(git -C "$HALOC_CHECKOUT" log --format=%h -1) | $model ================"
            "$X" python "$SLURM_TMPDIR/stage_probe.py" "$SLURM_TMPDIR/sample.parquet" "$dir" "${SLURM_CPUS_PER_TASK:-16}" ${ONLY:-} 2>&1 \
                | grep --line-buffered -v "squashfuse_ll\|^\[INFO\|^  \"\|^{\|^}\|Offline mode\|full_attention\|^  \]\|^  }\|rope_\|^    \""
        done
    done
done
date; echo PROBE_DONE_ALL
