#!/bin/bash
# Grades REQUESTS against TASKS with assay's grader (python -m assay.kernel.grader) in the Halo image on one H100, a
# request at a time, from a clone of REF; records.jsonl, grader.log and env.txt land in results/<job>/. The drill
# tasks' controls (assay.kernel.drill_tasks) are graded this way:
#   REF=<commit> TASKS=<tasks.jsonl> REQUESTS=<requests.jsonl> sbatch --account=<gpu account> grade_requests.sbatch
#SBATCH --job-name=grade-requests
#SBATCH --time=01:00:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
set -uo pipefail
module load apptainer
ROOT=$SCRATCH/halo-competition
X=$ROOT/bin/halo_exec.sh
REF=${REF:-work}
OUT=$ROOT/results/$SLURM_JOB_ID
WORK=$SLURM_TMPDIR/grade
mkdir -p "$OUT" "$WORK"
git clone --quiet --no-checkout "$ROOT/halo-private.git" "$SLURM_TMPDIR/checkout" || exit 1
git -C "$SLURM_TMPDIR/checkout" checkout --quiet "$REF" || exit 1  # a branch or a commit
export HALOC_CHECKOUT=$SLURM_TMPDIR/checkout
cp "$TASKS" "$WORK/tasks.jsonl" || exit 1  # the container sees the job's disk, not results/
cp "$REQUESTS" "$WORK/requests.jsonl" || exit 1
{ date; hostname; git -C "$HALOC_CHECKOUT" log --oneline -1; echo "tasks $TASKS requests $REQUESTS"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; } | tee "$OUT/env.txt"
"$X" bash -c "cd skills/assay && python -m assay.kernel.grader $WORK/tasks.jsonl $WORK/requests.jsonl" \
    > "$OUT/records.jsonl" 2> "$OUT/grader.log"
status=$?
tail -5 "$OUT/grader.log"
exit $status
