#!/bin/bash
# Runs ruff and pytest in the Halo image on a clone of one ref of the bare mirror, kept on the node's local disk.
#   sbatch --export=ALL,REF=x/opt-hf/<slug>,TARGETS="tests/cpu/conventions tests/cpu/data" run_tests.sbatch
# Run the same targets on the base ref too: a test that fails on both sides is the cluster's, not the change's.
# All of tests/cpu does not end in the 90 minutes below: give it one job per few directories, or a longer --time.
#SBATCH --job-name=halo-tests
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
set -uo pipefail
ROOT=$SCRATCH/halo-competition
X=$ROOT/bin/halo_exec.sh
REF=${REF:-work}
git clone -q --branch "$REF" "$ROOT/halo-private.git" "$SLURM_TMPDIR/checkout"
export HALOC_CHECKOUT=$SLURM_TMPDIR/checkout
# Offline unless the caller says otherwise: a compute node may resolve the Hub's name and then drop the connection,
# and every test that asks the Hub first waits out a connect timeout.
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
hostname; date; git -C "$HALOC_CHECKOUT" log --oneline -1
echo "== ruff check =="
"$X" ruff check . 2>&1 | grep -v squashfuse_ll | tail -15
echo "ruff check exit: ${PIPESTATUS[0]}"
echo "== ruff format --check =="
"$X" ruff format --check . 2>&1 | grep -v squashfuse_ll | tail -5
echo "ruff format exit: ${PIPESTATUS[0]}"
echo "== pytest -m cpu ${TARGETS:-tests/cpu/conventions} =="
workers=$("$X" python -c "import xdist; print('-n ${SLURM_CPUS_PER_TASK:-8}')" 2>/dev/null | tail -1)
# The whole output goes to the log as it comes: a run the time limit ends still shows how far it got.
"$X" python -m pytest -m cpu -q $workers -p no:cacheprovider ${TARGETS:-tests/cpu/conventions} 2>&1 | grep -v --line-buffered squashfuse_ll
echo "pytest exit: ${PIPESTATUS[0]}"
date; echo TESTS_DONE
