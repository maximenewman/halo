#!/bin/bash
# Hill-climbing trial on base gpt-oss-20b: one-shot (A0) against rounds of grader feedback (A1) at equal grader
# calls, on the 4 gpt-oss MoE tasks plus KernelBook's L1 val tasks (internal probe set, never training data).
# A1's round 0 is A0's samples. ROUNDS (default 3): grader calls per sample. SAMPLES (default 8): samples per
# task. MAX_TOKENS (default 28000): reply budget. KB_TASKS: the KernelBook task JSONL (empty: MoE tasks only).
#   sbatch --account=<rrg-account> hill_climb_trial.sbatch
# Results: $SCRATCH/halo-competition/results/<SLURM_JOB_ID>/{a0,a1}/ and trial_summary.log
#SBATCH --job-name=hc-trial
#SBATCH --time=04:00:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
set -uo pipefail
module load apptainer

ROOT=$SCRATCH/halo-competition
OUT=$ROOT/results/$SLURM_JOB_ID
WS=$SLURM_TMPDIR/ws
ROUNDS=${ROUNDS:-3}
SAMPLES=${SAMPLES:-8}
MAX_TOKENS=${MAX_TOKENS:-28000}
KB_TASKS=${KB_TASKS-$ROOT/data/kernelbook_tasks.jsonl}

mkdir -p "$OUT"/{a0,a1} "$WS" "$SLURM_TMPDIR/ht" "$SLURM_TMPDIR/triton"

SNAP=$(ls -d "$ROOT"/data/hf/hub/models--openai--gpt-oss-20b/snapshots/* | head -1)
cp "$ROOT"/bin/{moe_tasks.py,ablation_grade.py,hill_climb_generate.py,hill_climb_summary.py,context_cards.py} "$WS/" || exit 1
cp -r "$ROOT/bin/assay" "$WS/assay_root"
cp "$ROOT/images/halo-vllm-0.32.0-1.3.0.sif" "$SLURM_TMPDIR/vllm.sif" || exit 1
cp "$ROOT/images/halo-hopper-1.3.0.sif" "$SLURM_TMPDIR/halo.sif" || exit 1

{ date; hostname; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
  echo "snapshot $SNAP"; echo "rounds $ROUNDS  samples $SAMPLES  max_tokens $MAX_TOKENS  kb_tasks ${KB_TASKS:-none}"
  sha256sum "$SLURM_TMPDIR/vllm.sif" "$SLURM_TMPDIR/halo.sif"; } > "$OUT/env.txt" 2>&1
cat "$OUT/env.txt"

COMMON=(--nv --cleanenv --bind "$ROOT:$ROOT" --bind "$SLURM_TMPDIR:$SLURM_TMPDIR" --pwd "$WS"
        --env "TMPDIR=$SLURM_TMPDIR/ht" --env "TRITON_CACHE_DIR=$SLURM_TMPDIR/triton")
V=(apptainer exec "${COMMON[@]}" --env HF_HUB_OFFLINE=1 --env TRANSFORMERS_OFFLINE=1
   --env "HF_HOME=$ROOT/data/hf" --env VLLM_USE_V2_MODEL_RUNNER=1
   --env VLLM_ENFORCE_STRICT_TOOL_CALLING=0 --env "PYTHONPATH=$WS/assay_root" "$SLURM_TMPDIR/vllm.sif")
G=(apptainer exec "${COMMON[@]}" --env "PYTHONPATH=$WS/assay_root:$SLURM_TMPDIR/pylib" "$SLURM_TMPDIR/halo.sif")

step() { local name=$1; shift; echo "=== $name $(date +%T)"; "$@" > "$OUT/$name.log" 2>&1; local rc=$?; echo "exit $rc $(date +%T)"; tail -n 8 "$OUT/$name.log"; return $rc; }

step versions "${G[@]}" bash -c \
  "pip install -q --no-deps --target $SLURM_TMPDIR/pylib $ROOT/wheels/*.whl 2>&1 | tail -4 && \
   python -c \"import importlib.metadata as md, torch, triton, helion; print('grader image: torch', torch.__version__, 'triton', triton.__version__, 'helion', md.version('helion'))\"" || exit 1

step tasks "${V[@]}" python3 moe_tasks.py "$OUT/tasks.jsonl" || exit 1
if [ -n "$KB_TASKS" ]; then
    "${V[@]}" python3 -c 'import json, sys
for line in open(sys.argv[1]):
    t = json.loads(line)
    if t["split"] == "val" and t["family"] == "kernelbook-l1":
        print(json.dumps(t))' "$KB_TASKS" >> "$OUT/tasks.jsonl" || exit 1
fi
echo "tasks: $(wc -l < "$OUT/tasks.jsonl")"

# ── A0: one-shot ──────────────────────────────────────────────────────────────
echo "=== A0: one-shot $(date +%T) ==="
step a0_gen "${V[@]}" python3 hill_climb_generate.py "$SNAP" "$OUT/tasks.jsonl" \
    "$OUT/a0/replies_r0.jsonl" "$OUT/a0/requests_r0.jsonl" --samples "$SAMPLES" --max-tokens "$MAX_TOKENS" || exit 1
step a0_grade "${G[@]}" python3 ablation_grade.py "$OUT/tasks.jsonl" \
    "$OUT/a0/requests_r0.jsonl" "$OUT/a0/grades_r0.jsonl"

# ── A1: multi-round with feedback ─────────────────────────────────────────────
echo "=== A1: hill-climb (rounds=$ROUNDS) $(date +%T) ==="
cp "$OUT"/a0/{replies,requests,grades}_r0.jsonl "$OUT/a1/" || exit 1

for rnd in $(seq 1 $((ROUNDS - 1))); do
    prev=$((rnd - 1))
    step "a1_gen_r${rnd}" "${V[@]}" python3 hill_climb_generate.py "$SNAP" "$OUT/tasks.jsonl" \
        "$OUT/a1/replies_r${rnd}.jsonl" "$OUT/a1/requests_r${rnd}.jsonl" \
        --prev-replies "$OUT/a1/replies_r${prev}.jsonl" \
        --prev-grades  "$OUT/a1/grades_r${prev}.jsonl" --max-tokens "$MAX_TOKENS" || break
    step "a1_grade_r${rnd}" "${G[@]}" python3 ablation_grade.py "$OUT/tasks.jsonl" \
        "$OUT/a1/requests_r${rnd}.jsonl" "$OUT/a1/grades_r${rnd}.jsonl"
done

# ── Summary ───────────────────────────────────────────────────────────────────
"${V[@]}" python3 hill_climb_summary.py "$OUT" --rounds "$ROUNDS" | tee "$OUT/trial_summary.log"
date
echo TRIAL_DONE
