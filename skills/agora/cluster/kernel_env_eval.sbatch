#!/bin/bash
# Kernel eval in the RL tool format on two H100s: vLLM serves MODEL on GPU 0 with the gpt-oss RL recipe's flags
# (triton MoE, the text tool parser, the harmony reasoning parser, the harmony template), the local grader serves
# GPU 1, and Halo's eval_env.py plays KernelEnvironment episodes between them (kernel_env_eval.py). Tasks with a
# grader_image name it: GRADER_IMAGE=vllm starts the grader in the vLLM 0.32 image instead, as the Modal
# assay-kernel-grader-vllm app runs it, so TASKS should hold tasks of one grader image.
# On one H100 (--gpus-per-node=h100:1 GRADER_GPU=0 VLLM_MEM=0.6, with the MXFP4 snapshot as MODEL_DIR so the KV cache
# fits) the grader shares the GPU with generation: a check of the path, whose timings are not numbers to report.
#   TASKS=<Task JSONL> SAMPLES=2 ARM=timing sbatch --account=rrg-tayebi_gpu --export=ALL kernel_env_eval.sbatch
# CARRY="none last all" runs one eval per setting of the earlier turns' reasoning sent back (kernel_env_eval.py --carry),
# in carry-<setting>/; a carrying run needs CHAT_TEMPLATE=/workspace/skills/agora/cluster/gpt-oss-harmony-carry.jinja,
# since the stock harmony template renders no reasoning on a tool-call turn.
# RL rollouts: GRADER_GPUS="1 2 3" starts one grader per listed GPU (ask for that many more GPUs), DROP_PREFIX="" keeps
# KernelBook tasks, KEEP_REASONING=1 saves the reply's reasoning, which grpo_rows.py needs, and HINTS=<kernels.jsonl.gz>
# puts the first HINT_FRACTION of a passing kernel in the card of each task the file holds (HINT_MODE=wrapper: the
# whole kernel with every @triton.jit body cut):
#   TASKS=<training tasks> ARM=single SAMPLES=8 DROP_PREFIX= KEEP_REASONING=1 GRADER_GPUS="1 2 3" WORKERS=32 \
#     sbatch --gpus-per-node=h100:4 --cpus-per-task=32 --time=08:00:00 --account=rrg-tayebi_gpu --export=ALL ...
# In-episode hints (assay.kernel.hints): HINT_SELF and HINT_TEACHER name {task_id, kernel_src} files, the round's own
# passing kernels and a teacher's; either turns on the policy, with error cues unless HINT_CUES=false and the wrapper
# hint after HINT_ESCALATE failures (3). Unset, as in every held-out eval, no hint is given.
# Branches of a multi-turn run: BRANCHES=<its trajectories.jsonl> makes each passing test or bench the model answered
# with another turn a row (PER_EPISODE of them per episode, earliest first; BRANCH_AT=fail takes the failed compile,
# test or bench calls before any test passed instead; TASKS still supplies the tasks), and every
# sample plays that prefix to its end with the same 12-turn budget:
#   TASKS=<tasks> BRANCHES=<trajectories> ARM=timing SAMPLES=8 DROP_PREFIX= KEEP_REASONING=1 sbatch ...
# COACH=<coach.jsonl> keeps the branches its lines name, one row per arm, the coach arm carrying the diagnosis.
# FALLBACK=1 grades an episode that ends without a submit on its last kernel that passed test (--fallback-submit).
# PROGRESS=1 appends a line to progress.tsv beside the trajectories as each episode ends (--progress), which are
# saved only at the end, so a running job's finished episodes and histories can be counted.
# SCHEDULE=<seed_schedule.py write output> builds one row per task and attempt, each sampled from its own seed and
# graded on hidden shapes drawn from its own, the same for every model given that schedule; run it with SAMPLES=1.
# VLLM_GPU picks the server's GPU (0), as GRADER_GPUS picks the graders'.
# Off Slurm, on a Docker host such as a Brev instance, run it with bash and set what Slurm and Apptainer would:
#   SCRATCH=<disk> SLURM_JOB_ID=<run name> SLURM_TMPDIR=<local dir> HALOC_EXEC=<checkout>/skills/agora/cluster/halo_exec_docker.sh \
#     VSIF=public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 TASKS=... bash kernel_env_eval.sbatch
#SBATCH --job-name=kernel-env-eval
#SBATCH --time=01:30:00
#SBATCH --gpus-per-node=h100:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
set -uo pipefail
ROOT=$SCRATCH/halo-competition
X=${HALOC_EXEC:-$ROOT/bin/halo_exec.sh}
VSIF=${VSIF:-$ROOT/images/halo-vllm-0.32.0-1.3.0.sif}
[ -n "${HALOC_EXEC:-}" ] || module load apptainer
REF=${REF:-work}
MODEL_DIR=${MODEL_DIR:-$ROOT/data/models/gpt-oss-20b-bf16-halo}
TASKS=${TASKS:-$ROOT/results/28780657/tasks.jsonl}
ARM=${ARM:-timing}
TIMING=${TIMING:-train}
EFFORT=${EFFORT:-medium}
SAMPLES=${SAMPLES:-2}
MAX_TOKENS=${MAX_TOKENS:-30000}
WORKERS=${WORKERS:-16}
GRADER_GPU=${GRADER_GPU:-1}
GRADER_GPUS=${GRADER_GPUS:-$GRADER_GPU}
DROP_PREFIX=${DROP_PREFIX-kb-}
KEEP_REASONING=${KEEP_REASONING:-0}
FALLBACK=${FALLBACK:-0}
HINTS=${HINTS:-}
HINT_FRACTION=${HINT_FRACTION:-0.5}
HINT_MODE=${HINT_MODE:-body}
HINT_SELF=${HINT_SELF:-}
HINT_TEACHER=${HINT_TEACHER:-}
BRANCHES=${BRANCHES:-}
PER_EPISODE=${PER_EPISODE:-2}
BRANCH_AT=${BRANCH_AT:-pass}
COACH=${COACH:-}
GRADER_IMAGE=${GRADER_IMAGE:-}
SCHEDULE=${SCHEDULE:-}
VLLM_GPU=${VLLM_GPU:-0}
VLLM_MEM=${VLLM_MEM:-0.88}
CARRY=${CARRY:-none}
CHAT_TEMPLATE=${CHAT_TEMPLATE:-/workspace/jinja-templates/gpt-oss/gpt-oss-harmony.jinja}
OUT=$ROOT/results/$SLURM_JOB_ID
WORK=$SLURM_TMPDIR/eval
mkdir -p "$OUT" "$WORK" "$SLURM_TMPDIR/ht"
git clone --quiet --no-checkout "$ROOT/halo-private.git" "$SLURM_TMPDIR/checkout" || exit 1
git -C "$SLURM_TMPDIR/checkout" checkout --quiet "$REF" || exit 1  # a branch or a commit
export HALOC_CHECKOUT=$SLURM_TMPDIR/checkout
export HF_HUB_OFFLINE=1 WANDB_MODE=disabled
{ date; hostname; git -C "$HALOC_CHECKOUT" log --oneline -1
  echo "carry $CARRY template $CHAT_TEMPLATE model $MODEL_DIR tasks $TASKS grader image ${GRADER_IMAGE:-halo} arm $ARM timing $TIMING effort $EFFORT samples $SAMPLES max_tokens $MAX_TOKENS"
  echo "workers $WORKERS grader gpus $GRADER_GPUS drop_prefix '$DROP_PREFIX' keep_reasoning $KEEP_REASONING" \
       "fallback $FALLBACK" \
       "hints ${HINTS:-none} hint_fraction $HINT_FRACTION hint_mode $HINT_MODE" \
       "hint_self ${HINT_SELF:-none} hint_teacher ${HINT_TEACHER:-none} branches ${BRANCHES:-none} per_episode $PER_EPISODE at $BRANCH_AT coach ${COACH:-none}"
  echo "schedule ${SCHEDULE:-none} vllm gpu $VLLM_GPU"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; } | tee "$OUT/env.txt"

cp -rL "$MODEL_DIR" "$WORK/model" || exit 1  # -L: a Hub snapshot holds links
cp "$TASKS" "$WORK/tasks.jsonl" || exit 1  # the container sees the job's disk, not results/
HINT_ARGS=()
if [ -n "$HINTS" ]; then cp "$HINTS" "$WORK/$(basename "$HINTS")" || exit 1; HINT_ARGS=(--hints "$WORK/$(basename "$HINTS")" --hint-fraction "$HINT_FRACTION" --hint-mode "$HINT_MODE"); fi
if [ -n "$BRANCHES" ]; then cp "$BRANCHES" "$WORK/branches.jsonl" || exit 1; HINT_ARGS+=(--branches "$WORK/branches.jsonl" --per-episode "$PER_EPISODE" --at "$BRANCH_AT"); fi
if [ -n "$COACH" ]; then cp "$COACH" "$WORK/coach.jsonl" || exit 1; HINT_ARGS+=(--coach "$WORK/coach.jsonl"); fi
if [ -n "$SCHEDULE" ]; then cp "$SCHEDULE" "$WORK/schedule.tsv" && cp "$SCHEDULE" "$OUT/schedule.tsv" || exit 1; HINT_ARGS+=(--schedule "$WORK/schedule.tsv"); fi
"$X" python skills/agora/cluster/kernel_env_eval.py rows "$WORK/tasks.jsonl" "$WORK/rows.jsonl" --arm "$ARM" \
    --drop-prefix "$DROP_PREFIX" "${HINT_ARGS[@]}" | tee "$OUT/rows.log" || exit 1
cp "$WORK/rows.jsonl" "$OUT/rows.jsonl"
cp "$WORK/rows.jsonl.system.txt" "$OUT/system.txt"
POLICY_ARGS=()
if [ -n "$HINT_SELF$HINT_TEACHER" ]; then  # the files go to the job's disk, which the container sees
    policy="{\"cues\": ${HINT_CUES:-true}, \"escalate_after\": ${HINT_ESCALATE:-3}"
    if [ -n "$HINT_SELF" ]; then
        cp "$HINT_SELF" "$WORK/self-$(basename "$HINT_SELF")" || exit 1
        policy+=", \"self\": \"$WORK/self-$(basename "$HINT_SELF")\""
    fi
    if [ -n "$HINT_TEACHER" ]; then
        cp "$HINT_TEACHER" "$WORK/teacher-$(basename "$HINT_TEACHER")" || exit 1
        policy+=", \"teacher\": \"$WORK/teacher-$(basename "$HINT_TEACHER")\""
    fi
    POLICY_ARGS=(--hint-policy "$policy}")
    echo "hint policy $policy}" | tee -a "$OUT/env.txt"
fi

# Ports from the job's ID, so two of these jobs on one node do not collide: vLLM on VLLM_PORT, the graders above it.
VLLM_PORT=$((20000 + $(printf %s "$SLURM_JOB_ID" | cksum | cut -d' ' -f1) % 2000 * 16))
# The graders share the second half of the cores Slurm gave the job, apart from vLLM and the driver: one block each.
read -ra GPUS <<< "$GRADER_GPUS"
mapfile -t BLOCKS < <(python3 -c "import os, sys; c = sorted(os.sched_getaffinity(0)); c = c[len(c) // 2:]; n = int(sys.argv[1])
for i in range(n): print(','.join(map(str, c[i * len(c) // n:(i + 1) * len(c) // n])))" "${#GPUS[@]}")
graders=(); URLS=(); PORTS=()
for i in "${!GPUS[@]}"; do
    port=$((VLLM_PORT + 1 + i)); log=$OUT/grader.log; [ "$i" = 0 ] || log=$OUT/grader-$i.log
    if [ "$GRADER_IMAGE" = vllm ]; then
        # The Modal vLLM grader's environment: its workers import vLLM's MoE kernels before they time anything.
        CUDA_VISIBLE_DEVICES=${GPUS[$i]} HALOC_SIF=$VSIF "$X" bash -c "cd skills/assay && VLLM_ENABLE_V1_MULTIPROCESSING=0 \
            ASSAY_WORKER_PREIMPORT=vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe,vllm.model_executor.layers.fused_moe.oracle.mxfp4 \
            exec python3 -m assay.kernel.server --port $port --cpus ${BLOCKS[$i]}" > "$log" 2>&1 &
    else
        CUDA_VISIBLE_DEVICES=${GPUS[$i]} "$X" bash -c "cd skills/assay && exec python -m assay.kernel.server --port $port --cpus ${BLOCKS[$i]}" \
            > "$log" 2>&1 &
    fi
    graders+=($!); PORTS+=("$port"); URLS+=(--grader-url "${GRADER_IMAGE:+$GRADER_IMAGE=}http://127.0.0.1:$port")
done
CUDA_VISIBLE_DEVICES=$VLLM_GPU HALOC_SIF=$VSIF "$X" vllm serve "$WORK/model" --served-model-name gpt-oss-20b --port $VLLM_PORT \
    --moe-backend triton --max-model-len 131072 --gpu-memory-utilization $VLLM_MEM \
    --enable-auto-tool-choice --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
    --reasoning-parser-plugin /workspace/docker/vllm/plugins/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
    --chat-template "$CHAT_TEMPLATE" > "$OUT/vllm.log" 2>&1 &
server=$!
trap 'kill ${graders[*]} $server 2>/dev/null' EXIT

for _ in $(seq 1 180); do
    up=1; for port in "${PORTS[@]}" $VLLM_PORT; do curl -sf "http://127.0.0.1:$port/health" >/dev/null || up=0; done
    [ "$up" = 1 ] && break
    for pid in "${graders[@]}" $server; do
        kill -0 "$pid" 2>/dev/null || { echo "a server died"; tail -30 "$OUT"/vllm.log "$OUT"/grader*.log; exit 1; }
    done
    sleep 5
done
echo "servers up $(date +%T) on port $VLLM_PORT"

for carry in $CARRY; do  # one eval per carried-reasoning setting, on the same server
    R=$OUT; [ "$CARRY" = none ] || R=$OUT/carry-$carry
    mkdir -p "$R"
    PROGRESS_ARGS=(); [ "${PROGRESS:-0}" = 1 ] && PROGRESS_ARGS=(--progress "$R/progress.tsv")
    "$X" python skills/agora/cluster/kernel_env_eval.py run "$WORK/rows.jsonl" --arm "$ARM" --timing "$TIMING" \
        --effort "$EFFORT" --carry "$carry" "${URLS[@]}" $([ "$KEEP_REASONING" = 1 ] && echo --keep-reasoning) \
        $([ "$FALLBACK" = 1 ] && echo --fallback-submit) \
        "${POLICY_ARGS[@]}" "${PROGRESS_ARGS[@]}" \
        -- --base_url http://127.0.0.1:$VLLM_PORT/v1 --api_key unused --model gpt-oss-20b --num_examples 0 \
        --num_samples "$SAMPLES" --temperature 1.0 --top_p 1.0 --max_tokens "$MAX_TOKENS" --max_workers "$WORKERS" \
        --request_timeout 3600 --output_path "$R/results.json" --save_trajectories "$R/trajectories.jsonl" \
        > "$R/eval.log" 2>&1
    echo "eval carry=$carry exit $? $(date +%T)"
    tail -12 "$R/eval.log"
    "$X" python skills/agora/cluster/kernel_env_eval.py summary "$R/trajectories.jsonl" | tee "$R/summary.txt"
done
echo KERNEL_ENV_EVAL_DONE
