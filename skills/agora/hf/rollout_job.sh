#!/bin/bash
# The grading half of a kernel eval on Hugging Face Jobs, started by kernel_env_eval_hf.sh in the Halo Hopper image:
# a grader on every GPU of the job, and kernel_env_eval.py playing the episodes against the vLLM job behind its
# token-protected port (VLLM_URL). /code holds the checkout and /out the run's bucket folder, whose in/ holds the
# inputs; the run's files are copied to /out every ten minutes and at the end, when this job cancels the vLLM job.
set -uo pipefail
: "${VLLM_URL:?}" "${VLLM_JOB:?}" "${HF_TOKEN:?}"
ARM=${ARM:-timing}
TIMING=${TIMING:-train}
EFFORT=${EFFORT:-medium}
SAMPLES=${SAMPLES:-2}
MAX_TOKENS=${MAX_TOKENS:-30000}
WORKERS=${WORKERS:-16}
DROP_PREFIX=${DROP_PREFIX-kb-}
KEEP_REASONING=${KEEP_REASONING:-0}
HINT_FRACTION=${HINT_FRACTION:-0.5}
OUT=/tmp/out
WORK=/tmp/eval
mkdir -p "$OUT" "$WORK"
rm -rf /tmp/ws && cp -a /code /tmp/ws && cd /tmp/ws || exit 1
# The proxy takes the token as the API key, which eval_env.py reads from VLLM_API_KEY, off the command line.
export PYTHONPATH=/tmp/ws WANDB_MODE=disabled VLLM_API_KEY=$HF_TOKEN

save() { cp -r "$OUT/." /out/; }
vllm_stage() { python -c "import os; from huggingface_hub import inspect_job; print(inspect_job(job_id=os.environ['VLLM_JOB']).status.stage)"; }
(while sleep 600; do save; done) &
saver=$!
graders=()
trap 'kill ${graders[*]} $saver 2>/dev/null; save; python -c "import os; from huggingface_hub import cancel_job; cancel_job(job_id=os.environ[\"VLLM_JOB\"])"' EXIT

{ date; hostname; echo "code $(cat /code/.source-ref) vllm job $VLLM_JOB"
  echo "arm $ARM timing $TIMING effort $EFFORT samples $SAMPLES max_tokens $MAX_TOKENS workers $WORKERS" \
       "drop_prefix '$DROP_PREFIX' keep_reasoning $KEEP_REASONING hint_fraction $HINT_FRACTION"
  ls /out/in
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv; } | tee "$OUT/env.txt"

cp /out/in/tasks.jsonl "$WORK/tasks.jsonl" || exit 1
HINT_ARGS=()
if [ -f /out/in/hints.jsonl.gz ]; then
    cp /out/in/hints.jsonl.gz "$WORK/" || exit 1
    HINT_ARGS=(--hints "$WORK/hints.jsonl.gz" --hint-fraction "$HINT_FRACTION")
fi
python skills/agora/cluster/kernel_env_eval.py rows "$WORK/tasks.jsonl" "$WORK/rows.jsonl" --arm "$ARM" \
    --drop-prefix "$DROP_PREFIX" "${HINT_ARGS[@]}" | tee "$OUT/rows.log" || exit 1
cp "$WORK/rows.jsonl.system.txt" "$OUT/system.txt"

# No vLLM shares this job: the graders split all but four cores, which the driver keeps.
mapfile -t GPUS < <(nvidia-smi --query-gpu=index --format=csv,noheader)
mapfile -t BLOCKS < <(python3 -c "import os, sys; c = sorted(os.sched_getaffinity(0))[4:]; n = int(sys.argv[1])
for i in range(n): print(','.join(map(str, c[i * len(c) // n:(i + 1) * len(c) // n])))" "${#GPUS[@]}")
URLS=(); PORTS=()
for i in "${!GPUS[@]}"; do
    port=$((8765 + i)); log=$OUT/grader.log; [ "$i" = 0 ] || log=$OUT/grader-$i.log
    (cd skills/assay && CUDA_VISIBLE_DEVICES=${GPUS[$i]} exec python -m assay.kernel.server --port $port --cpus "${BLOCKS[$i]}") \
        > "$log" 2>&1 &
    graders+=($!); PORTS+=("$port"); URLS+=(--grader-url "http://127.0.0.1:$port")
done

# The vLLM job pulls its image and copies the model off the bucket first, so its port can take a while to answer.
up=0
for n in $(seq 1 720); do
    up=1
    for port in "${PORTS[@]}"; do curl -sf "http://127.0.0.1:$port/health" >/dev/null || up=0; done
    curl -sf -H "Authorization: Bearer $HF_TOKEN" "$VLLM_URL/health" >/dev/null || up=0
    [ "$up" = 1 ] && break
    for pid in "${graders[@]}"; do
        kill -0 "$pid" 2>/dev/null || { echo "a grader died"; tail -30 "$OUT"/grader*.log; exit 1; }
    done
    if [ $((n % 60)) = 0 ]; then
        stage=$(vllm_stage); echo "waiting on the vLLM job ($stage) $(date +%T)"
        case "$stage" in RUNNING|SCHEDULING|PENDING) ;; *) echo "the vLLM job is $stage"; exit 1;; esac
    fi
    sleep 5
done
[ "$up" = 1 ] || { echo "the servers did not answer within an hour"; exit 1; }
echo "servers up $(date +%T)"

python skills/agora/cluster/kernel_env_eval.py run "$WORK/rows.jsonl" --arm "$ARM" --timing "$TIMING" \
    --effort "$EFFORT" --carry none "${URLS[@]}" $([ "$KEEP_REASONING" = 1 ] && echo --keep-reasoning) \
    -- --base_url "$VLLM_URL/v1" --model gpt-oss-20b --num_examples 0 \
    --num_samples "$SAMPLES" --temperature 1.0 --top_p 1.0 --max_tokens "$MAX_TOKENS" --max_workers "$WORKERS" \
    --request_timeout 3600 --output_path "$OUT/results.json" --save_trajectories "$OUT/trajectories.jsonl" \
    > "$OUT/eval.log" 2>&1
echo "eval exit $? $(date +%T)"
tail -12 "$OUT/eval.log"
python skills/agora/cluster/kernel_env_eval.py summary "$OUT/trajectories.jsonl" | tee "$OUT/summary.txt"
echo KERNEL_ENV_EVAL_DONE
