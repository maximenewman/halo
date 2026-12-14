#!/bin/bash
# Kernel eval in the RL tool format on Hugging Face Jobs: the run kernel_env_eval.sbatch makes on a cluster, in two
# jobs, since a job runs one image. The vLLM job (Halo's vLLM image) copies MODEL off the bucket and serves it with the
# gpt-oss RL recipe's flags behind a token-protected port; the grading job (the Hopper image, rollout_job.sh) grades on
# every GPU of its flavor, plays the episodes against that port and cancels the vLLM job when it ends. BUCKET holds the
# checkout of REF under code/<sha>, MODEL, and the run under runs/<run>: TASKS (and HINTS) in in/, the run's files in
# the root. MODEL may name several models, separated by spaces: each gets its own pair of jobs and its own run,
# runs/<run>-<model's folder name>, so models compared side by side run on the same hardware at the same time.
# MODEL=hub:<repo id> serves a Hub model as released (openai/gpt-oss-120b in MXFP4) without copying it to the bucket.
# A model written <base>+<adapter folder> is merged in its vLLM job with merge_adapter_sr.py (stochastic rounding,
# seed MERGE_SEED, 0), which prints each shard's sha256 to that job's log, and its run is named for the adapter's run.
# budget.py refuses the launch unless the credit balance covers every job billed for all of TIMEOUT. Run from a
# checkout, with HF_TOKEN exported (job.write and repo.write on the bucket's namespace):
#   BUCKET=<namespace>/<bucket> MODEL=models/<model> TASKS=<Task JSONL> REF=<branch> ARM=single SAMPLES=8 DROP_PREFIX= \
#     KEEP_REASONING=1 GRADER_FLAVOR=h200x2 skills/agora/hf/kernel_env_eval_hf.sh
# Fetch the run with `hf buckets sync hf://buckets/<bucket>/runs/<run> <dir>`.
set -euo pipefail
: "${HF_TOKEN:?export HF_TOKEN}" "${BUCKET:?}" "${MODEL:?}" "${TASKS:?}"
REF=${REF:-work}
VLLM_FLAVOR=${VLLM_FLAVOR:-h200}
GRADER_FLAVOR=${GRADER_FLAVOR:-h200}
TIMEOUT=${TIMEOUT:-3h}
VLLM_IMAGE=${VLLM_IMAGE:-public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0}
CHAT_TEMPLATE=${CHAT_TEMPLATE:-jinja-templates/gpt-oss/gpt-oss-harmony.jinja}
VLLM_MEM=${VLLM_MEM:-0.88}
source "$(dirname "$0")/stage.sh"

MODELS=($MODEL)
FLAVORS=()
for MODEL in "${MODELS[@]}"; do FLAVORS+=("$VLLM_FLAVOR" "$GRADER_FLAVOR"); done
hf_budget "${FLAVORS[@]}"
hf_stage
cp "$TASKS" "$STAGE/in/tasks.jsonl"
[ -z "${HINTS:-}" ] || cp "$HINTS" "$STAGE/in/hints.jsonl.gz"
FIRST_RUN=$RUN

for MODEL in "${MODELS[@]}"; do
    case $MODEL in
        hub:*) NAME=$(basename "$MODEL"); SOURCE=(--secrets HF_TOKEN); SERVE="${MODEL#hub:}"; PREPARE= ;;
        *+*) ADAPTER=${MODEL#*+}; NAME=$(basename "$(dirname "$ADAPTER")"); SERVE=/tmp/model
             SOURCE=(-v "hf://buckets/$BUCKET/${MODEL%%+*}:/base:ro" -v "hf://buckets/$BUCKET/$ADAPTER:/adapter:ro")
             PREPARE="python3 /code/skills/agora/cluster/merge_adapter_sr.py /base /adapter --out /tmp/model \
                 --seed ${MERGE_SEED:-0} && (cd /tmp/model && sha256sum *.safetensors) && " ;;
        *) NAME=$(basename "$MODEL"); SOURCE=(-v "hf://buckets/$BUCKET/$MODEL:/model:ro"); SERVE=/tmp/model
           PREPARE="cp -r /model /tmp/model && " ;;
    esac
    [ "${#MODELS[@]}" = 1 ] || RUN=$FIRST_RUN-$NAME
    hf_send_inputs
    V=$("${HFCLI[@]}" jobs run --detach --quiet --flavor "$VLLM_FLAVOR" --timeout "$TIMEOUT" --expose 8000 \
        --name "vllm-$RUN" -v "$CODE" "${SOURCE[@]}" "$VLLM_IMAGE" \
        bash -c "${PREPARE}exec vllm serve $SERVE --served-model-name gpt-oss-20b --host 0.0.0.0 \
        --port 8000 --moe-backend triton --max-model-len 131072 --gpu-memory-utilization $VLLM_MEM \
        --enable-auto-tool-choice --tool-parser-plugin /opt/gpt_oss_text_tool_parser.py --tool-call-parser gpt_oss_text \
        --reasoning-parser-plugin /code/docker/vllm/plugins/gpt_oss_reasoning_parser.py --reasoning-parser openai_gptoss \
        --chat-template /code/$CHAT_TEMPLATE" | tail -1)

    ENV=(-e "VLLM_URL=https://$V--8000.hf.jobs" -e "VLLM_JOB=$V")
    for name in ARM TIMING EFFORT SAMPLES MAX_TOKENS WORKERS DROP_PREFIX KEEP_REASONING HINT_FRACTION; do
        [ -z "${!name+set}" ] || ENV+=(-e "$name=${!name}")
    done
    if ! G=$("${HFCLI[@]}" jobs run --detach --quiet --flavor "$GRADER_FLAVOR" --timeout "$TIMEOUT" --name "grade-$RUN" \
            --secrets HF_TOKEN "${ENV[@]}" -v "$CODE" -v "hf://buckets/$BUCKET/runs/$RUN:/out" "$HALO_IMAGE" \
            bash /code/skills/agora/hf/rollout_job.sh | tail -1); then
        "${HFCLI[@]}" jobs cancel "$V" >/dev/null
        echo "the grading job did not start; the vLLM job is cancelled" >&2
        exit 1
    fi
    echo "run $RUN: $MODEL, vllm job $V, grading job $G, files in hf://buckets/$BUCKET/runs/$RUN"
done
