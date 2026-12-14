"""Profile-response turns for the routing census (`skills/agora/cluster/routing_census.py`): conversations that end
with a correct Triton kernel's `profile` result, so the census can compare the experts a model uses when it answers
performance data against one-shot writing and fixing after errors.

    python skills/assay/modal/profile_turns.py --out skills/assay/assay/kernel/data/census_profile_turns.jsonl

1. The teacher (gpt-oss-120b on OpenRouter) writes Triton kernels for the census's own system primer and cards: the
   card is the task block, the decode-regime block and the Triton API reference (variant 4 without vLLM's kernel
   source, which needs the vLLM image to cut).
2. The deployed grader keeps the kernels that pass `test`, then runs `profile` on each.
3. Each kept kernel becomes one conversation: system, card, the kernel as the assistant turn, and a user turn with the
   profile exactly as the RL environment renders it (`records.model_view`) and a request to make it faster.

Needs OPENROUTER_API_KEY in the environment and the deployed `assay-kernel-grader`."""

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(REPO / "skills" / "agora" / "cluster"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from assay.kernel.prompting import card, census_constants  # noqa: E402
from assay.kernel.records import model_view  # noqa: E402
from assay.kernel.seed_tasks import TASKS as SEED_TASKS  # noqa: E402
from domain_probe import ask  # noqa: E402
from moe_tasks import build_tasks  # noqa: E402

TASK_IDS = ("gptoss-router-topk", "gptoss-swiglu-clamped", "gptoss-rmsnorm", "gptoss-softmax")
CODE_BLOCK = re.compile(r"```(?:python|py)?\n(.*?)```", re.S)
PROFILE_REQUEST = (
    "Your kernel is correct. Here is its profile on one visible shape, with the per-kernel GPU times, the memory "
    "bandwidth it reaches and Nsight Compute's metrics:\n\n{view}\n\nMake it faster. Answer with the complete file in "
    "one fenced code block."
)


def attempt(task, index: int, constants: dict, grader, model: str) -> dict | None:
    user = card(task, constants["TRITON_REFERENCE"])
    text, _ = ask(constants["SYSTEM"], user, model)
    blocks = CODE_BLOCK.findall(text)
    if not blocks:
        return None
    request = {"task_id": task.task_id, "kernel_src": blocks[-1], "language": "triton", "seed": index}
    tested = grader.grade.remote(task.to_json(), {**request, "op": "test"})
    if tested.get("status") != "pass":
        return {"task": task.task_id, "i": index, "status": tested.get("status")}
    profiled = grader.grade.remote(task.to_json(), {**request, "op": "profile"})
    return {
        "set": "kernel_profile",
        "key": f"{task.task_id}/{index}",
        "status": "pass",
        "messages": [
            {"role": "system", "content": constants["SYSTEM"]},
            {"role": "user", "content": user},
            {"role": "assistant", "content": f"```python\n{blocks[-1]}```"},
            {"role": "user", "content": PROFILE_REQUEST.format(view=model_view(profiled))},
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--samples", type=int, default=12)
    parser.add_argument("--model", default="openai/gpt-oss-120b")
    args = parser.parse_args()
    constants = census_constants()
    tasks = {t.task_id: t for t in build_tasks() + list(SEED_TASKS)}
    grader = modal.Cls.from_name("assay-kernel-grader", "Grader")()
    jobs = [(tasks[t], i) for t in TASK_IDS for i in range(args.samples)]
    kept = 0
    with ThreadPoolExecutor(8) as pool, open(args.out, "w", encoding="utf-8") as sink:
        for row in pool.map(lambda job: attempt(*job, constants, grader, args.model), jobs):
            if row is None or row.get("status") != "pass":
                sys.stdout.write(f"dropped {row}\n")
                continue
            sink.write(json.dumps({k: row[k] for k in ("set", "key", "messages")}) + "\n")
            kept += 1
            sys.stdout.write(f"kept {row['key']}\n")
    sys.stdout.write(f"{kept} profile turns written to {args.out}\n")


if __name__ == "__main__":
    main()
