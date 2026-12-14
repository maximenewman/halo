"""Generate one round of hill-climbing kernel attempts.

Round 0 (no --prev-replies): generates N samples per task from the base prompt.
Round N (with --prev-replies + --prev-grades): generates 1 revised attempt for each
  still-failing (task, sample) pair from the previous round, with grader feedback in context.

Usage:
    # Round 0
    python hill_climb_generate.py <model> tasks.jsonl out/replies/r0.jsonl out/requests/r0.jsonl
        --samples 8

    # Round 1+ (requires previous round's replies and grades)
    python hill_climb_generate.py <model> tasks.jsonl out/replies/r1.jsonl out/requests/r1.jsonl
        --prev-replies out/replies/r0.jsonl --prev-grades out/requests/r0_grades.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

CODE_BLOCK = re.compile(r"```(?:python|py)?\n(.*?)```", re.S)
# vLLM decodes gpt-oss's harmony reply as "analysis<reasoning>assistantfinal<answer>" once special tokens are dropped.
FINAL_MARKER = "assistantfinal"


def _build_messages(task: dict, engine_kernel: str) -> tuple[str, str]:
    """(system, user) for the winning context card, v4: the task, then for an MoE task its decode regime and vLLM's
    kernel, then the Triton API reference. Tasks without a regime (KernelBook) get the task and the API only."""
    from context_cards import SYSTEM, task_block, TRITON_REFERENCE  # noqa: PLC0415
    blocks = [task_block(task)]
    if "regime" in task["extra"]:
        blocks += [
            task["extra"]["regime"],
            "For reference, the Triton kernel vLLM serves bf16 MoE models with. You may borrow its techniques; your "
            f"kernel must still follow the task's interface and rules.\n\n```python\n{engine_kernel}```",
        ]
    blocks.append(TRITON_REFERENCE)
    return SYSTEM, "\n\n".join(blocks)


def _final_text(text: str) -> str | None:
    """The reply's final-channel answer, or None when it was cut off before one."""
    at = text.rfind(FINAL_MARKER)
    return text[at + len(FINAL_MARKER):] if at >= 0 else None


def _load_jsonl(path: str) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def _extract_code(text: str, finish: str) -> str | None:
    blocks = CODE_BLOCK.findall(_final_text(text) or text)
    return blocks[-1] if blocks and finish != "length" else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("tasks_path")
    ap.add_argument("replies_out")
    ap.add_argument("requests_out")
    ap.add_argument("--samples", type=int, default=8, help="Samples per task (round 0 only)")
    ap.add_argument("--max-tokens", type=int, default=28000)
    ap.add_argument("--prev-replies", default="")
    ap.add_argument("--prev-grades", default="")
    args = ap.parse_args()
    round_tag = "r0"
    if args.prev_replies:
        prev_round = re.search(r"r(\d+)$", Path(args.prev_replies).stem)
        if prev_round is None:
            ap.error(f"--prev-replies {args.prev_replies}: the file stem must end in r<round>, e.g. replies_r0")
        round_tag = f"r{int(prev_round.group(1)) + 1}"

    from vllm import LLM, SamplingParams  # noqa: PLC0415

    tasks = _load_jsonl(args.tasks_path)
    task_map = {t["task_id"]: t for t in tasks}
    is_round0 = not args.prev_replies

    from context_cards import engine_kernel_source  # noqa: PLC0415
    _engine_kernel = engine_kernel_source()

    llm = LLM(model=args.model, moe_backend="triton", gpu_memory_utilization=0.85,
              max_model_len=65536, seed=0)

    if is_round0:
        # One base conversation per task × N samples.
        convs = []
        for t in tasks:
            sys_msg, user_msg = _build_messages(t, _engine_kernel)
            for _ in range(args.samples):
                convs.append([{"role": "system", "content": sys_msg},
                               {"role": "user", "content": user_msg}])
        meta = [{"task_id": t["task_id"], "sample_idx": si}
                for t in tasks for si in range(args.samples)]
        params = SamplingParams(n=1, temperature=1.0, top_p=1.0, max_tokens=args.max_tokens)
    else:
        prev_replies = _load_jsonl(args.prev_replies)
        grades = {g["episode"]: g for g in _load_jsonl(args.prev_grades)} if args.prev_grades else {}
        convs = []
        meta = []
        for r in prev_replies:
            ep = r["episode"]
            g = grades.get(ep)
            if g and g.get("status") == "pass":
                continue  # already passing — skip
            task = task_map[r["task_id"]]
            sys_msg, user_msg = _build_messages(task, _engine_kernel)
            base_conv = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": user_msg},
            ]
            if not r.get("has_code"):
                cut = " Your reply was cut off at the token limit." if r.get("finish") == "length" else ""
                fb = [f"Your reply had no complete ```python code block holding the kernel, so nothing was graded.{cut}"]
            else:
                fb = [f"Status: {g['status']}." if g else "Status: ungraded."]
            if g:
                # The last frames and the exception line say what broke; the head is Triton internals.
                err = (g.get("error") or "").strip()[-800:]
                if err:
                    fb.append(f"Error:\n```\n{err}\n```")
                timing = g.get("timing", {})
                km = timing.get("kernel_ms")
                rm = timing.get("ref_ms")
                if km and rm:
                    fb.append(f"Timing: kernel {km:.3f} ms vs reference {rm:.3f} ms.")
                reason = (g.get("reason") or "").strip()
                if reason:
                    fb.append(f"Grader: {reason}")
            fb.append("Please revise the kernel to fix these issues.")
            # Only the answer goes back: the template renders an assistant turn as final-channel text, and the
            # reasoning would cost up to max_tokens of context per round.
            answer = _final_text(r["text"]) or "(My previous reply was cut off before its final answer.)"
            convs.append(base_conv + [
                {"role": "assistant", "content": answer},
                {"role": "user", "content": "\n".join(fb)},
            ])
            meta.append({"task_id": r["task_id"], "sample_idx": r.get("sample_idx", 0),
                          "prev_episode": ep})
        params = SamplingParams(n=1, temperature=1.0, top_p=1.0, max_tokens=args.max_tokens)

    if not convs:
        print("No conversations to generate (all tasks passed).")
        Path(args.replies_out).write_text("")
        Path(args.requests_out).write_text("")
        return

    t0 = time.time()
    outputs = llm.chat(convs, params,
                       chat_template_kwargs={"reasoning_effort": "medium"}, use_tqdm=False)
    print(f"Generated {len(convs)} in {time.time() - t0:.0f} s", flush=True)

    with open(args.replies_out, "w") as rf, open(args.requests_out, "w") as qf:
        for m, output in zip(meta, outputs):
            for ci, completion in enumerate(output.outputs):
                code = _extract_code(completion.text, completion.finish_reason)
                episode = f"{round_tag}/{m['task_id']}/{m['sample_idx']}"
                reply = {
                    "episode": episode, "task_id": m["task_id"],
                    "sample_idx": m["sample_idx"],
                    "completion_tokens": len(completion.token_ids),
                    "finish": completion.finish_reason,
                    "has_code": code is not None,
                    "text": completion.text,
                }
                if "prev_episode" in m:
                    reply["prev_episode"] = m["prev_episode"]
                rf.write(json.dumps(reply) + "\n")
                if code is not None:
                    qf.write(json.dumps({
                        "op": "bench", "task_id": m["task_id"],
                        "kernel_src": code, "language": "triton",
                        "episode": episode,
                    }) + "\n")

    print(f"Wrote {args.replies_out} and {args.requests_out}", flush=True)


if __name__ == "__main__":
    main()
