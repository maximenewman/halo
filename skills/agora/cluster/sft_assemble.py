"""SFT rows for gpt-oss-20b from Lane A's teacher episodes (`teacher_rows.py`'s episodes.jsonl), for Halo's SFT under
gpt-oss-harmony.jinja with `tools_field: tools`.

    python sft_assemble.py --episodes run1/episodes.jsonl [run2/episodes.jsonl ...] \\
        --held-out tasks.jsonl [more Task JSONL ...] --out rows.jsonl

An episode is kept when teacher_rows kept it (its final kernel passed on hidden shapes at its --min-speedup), its task
is not held out, and it is an episode KernelEnvironment would have run to the same end:
- every assistant reply called a tool: a reply without one drew the loop's nudge, which no served turn sees;
- the teacher called `submit` itself, once: the loop grades the best passing kernel of an episode that never submitted,
  while the environment scores that episode 0;
- it stayed inside the environment's budgets for `bench` and `profile`, which refuse the call past them.
Held out: any task id in the --held-out Task JSONL files, any task id matching --exclude-pattern (the clamped
SwiGLU the trial evaluates, under whatever name another source gives the op), and any generated task the generator's
gates drop as they stand at assembly (`generated_ops.DROPPED`), whenever its episodes ran.

Each tool turn becomes one harmony call per assistant message followed by that call's own result: harmony writes one
call per message, so two calls in one reply become two turns. The loop's "tool calls left" note, which the environment
never sends, is left out. A kept episode gives one row per assistant turn, ending on that turn, the way RL's
KernelEnvironment (carry_reasoning false) prompts it: earlier turns show their calls, visible text and results, not
their reasoning, and the row's last turn carries its reasoning as the analysis the template renders from a call turn's
`content`. A turn whose kernel did not compile or was refused by the static checks stays in later rows as context,
with its error, but is no row's target: the student learns the fix that follows an error, not the call that caused it. Train each row's last turn only: `train_on_completions_only: true`, `train_on_last_assistant_only: true`,
`assistant_message_template: "<|start|>assistant"`, under which the analysis and the call train as one span.

A row carries the tool schema the episode recorded in `tools`, else the teacher loop's, and the episode's reasoning
effort in `reasoning_effort`, for the SFT config's `reasoning_effort_field: reasoning_effort` to render as harmony's
`Reasoning:` line. An episode from before teacher_rows recorded its effort gets null, which renders the template's
default, medium, the level those episodes ran at."""

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "assay"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "assay" / "modal"))

from assay.kernel.generated_ops import DROPPED  # noqa: E402
from teacher_loop import build_tools  # noqa: E402

CALLS_LEFT_NOTE = re.compile(r"\d+ tool calls left: submit now\.")
FAILED = ("compile_error", "refused")  # a target turn's call result statuses that keep it out of the rows


def _status(result: str) -> str | None:
    try:
        return json.loads(result).get("status")
    except (json.JSONDecodeError, AttributeError):
        return None


def _harmony_turns(messages: list[dict]) -> tuple[list[dict], dict[int, str], set[int]] | None:
    """The episode's messages in harmony's one-call-per-turn form, each assistant turn's `content` its visible text, each
    assistant turn's reasoning by its index, and the indices of the turns whose call failed (`FAILED`); ``None`` when a
    reply called no tool."""
    results = {m["tool_call_id"]: m["content"] for m in messages if m["role"] == "tool"}
    out, reasoning, failed = [], {}, set()
    for message in messages:
        role = message["role"]
        if role == "user" and CALLS_LEFT_NOTE.fullmatch(message["content"].strip()):
            continue
        if role in ("system", "user"):
            out.append({"role": role, "content": message["content"]})
        elif role == "assistant":
            calls = message.get("tool_calls") or []
            if not calls:
                return None
            for i, call in enumerate(calls):
                if i == 0:
                    reasoning[len(out)] = (message.get("reasoning") or "").strip()
                turn = {"role": "assistant", "content": (message.get("content") or "").strip() if i == 0 else "",
                        "tool_calls": [{"type": "function", "function": {"name": call["function"]["name"],
                                                                         "arguments": call["function"]["arguments"]}}]}
                if _status(results[call["id"]]) in FAILED:
                    failed.add(len(out))
                out += [turn, {"role": "tool", "content": results[call["id"]]}]
    return out, reasoning, failed


def _turn_rows(turns: list[dict], reasoning: dict[int, str], failed: set[int]) -> list[tuple[int, list[dict]]]:
    """One conversation per assistant turn whose call did not fail, ending on it, with the turn's number in the episode:
    its reasoning joins its visible text as the analysis, and every earlier turn keeps its visible text only."""
    rows = []
    for number, k in enumerate(k for k, turn in enumerate(turns) if turn["role"] == "assistant"):
        if k not in failed:
            analysis = "\n\n".join(t for t in (reasoning.get(k, ""), turns[k]["content"]) if t)
            rows.append((number, turns[:k] + [{**turns[k], "content": analysis}]))
    return rows


def _off_environment(records: list[dict], budgets: dict[str, int]) -> str | None:
    """Why KernelEnvironment would not have run this episode to the same end, ``None`` when it would have."""
    calls = collections.Counter(r["tool"] for r in records)
    submits = [r for r in records if r["tool"] == "submit"]
    if len(submits) != 1 or "record_id" not in submits[0]["record"]:
        return "no single graded submit call"
    for tool, cap in budgets.items():
        if calls[tool] > cap:
            return f"over the {tool} budget of {cap}"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", nargs="+", required=True)
    parser.add_argument("--held-out", nargs="+", required=True, help="Task JSONL files whose task ids stay out")
    parser.add_argument("--exclude-pattern", default=r"swiglu", help="regex on task ids, case ignored")
    parser.add_argument("--bench-budget", type=int, default=3, help="KernelEnvironment's bench_budget")
    parser.add_argument("--profile-budget", type=int, default=2, help="KernelEnvironment's profile_budget")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    ids = {task["task_id"] for path in args.held_out for task in map(json.loads, open(path, encoding="utf-8"))}
    pattern = re.compile(args.exclude_pattern, re.IGNORECASE)
    budgets = {"bench": args.bench_budget, "profile": args.profile_budget}
    teacher_tools = build_tools("triton")
    counts = collections.Counter()
    excluded = collections.Counter()
    with open(args.out, "w", encoding="utf-8") as sink:
        for path in args.episodes:
            for episode in map(json.loads, open(path, encoding="utf-8")):
                task = episode["task_id"]
                counts["episodes"] += 1
                if not episode["kept"]:
                    counts["not kept by teacher_rows"] += 1
                    continue
                if task in ids or task in DROPPED or pattern.search(task):
                    excluded[task] += 1
                    continue
                reason = _off_environment(episode["records"], budgets)
                if reason:
                    counts[reason] += 1
                    continue
                harmony = _harmony_turns(episode["messages"])
                if harmony is None:
                    counts["a reply called no tool"] += 1
                    continue
                tools = episode.get("tools") or teacher_tools
                counts["episodes kept"] += 1
                counts[f"episodes at effort {episode.get('effort') or 'unrecorded (medium)'}"] += 1
                counts["assistant turns"] += sum(t["role"] == "assistant" for t in harmony[0])
                counts["turns kept as context only"] += len(harmony[2])
                for turn, messages in _turn_rows(*harmony):
                    sink.write(json.dumps({"messages": messages, "tools": tools,
                                           "reasoning_effort": episode.get("effort"), "task_id": task,
                                           "episode": counts["episodes"], "turn": turn,
                                           "speedup": episode["speedup"]}) + "\n")
                    counts["rows"] += 1
                    counts["rows whose turn has no analysis"] += not messages[-1]["content"]
    for key, value in counts.items():
        print(f"{key:32s} {value}")
    for task, value in sorted(excluded.items()):
        print(f"held out: {task} ({value} episodes)")


if __name__ == "__main__":
    main()
