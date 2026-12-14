"""Grades for R6's candidate replies under one protocol: each reply's own kernel (its first tool call's) on the task's
visible shapes with the grader's `test`, then, once it passes, on hidden shapes at the shared seeds 101, 102 and 103.
A kernel that fails the visible shapes is rejected without hidden grades. Requests go group by group, a reply's seeds
together, the groups of rank-varied tasks and of histories answering a wrong shape first (Astra's order), so a
grading cut short leaves whole groups graded.

A sampled reply is the one turn kernel_env_eval.py samples at a branch with --max_turns 1. The environment already
graded its call while sampling, on the same grader code: a `test` gave the visible verdict, and a failed `compile` one
too, since `test` compiles first. Every other sampled kernel is tested here (a `bench` too, whose batched-output check
`test` does not run). A ready-made group's reply (r6_candidates.py's ready.jsonl, its turn at `decision`) is always
tested here, since its episode was graded elsewhere.

    python3 r6_requests.py test <trajectories.jsonl> [--ready <ready.jsonl>] --out <dir>
    python3 r6_requests.py hidden <trajectories.jsonl> [--ready <ready.jsonl>] --visible <dir of test>/visible.csv \
        --records <test records.jsonl> --keys <test keys.txt> --out <dir>

Writes <dir>/requests.jsonl and <dir>/keys.txt (each request's reply, line for line) for
`python -m assay.kernel.grader <tasks.jsonl> <requests.jsonl>`; `test` also writes <dir>/visible.csv, every reply with
its group (a sampled row id, or `ready-<history>`), the failure its history answers, its call, the environment's
status and `visible`: pass, fail, test (to be tested here), none (a finished reply without a kernel, a valid
negative) or unusable (a reply cut at the token cap, one whose generation failed, or a call whose arguments the
environment refused: no verdict either way, Astra's rule)."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from r6_counts import _corrective_turns

HIDDEN_SEEDS = (101, 102, 103)
INFRASTRUCTURE = ("grader_error", "timeout", "incomplete")
# researcher_max counts kb-1029-split's split widths as rank coverage too.
RANK_TASKS = ("kb-1029-split",)


def _reply(key: str, group: str, episode: dict, turn: int) -> dict:
    """The reply at `turn`: its kernel ("" when none), the failure its history answers, its call and the status of the
    tool reply that answered it."""
    messages = episode["messages"]
    if messages[turn]["role"] != "assistant":
        raise SystemExit(f"{key}: message {turn} is not the reply")
    calls = messages[turn].get("tool_calls") or []
    arguments = calls[0]["function"]["arguments"] if calls else "{}"
    arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
    answer = next((m for m in messages[turn + 1 :] if calls and m.get("tool_call_id") == calls[0]["id"]), None)
    status = (json.loads(answer["content"]) if answer and answer["content"].startswith("{") else {}).get("status")
    last = not any(m["role"] == "assistant" for m in messages[turn + 1 :])
    capped = last and bool((episode.get("stats") or {}).get("length_capped"))
    refused_call = bool(answer) and (answer.get("content") or "").startswith("Error:")
    return {
        "reply": key,
        "group": group,
        "task": episode["id"].partition("@")[0].partition("+")[0],
        "failure": dict(_corrective_turns(episode)).get(turn, ""),
        "kernel": arguments.get("kernel_src", ""),
        "call": calls[0]["function"]["name"] if calls else "",
        "env_status": status or "",
        "unusable": capped or refused_call or bool(last and episode.get("generation_error")),
    }


def _sampled(path: str) -> tuple[dict, list[dict]]:
    """The meta line, and every sampled reply, keyed `<row id>#<sample index>`."""
    with open(path, encoding="utf-8") as lines:
        meta, *episodes = map(json.loads, lines)
    if str(meta.get("max_turns")) != "1":
        raise SystemExit(f"{path}: sampled with max_turns {meta.get('max_turns')}, not one turn")
    replies = [_reply(f"{e['id']}#{e['sample_index']}", e["id"], e, int(e["id"].rsplit("@", 1)[1])) for e in episodes]
    return meta, replies


def _ready(path: str) -> list[dict]:
    """Every ready-made group's reply, keyed `ready-<history>#<line>`."""
    out = []
    with open(path, encoding="utf-8") as lines:
        for number, episode in enumerate(map(json.loads, lines)):
            turn = episode["decision"]
            history = hashlib.sha256(json.dumps(episode["messages"][:turn], sort_keys=True).encode()).hexdigest()[:16]
            out.append(_reply(f"ready-{history}#{number}", f"ready-{history}", episode, turn))
    return out


def _first(reply: dict) -> bool:
    """Whether the reply's group goes first: a rank-varied task, or a history answering a wrong shape."""
    task = reply["task"]
    return "-rk-" in task or "rank" in task or task in RANK_TASKS or reply["failure"] == "wrong shape"


def _visible(reply: dict) -> str:
    """pass or fail when a `test` while sampling (or a failed `compile`) already says so, test when it does not, none
    without a kernel, unusable for a cut, failed or refused generation."""
    if reply["unusable"]:
        return "unusable"
    if not reply["kernel"]:
        return "none"
    status = reply["env_status"]
    if reply["group"].startswith("ready-") or not status or status in INFRASTRUCTURE:
        return "test"
    if reply["call"] == "test":
        return "pass" if status == "pass" else "fail"
    if reply["call"] == "compile" and status != "pass":
        return "fail"
    return "test"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("op", choices=("test", "hidden"))
    parser.add_argument("trajectories")
    parser.add_argument("--ready", help="r6_candidates.py's ready.jsonl: the ready-made groups to regrade")
    parser.add_argument("--visible", help="the test step's visible.csv, for hidden")
    parser.add_argument("--records", help="the test step's records, for hidden")
    parser.add_argument("--keys", help="the test step's keys, for hidden")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    meta, replies = _sampled(args.trajectories)
    if args.ready:
        replies += _ready(args.ready)
    if len({r["reply"] for r in replies}) != len(replies):
        raise SystemExit("two replies share a key")
    replies.sort(key=lambda r: (not _first(r), r["group"], r["reply"]))
    env = json.loads(meta["env_kwargs"]) if isinstance(meta.get("env_kwargs"), str) else meta.get("env_kwargs") or {}
    common = {"language": env.get("language", "triton"), "timing": env.get("timing", "train")}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.op == "test":
        chosen = [r for r in replies if _visible(r) == "test"]
        seeds, op = (0,), "test"
        with open(out / "visible.csv", "w", encoding="utf-8", newline="") as sink:
            writer = csv.writer(sink)
            writer.writerow(["reply", "group", "task", "failure", "first", "call", "env_status", "visible"])
            writer.writerows(
                [
                    r["reply"],
                    r["group"],
                    r["task"],
                    r["failure"],
                    int(_first(r)),
                    r["call"],
                    r["env_status"],
                    _visible(r),
                ]
                for r in replies
            )
    else:
        with open(args.visible, encoding="utf-8") as rows:
            passed = {row["reply"] for row in csv.DictReader(rows) if row["visible"] == "pass"}
        with open(args.records, encoding="utf-8") as records, open(args.keys, encoding="utf-8") as keys:
            passed |= {k.strip() for k, r in zip(keys, records, strict=True) if json.loads(r)["status"] == "pass"}
        chosen = [r for r in replies if r["reply"] in passed]
        seeds, op = HIDDEN_SEEDS, "grade"
    with (
        open(out / "requests.jsonl", "w", encoding="utf-8") as requests,
        open(out / "keys.txt", "w", encoding="utf-8") as keys,
    ):
        for r in chosen:
            for seed in seeds:
                request = {"op": op, "task_id": r["task"], "kernel_src": r["kernel"], **common, "seed": seed}
                requests.write(json.dumps({**request, "episode": r["reply"]}) + "\n")
                keys.write(r["reply"] + "\n")


if __name__ == "__main__":
    main()
