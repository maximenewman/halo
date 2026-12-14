"""Counts the corrective turns R6 could train on in saved episodes: every reply the model wrote right after a test,
bench or submit came back failed, judged by its own kernel's grades in the same episode.

    python3.12 r6_counts.py --held-out <tasks.jsonl> --benchmark <states.txt> --per-task <out.csv> \
        --source <name>=<trajectories.jsonl> [--source ...]

Left out: a coached arm (`+coach` in a repair id), an episode whose task card carries a hint, and every task held out
or in the frozen repair benchmark. Turns before a repair's branch index are the earlier round's and are not counted.
Every turn counts; a history (every message before the turn) counts once, in the first source that reaches it, since
restarts from one state share it. A turn's failure is what the grader reported for the result it answers: an output
of the wrong shape, wrong values, a compile error, a static-check refusal or another error."""

import argparse
import collections
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "r5-data-20261212"))
from select_episodes import INFRASTRUCTURE, _code, _kernel, _own_verdict, _passed, _source_hash  # noqa: E402

GRADED = ("test", "bench", "submit")
HINT = "Hint: the first part of a kernel"


def _result(message: dict) -> dict:
    return json.loads(message["content"]) if message["content"].startswith("{") else {}


def _failure(result: dict) -> str:
    status = result.get("status")
    if status == "wrong":
        shapes = result.get("shapes") or []
        return "wrong shape" if any("shape" in (shape.get("detail") or "") for shape in shapes) else "wrong values"
    return {"compile_error": "compile error", "refused": "refused"}.get(status, "other error")


def _start(episode_id: str) -> int:
    """The message index the model starts at: a repair's branch index, 0 for a task from the start."""
    state = episode_id.partition("+")[0]
    return int(state.rsplit("@", 1)[1]) if state.count("@") >= 2 else 0


def _corrective_turns(episode: dict) -> list[tuple[int, str]]:
    """(index, failure) of each assistant reply at or after the start that answers a failed test, bench or submit."""
    messages, start = episode["messages"], _start(episode["id"])
    names, turns, failure = {}, [], None
    for index, message in enumerate(messages):
        if message["role"] == "assistant":
            if failure and index >= start:
                turns.append((index, failure))
            failure = None
            for call in message.get("tool_calls") or []:
                names[call["id"]] = call["function"]["name"]
        elif message["role"] == "tool" and names.get(message.get("tool_call_id")) in GRADED:
            result = _result(message)
            if result.get("status") not in ("pass", None, *INFRASTRUCTURE):
                failure = _failure(result)
    return turns


def _submitted(episode: dict, turn: int) -> bool:
    """Whether the episode's graded submission is the turn's kernel, as `_code` compares them."""
    messages = episode["messages"]
    code = _code(_kernel(messages[turn]["tool_calls"][0]))
    calls = [c for m in messages[turn:] if m["role"] == "assistant" for c in m.get("tool_calls") or []]
    hashes = {_source_hash(c) for c in calls if _code(_kernel(c)) == code}
    submission = episode["info"].get("kernel_submission") or {}
    if submission.get("source_hash"):
        return submission["source_hash"] in hashes
    submits = [c for c in calls if c["function"]["name"] == "submit"]
    return bool(submits) and _code(_kernel(submits[-1])) == code


def _left_out(episode: dict, excluded: set[str]) -> bool:
    task = episode["id"].partition("@")[0].partition("+")[0]
    card = next((m["content"] for m in episode["messages"] if m["role"] == "user"), "")
    return episode["id"].partition("+")[2] == "coach" or task in excluded or HINT in json.dumps(card)


def _task_entry() -> collections.defaultdict:
    entry = collections.defaultdict(set)
    entry["counts"] = collections.Counter()
    return entry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--held-out", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--per-task", required=True, help="CSV of every task's corrective turns, all sources pooled")
    parser.add_argument("--source", action="append", required=True, help="<name>=<trajectories.jsonl>")
    args = parser.parse_args()
    with open(args.held_out, encoding="utf-8") as lines:
        excluded = {json.loads(line)["task_id"] for line in lines if line.strip()}
    with open(args.benchmark, encoding="utf-8") as lines:
        excluded |= {line.split("@")[0] for line in lines if line.strip()}

    seen, outcomes = set(), collections.defaultdict(collections.Counter)
    per_task = collections.defaultdict(_task_entry)
    for spec in args.source:
        name, _, path = spec.partition("=")
        with open(path, encoding="utf-8") as lines:
            episodes = [json.loads(line) for line in lines][1:]
        count, by_failure, tasks = collections.Counter(), collections.defaultdict(collections.Counter), set()
        for episode in episodes:
            if _left_out(episode, excluded):
                count["left out"] += 1
                continue
            count["episodes"] += 1
            task = episode["id"].partition("@")[0].partition("+")[0]
            for turn, failure in _corrective_turns(episode):
                history = hashlib.sha256(json.dumps(episode["messages"][:turn], sort_keys=True).encode()).hexdigest()
                if not episode["messages"][turn].get("tool_calls"):
                    verdict = "no call"
                else:
                    verdict = _own_verdict({**episode, "id": f"{episode['id']}@{turn}"})
                outcomes[history][verdict] += 1
                if history not in seen:
                    seen.add(history)
                    count["histories"] += 1
                    per_task[task]["counts"]["histories"] += 1
                count["turns"] += 1
                by_failure[failure]["turns"] += 1
                per_task[task]["counts"]["turns"] += 1
                per_task[task]["failures"].add(failure)
                per_task[task]["sources"].add(name)
                if verdict != "verified":
                    count[verdict] += 1
                    continue
                count["verified"] += 1
                by_failure[failure]["verified"] += 1
                per_task[task]["counts"]["verified"] += 1
                per_task[task]["fixed failures"].add(failure)
                tasks.add(task)
                if _passed(episode) and _submitted(episode, turn):
                    count["verified and submitted"] += 1
                    by_failure[failure]["verified and submitted"] += 1
                    per_task[task]["counts"]["verified and submitted"] += 1
        sys.stdout.write(
            f"{name}: {count['episodes']} episodes ({count['left out']} left out), {count['turns']} corrective turns "
            f"over {count['histories']} distinct histories; own kernel verified {count['verified']} over {len(tasks)} "
            f"tasks, {count['verified and submitted']} of them the passing episode's submitted kernel; rejected "
            f"{count['rejected']}, never graded {count['unknown']}, no tool call {count['no call']}\n"
        )
        for failure, c in sorted(by_failure.items()):
            sys.stdout.write(
                f"    after {failure}: {c['turns']} turns, {c['verified']} verified, "
                f"{c['verified and submitted']} submitted\n"
            )
    mixed = sum(1 for c in outcomes.values() if c["verified"] and c["rejected"])
    shared = sum(1 for c in outcomes.values() if c.total() > 1)
    fixed = [t for t, d in per_task.items() if d["counts"]["verified"]]
    sys.stdout.write(
        f"all: {len(outcomes)} distinct histories, {sum(1 for c in outcomes.values() if c['verified'])} with a verified "
        f"fix, over {len(fixed)} tasks; {shared} reached by more than one episode, {mixed} of them with a verified and "
        f"a rejected reply\n"
    )
    with open(args.per_task, "w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(
            [
                "task",
                "histories",
                "turns",
                "verified",
                "verified_and_submitted",
                "failures",
                "fixed_failures",
                "sources",
            ]
        )
        for task, d in sorted(per_task.items(), key=lambda item: (-item[1]["counts"]["verified"], item[0])):
            c = d["counts"]
            writer.writerow(
                [
                    task,
                    c["histories"],
                    c["turns"],
                    c["verified"],
                    c["verified and submitted"],
                    " ".join(sorted(d["failures"])),
                    " ".join(sorted(d["fixed failures"])),
                    " | ".join(sorted(d["sources"])),
                ]
            )


if __name__ == "__main__":
    main()
