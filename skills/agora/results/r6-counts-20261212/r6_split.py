"""R6's fixed validation split (researcher_max's design, Astra's freeze): whole tasks of the candidate pool set aside
from every training round, picked by a rule that reads nothing but the task ids and the pool:

- tasks go in sha256(task id) order, and a task holding more than MAX_HISTORIES histories is passed over, so no one
  task fills the set and the pool's largest tasks stay in training;
- tasks join until the set holds at least MIN_HISTORIES histories over at least MIN_TASKS tasks, then only tasks
  with a wrong-shape history join, until it holds MIN_WRONG_SHAPE of those.

TRACKED training histories are measured beside them each round, for memorization: sampled ones in the order of their
keys, one a task.

The validation histories are sampled fresh from each round's weights, so a ready-made group of the set becomes a
history to sample and its old replies leave the pool. candidates.csv keys a history by its messages before masking,
so its lines are matched to the masked files by order, as r6_candidates.py writes them (a sampled history's branch
line, or a ready-made group's replies in a run), each checked on its task and turn:

    python3.12 r6_split.py <r6_candidates.py's dir> --out <dir>

writes <dir>/branches.jsonl (every history to sample: the training ones, then the validation ones that were ready-made,
numbered from READY_NUMBER), <dir>/ready.jsonl (the training histories' ready-made replies), <dir>/tasks.jsonl (as
given), <dir>/validation.csv (one line per validation history: its key, task, failure and the branch id that
samples it), <dir>/histories.csv (every history: its split, VAL or TRAIN; whether it is tracked; `prior_wrong`,
the assistant turns before its cut whose test, bench or submit came back wrong, the failure it answers included;
`group`, the group its replies are graded under in the first round; and `branch`, its group in a later round, where
every history is sampled from the round's own weights) and <dir>/branches-all.jsonl (those later rounds' branches:
the first round's, then the training histories that were ready-made, numbered from RESAMPLE_NUMBER)."""

import argparse
import collections
import csv
import gzip
import hashlib
import json
import shutil
import sys
from pathlib import Path

from r6_counts import GRADED, _result

MAX_HISTORIES = 3
MIN_HISTORIES = 16
MIN_TASKS = 8
MIN_WRONG_SHAPE = 4
READY_NUMBER = 1000
RESAMPLE_NUMBER = 1100
TRACKED = 16


def _lines(path: Path) -> list[dict]:
    gz = path.with_name(path.name + ".gz")
    with gzip.open(gz, "rt") if gz.exists() else open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _task(line: dict) -> str:
    return line["id"].partition("@")[0].partition("+")[0]


def _align(candidates: list[dict], branches: list[dict], ready: list[dict]) -> dict[str, list[dict]]:
    """Each candidate history's lines: its branch line, or its ready-made replies."""
    out, b, r = {}, iter(branches), iter(ready)
    for row in candidates:
        lines = [next(b)] if row["use"] == "sample" else [next(r) for _ in range(int(row["replies"]))]
        for line in lines:
            if _task(line) != row["task"] or line["decision"] != int(row["turn"]):
                raise SystemExit(f"{row['history']}: line {line['id']}@{line['decision']} is out of step")
        out[row["history"]] = lines
    if next(b, None) is not None or next(r, None) is not None:
        raise SystemExit("the files hold lines no candidate accounts for")
    return out


def _prior_wrong(messages: list[dict]) -> int:
    turns, owner = set(), {}
    for index, message in enumerate(messages):
        for call in message.get("tool_calls") or []:
            owner[call["id"]] = (index, call["function"]["name"])
        if message["role"] == "tool" and message.get("tool_call_id") in owner:
            turn, name = owner[message["tool_call_id"]]
            if name in GRADED and _result(message).get("status") == "wrong":
                turns.add(turn)
    return len(turns)


def _tracked(candidates: list[dict], held: set[str]) -> set[str]:
    picked, tasks = set(), set()
    for row in sorted(candidates, key=lambda r: r["history"]):
        if row["task"] in held or row["use"] != "sample" or row["task"] in tasks:
            continue
        picked.add(row["history"])
        tasks.add(row["task"])
        if len(picked) == TRACKED:
            return picked
    raise SystemExit(f"only {len(picked)} tasks hold a sampled training history, of {TRACKED} to track")


def _pick(candidates: list[dict]) -> list[str]:
    by_task = collections.defaultdict(list)
    for row in candidates:
        by_task[row["task"]].append(row)
    picked, histories, wrong_shape = [], 0, 0
    for task in sorted(by_task, key=lambda t: hashlib.sha256(t.encode()).hexdigest()):
        rows = by_task[task]
        shape = sum(r["failure"] == "wrong shape" for r in rows)
        if len(rows) > MAX_HISTORIES:
            continue
        if histories >= MIN_HISTORIES and len(picked) >= MIN_TASKS:
            if wrong_shape >= MIN_WRONG_SHAPE:
                break
            if not shape:
                continue
        picked.append(task)
        histories += len(rows)
        wrong_shape += shape
    return picked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("pool", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with open(args.pool / "candidates.csv", encoding="utf-8") as fh:
        candidates = list(csv.DictReader(fh))
    held = set(_pick(candidates))
    validation = {r["history"]: r for r in candidates if r["task"] in held}

    branches = _lines(args.pool / "branches.jsonl")
    ready = _lines(args.pool / "ready.jsonl")
    lines = _align(candidates, branches, ready)
    sampled = {key: lines[key][0] for key in validation if validation[key]["use"] == "sample"}
    added, resampled, kept = {}, {}, []
    for row in candidates:
        key = row["history"]
        if row["use"] != "ready":
            continue
        if key not in validation:
            kept.extend(lines[key])
        first = lines[key][0]
        into, number = (added, READY_NUMBER) if key in validation else (resampled, RESAMPLE_NUMBER)
        into[key] = {
            **{k: v for k, v in first.items() if k not in ("source", "verdict")},
            "id": row["task"],
            "sample_index": number + len(into),
            "messages": first["messages"][: first["decision"]],
        }

    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / "branches.jsonl", "w", encoding="utf-8") as sink:
        sink.writelines(json.dumps(b) + "\n" for b in [*branches, *added.values()])
    with open(args.out / "branches-all.jsonl", "w", encoding="utf-8") as sink:
        sink.writelines(json.dumps(b) + "\n" for b in [*branches, *added.values(), *resampled.values()])
    with open(args.out / "ready.jsonl", "w", encoding="utf-8") as sink:
        sink.writelines(json.dumps(r) + "\n" for r in kept)
    shutil.copy(args.pool / "tasks.jsonl", args.out / "tasks.jsonl")
    with open(args.out / "validation.csv", "w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(["history", "task", "failure", "was", "branch"])
        for key, row in sorted(validation.items(), key=lambda kv: (kv[1]["task"], kv[0])):
            line = sampled.get(key) or added[key]
            writer.writerow([key, row["task"], row["failure"], row["use"], f"{line['id']}@{line['sample_index']}"])
    tracked = _tracked(candidates, held)
    with open(args.out / "histories.csv", "w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(["history", "task", "failure", "was", "split", "tracked", "prior_wrong", "group", "branch"])
        for row in candidates:
            key = row["history"]
            first = sampled.get(key) or added.get(key) or lines[key][0]
            if row["use"] == "sample" or key in added:
                group = f"{first['id']}@{first['sample_index']}@{first['decision']}"
            else:
                prefix = json.dumps(first["messages"][: first["decision"]], sort_keys=True).encode()
                group = f"ready-{hashlib.sha256(prefix).hexdigest()[:16]}"
            later = resampled.get(key)
            branch = f"{later['id']}@{later['sample_index']}@{later['decision']}" if later else group
            writer.writerow(
                [
                    key,
                    row["task"],
                    row["failure"],
                    row["use"],
                    "VAL" if key in validation else "TRAIN",
                    int(key in tracked),
                    _prior_wrong(first["messages"][: first["decision"]]),
                    group,
                    branch,
                ]
            )
    failures = collections.Counter(r["failure"] for r in validation.values())
    sys.stdout.write(
        f"validation: {len(held)} tasks, {len(validation)} histories ({dict(failures)}), {len(added)} of them "
        f"ready-made groups now sampled; to sample {len(branches) + len(added)} histories, {len(kept)} ready-made "
        f"replies kept of {len(ready)}\n"
    )


if __name__ == "__main__":
    main()
