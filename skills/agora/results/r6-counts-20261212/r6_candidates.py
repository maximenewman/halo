"""R6's sampling points: each distinct history whose corrective turn has an own-kernel verified fix (r6_counts.py's
rules), less those whose replies already hold a verified and a rejected kernel, which form a group as they stand.

    python3.12 r6_candidates.py --held-out <tasks.jsonl> --benchmark <states.txt> --tasks <tasks.jsonl> [...] \
        --source <name>=<trajectories.jsonl> [--source ...] --out <dir>

Writes <dir>/branches.jsonl, one episode line per history to sample (`id` its task, `decision` the turn's index,
`sample_index` the history's number), in the form kernel_env_eval.py's --branches reads; <dir>/ready.jsonl, the
ready-made groups' replies as source episode lines with `decision` and their own verdicts; <dir>/tasks.jsonl, every
task they need; and <dir>/candidates.csv, one line per history."""

import argparse
import collections
import csv
import hashlib
import json
import sys
from pathlib import Path

from r6_counts import _corrective_turns, _left_out, _own_verdict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--held-out", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--tasks", nargs="+", required=True, help="task files holding every source's tasks")
    parser.add_argument("--source", action="append", required=True, help="<name>=<trajectories.jsonl>")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    with open(args.held_out, encoding="utf-8") as lines:
        excluded = {json.loads(line)["task_id"] for line in lines if line.strip()}
    with open(args.benchmark, encoding="utf-8") as lines:
        excluded |= {line.split("@")[0] for line in lines if line.strip()}
    tasks = {}
    for path in args.tasks:
        with open(path, encoding="utf-8") as lines:
            tasks |= {t["task_id"]: t for t in map(json.loads, filter(str.strip, lines))}

    replies = collections.defaultdict(list)  # history -> [(source, episode, turn, failure, verdict)]
    for spec in args.source:
        name, _, path = spec.partition("=")
        with open(path, encoding="utf-8") as lines:
            episodes = [json.loads(line) for line in lines][1:]
        for episode in episodes:
            if _left_out(episode, excluded):
                continue
            for turn, failure in _corrective_turns(episode):
                messages = episode["messages"]
                history = hashlib.sha256(json.dumps(messages[:turn], sort_keys=True).encode()).hexdigest()
                verdict = (
                    _own_verdict({**episode, "id": f"{episode['id']}@{turn}"})
                    if messages[turn].get("tool_calls")
                    else "no call"
                )
                replies[history].append((name, episode, turn, failure, verdict))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    needed, rows = set(), []
    with (
        open(out / "branches.jsonl", "w", encoding="utf-8") as branches,
        open(out / "ready.jsonl", "w", encoding="utf-8") as ready,
    ):
        for number, (history, members) in enumerate(sorted(replies.items())):
            verdicts = collections.Counter(m[4] for m in members)
            if not verdicts["verified"]:
                continue
            source, episode, turn, failure, _ = members[0]
            task = episode["id"].partition("@")[0].partition("+")[0]
            if task not in tasks:
                raise SystemExit(f"{task}: no task file given holds it")
            needed.add(task)
            mixed = verdicts["verified"] > 0 and verdicts["rejected"] > 0
            rows.append(
                [
                    history[:16],
                    task,
                    source,
                    failure,
                    turn,
                    len(members),
                    verdicts["verified"],
                    verdicts["rejected"],
                    verdicts["unknown"],
                    "ready" if mixed else "sample",
                ]
            )
            if mixed:
                for name, member, member_turn, _, verdict in members:
                    ready.write(
                        json.dumps({**member, "source": name, "decision": member_turn, "verdict": verdict}) + "\n"
                    )
                continue
            line = {
                **episode,
                "id": task,
                "sample_index": number,
                "decision": turn,
                "messages": episode["messages"][:turn],
            }
            branches.write(json.dumps(line) + "\n")
    with open(out / "tasks.jsonl", "w", encoding="utf-8") as sink:
        sink.writelines(json.dumps(tasks[t]) + "\n" for t in sorted(needed))
    with open(out / "candidates.csv", "w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(
            ["history", "task", "source", "failure", "turn", "replies", "verified", "rejected", "unknown", "use"]
        )
        writer.writerows(rows)
    use = collections.Counter(r[-1] for r in rows)
    sys.stdout.write(
        f"{len(rows)} histories with a verified fix: {use['ready']} ready-made groups, {use['sample']} to sample, "
        f"over {len({r[1] for r in rows if r[-1] == 'sample'})} tasks; {len(needed)} tasks in tasks.jsonl\n"
    )


if __name__ == "__main__":
    main()
