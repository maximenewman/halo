"""R6's groups after grading (r6_requests.py, r6_job.sh): each candidate's verdict under the one protocol, and which
groups hold both a verified and a rejected candidate.

    python3 r6_groups.py <grade dir> [--groups <out.csv>] [--validation <r6_split.py's validation.csv>]

<grade dir> holds test/visible.csv and the test and hidden steps' keys-<g>.txt and records-<g>.jsonl, a grading cut
short leaving records-<g> shorter than keys-<g>. A candidate is `verified` when it passed the visible shapes and all
three hidden seeds, `rejected` when any grade failed on the kernel's side (a failed visible test or hidden seed
settles it, whatever is left ungraded), `none` for a finished reply without a kernel, `unusable` for a reply cut at
the token cap, failed or refused by the environment (r6_requests.py), `infrastructure` when a grade failed on the
grader's side, to be rerun, and `incomplete` when a grade is missing. Those last three count in no group (Astra's
rule). A
group is mixed with at least one verified candidate and one rejected or without a kernel (a valid negative, Astra's
rule), and complete with neither of the last two.
With --validation, a group of a validation task is counted apart, never as training: its fix rate (verified of
the settled replies: verified, rejected and without a kernel) per failure the history answers."""

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

from r6_requests import HIDDEN_SEEDS, INFRASTRUCTURE

VERDICTS = ("verified", "rejected", "none", "unusable", "infrastructure", "incomplete")


def _graded(step: Path) -> tuple[dict[str, list[str]], collections.Counter]:
    """Each reply's statuses in `step`, and each reply's count of requests not yet graded."""
    statuses, left = collections.defaultdict(list), collections.Counter()
    for gpu in (0, 1):
        keys_path, records_path = step / f"keys-{gpu}.txt", step / f"records-{gpu}.jsonl"
        if not keys_path.exists():
            continue
        keys = keys_path.read_text(encoding="utf-8").split()
        records = records_path.read_text(encoding="utf-8").splitlines() if records_path.exists() else []
        for key, record in zip(keys, records, strict=False):
            statuses[key].append(json.loads(record)["status"])
        left.update(keys[len(records) :])
    return statuses, left


def _verdict(row: dict, tests: dict, hidden: dict) -> str:
    visible = row["visible"]
    if visible in ("none", "unusable"):
        return visible
    if visible == "test":
        found = tests.get(row["reply"])
        if not found:
            return "incomplete"
        if found[0] in INFRASTRUCTURE:
            return "infrastructure"
        visible = "pass" if found[0] == "pass" else "fail"
    if visible == "fail":
        return "rejected"
    seeds = hidden.get(row["reply"], [])
    if any(s != "pass" and s not in INFRASTRUCTURE for s in seeds):
        return "rejected"
    if seeds.count("pass") == len(HIDDEN_SEEDS):
        return "verified"
    return "infrastructure" if any(s in INFRASTRUCTURE for s in seeds) else "incomplete"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("grades")
    parser.add_argument("--groups", help="write one line per group here")
    parser.add_argument("--validation", help="r6_split.py's validation.csv: its tasks' groups are counted apart")
    args = parser.parse_args()
    held = set()
    if args.validation:
        with open(args.validation, encoding="utf-8") as rows:
            held = {row["task"] for row in csv.DictReader(rows)}
    root = Path(args.grades)
    with open(root / "test" / "visible.csv", encoding="utf-8") as rows:
        replies = list(csv.DictReader(rows))
    tests, tests_left = _graded(root / "test")
    hidden, hidden_left = _graded(root / "hidden")
    groups = {}
    for row in replies:
        group = groups.setdefault(
            row["group"],
            {
                "group": row["group"],
                "task": row["task"],
                "failure": row["failure"],
                "first": row["first"],
                "split": "validation" if row["task"] in held else "train",
                **dict.fromkeys(VERDICTS, 0),
            },
        )
        group[_verdict(row, tests, hidden)] += 1
    for group in groups.values():
        group["mixed"] = int(group["verified"] > 0 and group["rejected"] + group["none"] > 0)
        group["complete"] = int(group["incomplete"] == 0 and group["infrastructure"] == 0)
    if args.groups:
        with open(args.groups, "w", encoding="utf-8", newline="") as sink:
            writer = csv.DictWriter(sink, fieldnames=list(next(iter(groups.values()))))
            writer.writeheader()
            writer.writerows(groups.values())
    validation = [g for g in groups.values() if g["split"] == "validation"]
    if validation:
        fixed = collections.defaultdict(collections.Counter)
        for g in validation:
            fixed[g["failure"]].update({k: g[k] for k in VERDICTS})
        rates = ", ".join(
            f"{failure} {c['verified']}/{c['verified'] + c['rejected'] + c['none']}"
            for failure, c in sorted(fixed.items())
        )
        sys.stdout.write(
            f"validation: {len(validation)} groups over {len({g['task'] for g in validation})} tasks, verified of "
            f"settled: {rates}; groups not yet complete {sum(not g['complete'] for g in validation)}\n"
        )
    train = [g for g in groups.values() if g["split"] == "train"]
    mixed = [g for g in train if g["mixed"]]
    verdicts = collections.Counter()
    for g in train:
        verdicts.update({k: g[k] for k in VERDICTS})
    sys.stdout.write(
        f"train: {sum(r['task'] not in held for r in replies)} candidates in {len(train)} groups: {dict(verdicts)}\n"
        f"mixed groups {len(mixed)} ({sum(g['complete'] for g in mixed)} complete) over "
        f"{len({g['task'] for g in mixed})} tasks; ready-made {sum(g['group'].startswith('ready-') for g in mixed)}, "
        f"rank-varied or wrong-shape {sum(g['first'] == '1' for g in mixed)}\n"
        f"groups not yet complete {sum(not g['complete'] for g in train)}; requests not graded (both splits): "
        f"test {sum(tests_left.values())}, hidden {sum(hidden_left.values())}\n"
    )


if __name__ == "__main__":
    main()
