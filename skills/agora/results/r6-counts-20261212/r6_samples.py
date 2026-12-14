"""One round's validation samples for researcher_max's readout: one row per sampled reply of a validation history or a
tracked training history (r6_split.py's histories.csv), with its verdict under the one protocol (r6_groups.py).

    python3 r6_samples.py <grade dir> <histories.csv> --round <n> > samples.csv

`pass` is 1 for a reply verified on the visible shapes and all three hidden seeds, 0 for one rejected or without a
kernel. A reply whose grading is unfinished or failed on the grader's side has no verdict yet, and one cut at the
token cap or refused by the environment has none at all: both are left out and counted on stderr."""

import argparse
import collections
import csv
import sys
from pathlib import Path

from r6_groups import _graded, _verdict

COLUMNS = ("round", "split", "task", "history", "failure_type", "sample", "pass")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("grades", type=Path)
    parser.add_argument("histories", type=Path)
    parser.add_argument("--round", type=int, required=True)
    args = parser.parse_args()
    with open(args.histories, encoding="utf-8") as fh:
        kept = [r for r in csv.DictReader(fh) if r["split"] == "VAL" or r["tracked"] == "1"]
    measured = {**{r["group"]: r for r in kept}, **{r["branch"]: r for r in kept}}
    with open(args.grades / "test" / "visible.csv", encoding="utf-8") as rows:
        replies = [r for r in csv.DictReader(rows) if r["group"] in measured]
    tests, _ = _graded(args.grades / "test")
    hidden, _ = _graded(args.grades / "hidden")
    writer = csv.DictWriter(sys.stdout, COLUMNS, lineterminator="\n")
    writer.writeheader()
    unsettled = collections.Counter()
    for reply in replies:
        verdict = _verdict(reply, tests, hidden)
        history = measured[reply["group"]]
        if verdict in ("unusable", "infrastructure", "incomplete"):
            unsettled[history["split"]] += 1
            continue
        writer.writerow(
            {
                "round": args.round,
                "split": history["split"],
                "task": history["task"],
                "history": history["history"],
                "failure_type": history["failure"].replace(" ", "_"),
                "sample": reply["reply"].rpartition("#")[2],
                "pass": int(verdict == "verified"),
            }
        )
    missing = set(measured) - {r["group"] for r in replies}
    sys.stderr.write(
        f"{len(replies)} replies of {len(measured) - len(missing)} measured histories; left out without a verdict: "
        f"{dict(unsettled) or 0}; histories with no reply: {len(missing)}\n"
    )


if __name__ == "__main__":
    main()
