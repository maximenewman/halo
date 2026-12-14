"""researcher_max's round audit, run on each round's groups.csv right after its rows are built. Integrity, which
exits 1: every training group (`train`, or `train with correction` in the hard stream) mixed, and no training group
on a held-out task, a validation task or a validation twin. It also counts the training groups holding a coached
correction and the hard-stream histories that train. The list is built complete from its sources (every held-out
task, every VAL history's task, their twins, and the three Astra named, whose task files may be gone) and an empty
source is refused. Diagnostics, which only warn (Astra): fewer than 20 tasks, or one task above 15% of the
completions. Prints AUDIT PASS, AUDIT PASS WITH WARNINGS or AUDIT FAIL:

    python3 r6_audit.py <groups.csv> --held-out <held-out tasks.jsonl> --histories <histories.csv> \
        --tasks <tasks.jsonl ...>"""

import argparse
import collections
import csv
import json
import sys

from r6_rows import validation_twins

NAMED_TWINS = {"gen-entropy-floa", "gen-biased-softmax-floa", "gen-cummax-floa"}


def _blocked(args: argparse.Namespace) -> tuple[set[str], str]:
    with open(args.held_out, encoding="utf-8") as fh:
        held_out = {json.loads(line)["task_id"] for line in fh if line.strip()}
    with open(args.histories, encoding="utf-8") as fh:
        validation = {r["task"] for r in csv.DictReader(fh) if r["split"] == "VAL"}
    if not held_out or not validation:
        raise SystemExit(f"an empty exclusion source: {len(held_out)} held-out tasks, {len(validation)} validation")
    twins = (validation_twins(args.tasks, validation) - validation) | NAMED_TWINS
    note = f"blocked: {len(held_out)} held-out, {len(validation)} validation, {len(twins)} twins {sorted(twins)}"
    return held_out | validation | twins, note


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest")
    parser.add_argument("--held-out", required=True)
    parser.add_argument("--histories", required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    args = parser.parse_args()
    blocked, note = _blocked(args)
    with open(args.manifest, encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["status"].startswith("train")]
    fail, warn, tasks, failures, completions, hard = [], [], collections.Counter(), collections.Counter(), 0, 0
    for row in rows:
        passes = int(row["verified"])
        n = passes + int(row["rejected"]) + int(row["none"])
        completions += n
        tasks[row["task"]] += n
        failures[row["failure"]] += 1
        if not 0 < passes < n:
            fail.append(f"not mixed {row['group']} {passes} {n}")
        if row["task"] in blocked:
            fail.append(f"blocked task in train {row['group']}")
        hard += int(row["prior_wrong"] or 0) >= 3
    coached = sum(r.get("coached") == "1" for r in rows)
    stream = sorted(r["group"] for r in rows if r.get("split") == "COACH")
    top, top_n = tasks.most_common(1)[0] if tasks else ("-", 0)
    if len(tasks) < 20:
        warn.append(f"fewer than 20 tasks: {len(tasks)}")
    if top_n > 0.15 * completions:
        warn.append(f"one task above 15% of completions: {top}")
    verdict = "AUDIT FAIL" if fail else "AUDIT PASS WITH WARNINGS" if warn else "AUDIT PASS"
    sys.stdout.write(
        "\n".join(
            [
                note,
                f"train groups {len(rows)} completions {completions} tasks {len(tasks)} prior_wrong>=3 groups {hard}",
                f"coached corrections in {coached} of {len(rows)} training groups "
                f"({100 * coached / max(len(rows), 1):.1f}%); hard-stream states training: {len(stream)} {stream}",
                f"failure mix {dict(failures)}",
                f"largest task {top} {100 * top_n / max(completions, 1):.0f}% of completions",
                *(f"FAIL {f}" for f in fail),
                *(f"WARN {w}" for w in warn),
                verdict,
            ]
        )
        + "\n"
    )
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
