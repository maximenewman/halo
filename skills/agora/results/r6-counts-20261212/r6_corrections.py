"""The coached corrections graded in rounds (Astra): round k grades, for each history still without a verified
correction that fits the tool's schema, its next correction in file order, on the visible shapes and then the three
hidden seeds, so a history takes no more grades once one correction passes every check. Round k's directory,
`<grades>/round-<k>`, holds the corrections it grades (coached.jsonl) beside r6_grade.py's test and hidden steps; a
correction is matched back to the one corrections file by its whole line. With --eligible, a round's groups.csv,
a group it lists takes grades only while none of its replies is verified (Astra: grade a matched correction only for
an all-fail group); a group it does not list, such as the hard stream's in round 1, is graded.

    python3 r6_corrections.py <coached.jsonl> <meta.jsonl> <grades> [--eligible <groups.csv>] \
        --next <the next round's coached.jsonl>"""

import argparse
import csv
import json
import sys
from pathlib import Path

from r6_groups import _graded, _verdict
from r6_requests import _ready

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cluster"))
from grpo_rows import _fits_tool  # noqa: E402

UNSETTLED = (None, "incomplete", "infrastructure")


def _lines(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def graded_corrections(corrections: str, grades: Path, parameters: dict) -> list[tuple]:
    """Each correction of `corrections` in file order as (group, reply key, verdict, line), the key and verdict from
    the round that graded it, both None when no round did; a verified correction whose call falls outside the tool's
    schema reads `off schema`."""
    found = {}
    for round_dir in sorted(grades.glob("round-*")):
        visible_path = round_dir / "test" / "visible.csv"
        if not visible_path.exists():
            continue
        with open(visible_path, encoding="utf-8") as rows:
            visible = {r["reply"]: r for r in csv.DictReader(rows)}
        tests, _ = _graded(round_dir / "test")
        hidden, _ = _graded(round_dir / "hidden")
        coached = round_dir / "coached.jsonl"
        for line, reply in zip(_lines(coached), _ready(str(coached)), strict=True):
            key = reply["reply"]
            verdict = _verdict(visible[key], tests, hidden) if key in visible else "incomplete"
            if verdict == "verified" and not _fits_tool(line["messages"][line["decision"]], parameters):
                verdict = "off schema"
            found[json.dumps(line, sort_keys=True)] = (key, verdict)
    out = []
    for line in _lines(Path(corrections)):
        key, verdict = found.get(json.dumps(line, sort_keys=True), (None, None))
        out.append((line["coached_for"], key, verdict, line))
    return out


def first_verified(graded: list[tuple]) -> tuple[dict[str, tuple[str, dict]], set[str]]:
    """Each group's first verified correction in file order, as (reply key, line), and the groups without one that
    hold a correction no round settled: ungraded, cut short, or lost to the grader."""
    out, unsettled = {}, set()
    for group, key, verdict, line in graded:
        if group in out:
            continue
        if verdict == "verified":
            out[group] = (key, line)
        elif verdict in UNSETTLED:
            unsettled.add(group)
    return out, unsettled - set(out)


def next_round(graded: list[tuple], passed: set[str]) -> list[dict]:
    """For each group without a verified correction, outside `passed`, its first correction no round has graded."""
    done = passed | {group for group, _, verdict, _ in graded if verdict == "verified"}
    out, taken = [], set()
    for group, _, verdict, line in graded:
        if group not in done and group not in taken and verdict is None:
            taken.add(group)
            out.append(line)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("corrections")
    parser.add_argument("meta")
    parser.add_argument("grades", type=Path)
    parser.add_argument("--eligible")
    parser.add_argument("--next", required=True)
    args = parser.parse_args()
    passed = set()
    if args.eligible:
        with open(args.eligible, encoding="utf-8") as rows:
            passed = {r["group"] for r in csv.DictReader(rows) if int(r["verified"]) > 0}
    meta = _lines(Path(args.meta))[0]
    parameters = {t["function"]["name"]: t["function"]["parameters"] for t in meta["tools"]}
    graded = graded_corrections(args.corrections, args.grades, parameters)
    lines = next_round(graded, passed)
    with open(args.next, "w", encoding="utf-8") as sink:
        sink.writelines(json.dumps(line) + "\n" for line in lines)
    verified, unsettled = first_verified(graded)
    groups = {group for group, *_ in graded}
    sys.stdout.write(
        f"{len(verified)} of {len(groups)} histories hold a verified correction; {len(lines)} corrections to grade "
        f"next; graded so far {sum(v is not None for _, _, v, _ in graded)} of {len(graded)}; unsettled "
        f"{sorted(unsettled - passed - {line['coached_for'] for line in lines}) or 'none'}; not graded, a reply verified "
        f"in --eligible: {sorted(passed & groups) or 'none'}\n"
    )


if __name__ == "__main__":
    main()
