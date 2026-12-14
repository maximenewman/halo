"""One graded R6 round as training episodes: every training group holding a verified reply and a failed one, each reply
rewarded by its verdict under the one protocol (VERIFIED for a kernel verified on the visible shapes and all three
hidden seeds, 0 for one rejected or a reply without a kernel), in the branch form grpo_rows.py --branch turns into
offline-GRPO rows. A validation task's group never enters (histories.csv), nor a validation twin's: a task whose
reference is a validation task's at another dtype or rank (`gen-entropy-floa` of `gen-rk-entropy`). A reply
without a verdict leaves its group before the group is judged: grading unfinished or failed on the grader's side, a
reply cut at the token cap, failed or refused by the environment (`unusable`), and one grpo_rows.py would drop for a
call outside the tool's schema, so every group that enters holds both rewards after every exclusion the loader makes
(Astra's check).

    python3 r6_rows.py <sampled trajectories.jsonl> --grades <grade dir> --histories <histories.csv ...> \
        --tasks <tasks.jsonl ...> [--ready <ready.jsonl>] --out <episodes.jsonl> --manifest <groups.csv> \
        --speeds <speeds.csv> [--hard-stream [--corrections <coached.jsonl> --correction-grades <grade dir>]]
    python3 ../../cluster/grpo_rows.py <episodes.jsonl> --branch --held-out <held-out tasks.jsonl> --out <rows.jsonl>

A sampled reply keeps its episode id, `<task>@<n>@<turn>`; a ready-made reply takes `<task>@ready-<history>@<turn>`,
so grpo_rows.py reads its task and its turn from the id alike. The manifest gives each group its counts and its
history's prior wrong verdicts and split, for the dataset audit, whether it holds a coached correction, and its
status: `train`, `one reward only`, or the reason it was left out; the speeds file each trained verified reply's
speedup at each hidden seed, kept beside the reward, which is pass or fail alone (Astra's rule for R6.1).

A hard-stream group (split COACH, r6_coach.py) trains only with --hard-stream (Astra, from R6.2 on): a mixed group
as it is, and one whose every settled reply failed with the first verified, schema-fitting coached correction for its
history added (--corrections, graded in rounds under --correction-grades by r6_corrections.py), so it holds the
round's own failures and one hint-free correction (`train with correction`). The same holds for a training history a
correction was written on word for word (r6_coach.py --matched). A group with a reply still ungraded or lost to the
grader takes none, since that reply may have passed, nor one whose correction grading stopped short. Without the
flag every hard-stream group is left out as `hard stream`. --over-cap names groups left out as `prompt over cap`:
their prompt is longer than the trainer's prompt cap, which would cut it from the front (step_plan.py's check)."""

import argparse
import collections
import csv
import json
import sys
from pathlib import Path

from r6_corrections import first_verified, graded_corrections
from r6_groups import _graded, _verdict
from r6_requests import HIDDEN_SEEDS, _ready

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "cluster"))
from grpo_rows import _fits_tool  # noqa: E402

VERIFIED = 1.0
UNSETTLED = ("unusable", "infrastructure", "incomplete")
NEAR_TWINS = {"gen-cummax-floa": "gen-cummin-floa"}


def validation_twins(paths: list[str], validation: set[str]) -> set[str]:
    """The tasks of `paths` whose reference, whitespace aside, is a validation task's, the validation tasks included,
    and those NEAR_TWINS pairs with one (Astra's ruling: the same kernel with min for max)."""
    references = {}
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for task in map(json.loads, filter(str.strip, fh)):
                references[task["task_id"]] = " ".join(task["reference_src"].split())
    held = {references[t] for t in validation}
    return {t for t, reference in references.items() if reference in held or NEAR_TWINS.get(t) in validation}


def _speedups(step: Path) -> dict[str, list]:
    """Each reply's speedups at its passing hidden grades, in seed order."""
    out = collections.defaultdict(list)
    for gpu in (0, 1):
        keys_path, records_path = step / f"keys-{gpu}.txt", step / f"records-{gpu}.jsonl"
        if keys_path.exists() and records_path.exists():
            records = records_path.read_text(encoding="utf-8").splitlines()
            for key, record in zip(keys_path.read_text(encoding="utf-8").split(), records, strict=False):
                record = json.loads(record)
                if record["status"] == "pass":
                    out[key].append((record.get("timing") or {}).get("speedup"))
    return out


def _mixed(members: list) -> bool:
    return any(v == "verified" for v, _, _ in members) and any(v != "verified" for v, _, _ in members)


def _episodes(out: str, meta: dict, kept: dict) -> None:
    """The kept groups' episodes to `out`, after the meta line."""
    with open(out, "w", encoding="utf-8") as sink:
        sink.write(json.dumps(meta) + "\n")
        for members in kept.values():
            sink.writelines(json.dumps(line) + "\n" for _, _, line in members)


def _manifest(manifest: str, statuses: dict, groups: dict, histories: dict, tasks: dict, coached: set) -> None:
    """Every group's counts, its history's split, whether it holds a coached correction, and its status."""
    with open(manifest, "w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(
            [
                "group",
                "task",
                "failure",
                "prior_wrong",
                "tracked",
                "split",
                "verified",
                "rejected",
                "none",
                "coached",
                "status",
            ]
        )
        for group, status in statuses.items():
            history = histories.get(group, {})
            counts = collections.Counter(v for v, _, _ in groups.get(group, []))
            writer.writerow(
                [
                    group,
                    tasks[group],
                    history.get("failure", ""),
                    history.get("prior_wrong", ""),
                    history.get("tracked", ""),
                    history.get("split", ""),
                    counts["verified"],
                    counts["rejected"],
                    counts["none"],
                    int(group in coached),
                    status,
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("trajectories")
    parser.add_argument("--grades", type=Path, required=True)
    parser.add_argument("--histories", nargs="+", required=True)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--ready")
    parser.add_argument("--out", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--speeds", required=True)
    parser.add_argument("--hard-stream", action="store_true")
    parser.add_argument("--over-cap", help="a file of group ids, one a line, left out as `prompt over cap`")
    parser.add_argument("--corrections")
    parser.add_argument("--correction-grades", type=Path)
    args = parser.parse_args()
    pool = []
    for path in args.histories:
        with open(path, encoding="utf-8") as fh:
            pool.extend(csv.DictReader(fh))
    histories = {**{r["group"]: r for r in pool}, **{r["branch"]: r for r in pool}}
    validation = {r["task"] for r in histories.values() if r["split"] == "VAL"}
    held = validation_twins(args.tasks, validation)
    with open(args.grades / "test" / "visible.csv", encoding="utf-8") as rows:
        visible = {r["reply"]: r for r in csv.DictReader(rows)}
    tests, _ = _graded(args.grades / "test")
    hidden, _ = _graded(args.grades / "hidden")

    with open(args.trajectories, encoding="utf-8") as lines:
        meta, *sampled = map(json.loads, lines)
    parameters = {t["function"]["name"]: t["function"]["parameters"] for t in meta["tools"]}
    candidates = [(f"{e['id']}#{e['sample_index']}", e["id"], e) for e in sampled]
    if args.ready:
        with open(args.ready, encoding="utf-8") as lines:
            ready = [json.loads(line) for line in lines if line.strip()]
        for episode, reply in zip(ready, _ready(args.ready), strict=True):
            task = reply["task"]
            line = {**episode, "id": f"{task}@{reply['group']}@{episode['decision']}"}
            candidates.append((reply["reply"], reply["group"], line))

    groups, tasks, left_out, excluded = collections.defaultdict(list), {}, collections.Counter(), {}
    pending = collections.Counter()
    for key, group, line in candidates:
        if key not in visible:
            raise SystemExit(f"{key}: not in the round's visible.csv")
        tasks[group] = visible[key]["task"]
        if tasks[group] in held:
            excluded[group] = "validation" if tasks[group] in validation else "validation twin"
            left_out[excluded[group]] += 1
            continue
        verdict = _verdict(visible[key], tests, hidden)
        if verdict in UNSETTLED:
            left_out[verdict] += 1
            pending[group] += verdict != "unusable"
            continue
        start = int(line["id"].rsplit("@", 1)[1])
        reply = next(m for m in line["messages"][start:] if m["role"] == "assistant")
        if not _fits_tool(reply, parameters):
            left_out["off schema"] += 1
            continue
        groups[group].append((verdict, key, {**line, "reward": VERIFIED if verdict == "verified" else 0.0}))

    stream = {g for g in tasks if histories.get(g, {}).get("split") == "COACH"}
    kept = {g: m for g, m in groups.items() if g not in stream and _mixed(m)}
    statuses = {**dict.fromkeys(groups, "one reward only"), **dict.fromkeys(kept, "train")}
    corrected = set()
    if args.hard_stream:
        graded = graded_corrections(args.corrections, args.correction_grades, parameters) if args.corrections else []
        corrections, unsettled = first_verified(graded)
        corrected = {group for group, *_ in graded} & set(tasks)
        for group in sorted((stream | corrected) - set(excluded)):
            members = groups[group]
            if _mixed(members):
                kept[group], statuses[group] = members, "train"
            elif any(v == "verified" for v, _, _ in members):
                statuses[group] = "one reward only"
            elif pending[group]:
                statuses[group] = "all settled fail, grading pending"
            elif group in corrections:
                key, line = corrections[group]
                correction = ("verified", key, {**line, "id": group, "reward": VERIFIED})
                groups[group] = kept[group] = [*members, correction]
                statuses[group] = "train with correction"
            elif group in unsettled:
                statuses[group] = "all fail, correction grading pending"
            else:
                statuses[group] = "all fail, no correction"
    else:
        statuses |= dict.fromkeys(stream, "hard stream")
    statuses |= excluded
    if args.over_cap:
        with open(args.over_cap, encoding="utf-8") as fh:
            over = set(fh.read().split())
        if over - set(groups):
            raise SystemExit(f"--over-cap names groups the round does not hold: {sorted(over - set(groups))}")
        for group in over:
            kept.pop(group, None)
            statuses[group] = "prompt over cap"
            left_out["prompt over cap"] += 1
    coached = {g for g, s in statuses.items() if s == "train with correction"}
    _episodes(args.out, meta, kept)
    _manifest(args.manifest, statuses, groups, histories, tasks, coached)
    speedups = _speedups(args.grades / "hidden")
    with open(args.speeds, "w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink, lineterminator="\n")
        writer.writerow(["group", "task", "reply", *(f"speedup_seed{s}" for s in HIDDEN_SEEDS)])
        for group, members in kept.items():
            writer.writerows(
                [group, tasks[group], key, *speedups.get(key, [])] for v, key, _ in members if v == "verified"
            )
    sys.stdout.write(
        f"coached corrections in {len(coached)} of {len(kept)} training groups "
        f"({100 * len(coached) / max(len(kept), 1):.1f}%); "
        f"hard stream {dict(collections.Counter(statuses[g] for g in stream))}; "
        f"other groups with a correction {dict(collections.Counter(statuses[g] for g in corrected - stream))}\n"
    )
    sys.stdout.write(
        f"{len(kept)} mixed training groups of {len(groups)}, {sum(len(m) for m in kept.values())} episodes over "
        f"{len({tasks[g] for g in kept})} tasks; left out: {dict(left_out) or 0}\n"
    )


if __name__ == "__main__":
    main()
