"""The paired seed schedule of a final eval (Astra): at repeat r, attempt k of task t samples from
`seed("sampling", r, t, k)` and is graded on hidden shapes drawn from `seed("grading", r, t, k)`, a fixed function of
those three alone, so every model meets the same seeds at the same attempt while the attempts of a task, and the
repeats, each draw their own. Standard library only, so the schedule is written and checked off the GPU.

    python3 seed_schedule.py write <tasks.jsonl> --repeat <r> --attempts 4 --out <schedule.tsv>
    python3 seed_schedule.py all <tasks.jsonl> --models <a> <b> --repeats 1 2 3 --attempts 4 --out <seed-schedule.tsv>
    python3 seed_schedule.py used <trajectories.jsonl> --repeat <r> --out <schedule.tsv>
    python3 seed_schedule.py check <planned schedule.tsv> <used schedule.tsv> ...
    python3 seed_schedule.py dry-run <tasks.jsonl> --models <a> <b> --repeats 1 2 3 --attempts 4 --assay <dir>

`write` gives one line per task and attempt, `all` every model's lines for every repeat with each model's hash; `used` rebuilds the same file from the seeds a run's episodes recorded
(the request seed the eval sent, `eval_stats.sampling_seed`, and the grading seed the environment drew from,
`eval_seeds.grading`), so a run that drew a seed of its own cannot match. `check` exits 1 unless every file has the
planned file's sha256. `dry-run` writes every model's schedule, prints each one's hash and each attempt's hidden
shapes, and checks the pairing: the same schedule for every model, distinct attempts, distinct repeats."""

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

HEADER = ("repeat", "task", "attempt", "sampling_seed", "grading_seed")
HIDDEN_SHAPES = 3  # assay.kernel.grader.HIDDEN_SHAPES, the shapes a hidden grade draws; that module needs torch


def seed(kind: str, repeat: int, task: str, attempt: int) -> int:
    digest = hashlib.sha256(f"{kind}\t{repeat}\t{task}\t{attempt}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def planned(tasks: list[str], repeat: int, attempts: int) -> list[tuple]:
    return [
        (repeat, task, k, seed("sampling", repeat, task, k), seed("grading", repeat, task, k))
        for task in sorted(tasks)
        for k in range(attempts)
    ]


def render(rows: list[tuple]) -> str:
    return "".join(
        "\t".join(map(str, row)) + "\n" for row in [HEADER, *sorted(rows, key=lambda r: (str(r[1]), str(r[2])))]
    )


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _say(text: str) -> None:
    sys.stdout.write(text + "\n")


def _task_ids(path: str) -> list[str]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line)["task_id"] for line in fh if line.strip()]


def _used(path: str, repeat: int) -> list[tuple]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in map(json.loads, filter(str.strip, fh)):
            if line.get("type") != "episode":
                continue
            info = line.get("info") or {}
            seeds = info.get("eval_seeds") or {}
            sent = (info.get("eval_stats") or {}).get("sampling_seed")
            rows.append((repeat, line["id"], seeds.get("attempt"), sent, seeds.get("grading")))
    return rows


def _write(rows: list[tuple], out: str) -> str:
    text = render(rows)
    Path(out).write_text(text, encoding="utf-8")
    Path(f"{out}.sha256").write_text(f"{digest(text)}  {Path(out).name}\n", encoding="utf-8")
    return digest(text)


def _dry_run(args: argparse.Namespace) -> int:
    sys.path.insert(0, args.assay)
    from assay.kernel.task import Task  # noqa: PLC0415  (stdlib only, from the assay checkout given)

    with open(args.tasks, encoding="utf-8") as fh:
        tasks = {t["task_id"]: Task.from_json(t) for t in map(json.loads, filter(str.strip, fh))}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    failures, hashes, shapes = [], collections.defaultdict(dict), collections.defaultdict(dict)
    for repeat in args.repeats:
        for model in args.models:  # each model's schedule built on its own, as the eval builds it per run
            rows = planned(list(tasks), repeat, args.attempts)
            hashes[repeat][model] = _write(rows, str(out / f"schedule-{model}-r{repeat}.tsv"))
            for _, task, k, sampling, grading in rows:
                drawn = json.dumps(tasks[task].hidden_shapes(grading, HIDDEN_SHAPES), sort_keys=True)
                shapes[repeat][(model, task, k)] = (sampling, grading, digest(drawn)[:12])
        if len(set(hashes[repeat].values())) != 1:
            failures.append(f"repeat {repeat}: models' schedules differ {hashes[repeat]}")
        for task in tasks:
            for model in args.models:
                attempt_seeds = [shapes[repeat][(model, task, k)][:2] for k in range(args.attempts)]
                if (
                    len({s for s, _ in attempt_seeds}) != args.attempts
                    or len({g for _, g in attempt_seeds}) != args.attempts
                ):
                    failures.append(f"repeat {repeat}, {model}, {task}: attempts share a seed {attempt_seeds}")
            first = [shapes[repeat][(args.models[0], task, k)] for k in range(args.attempts)]
            for model in args.models[1:]:
                if [shapes[repeat][(model, task, k)] for k in range(args.attempts)] != first:
                    failures.append(f"repeat {repeat}, {task}: {model} differs from {args.models[0]}")
    repeat_hashes = [next(iter(hashes[r].values())) for r in args.repeats]
    if len(set(repeat_hashes)) != len(repeat_hashes):
        failures.append(f"two repeats share a schedule: {dict(zip(args.repeats, repeat_hashes, strict=True))}")
    for a, b in zip(args.repeats, args.repeats[1:], strict=False):
        same = [
            t
            for t in tasks
            for k in range(args.attempts)
            if shapes[a][(args.models[0], t, k)][:2] == shapes[b][(args.models[0], t, k)][:2]
        ]
        if same:
            failures.append(f"repeats {a} and {b} share seeds at {same[:4]}")
    sample = sorted(tasks)[:2]
    for repeat in args.repeats:
        _say(f"repeat {repeat}: " + ", ".join(f"{m} {hashes[repeat][m][:16]}" for m in args.models))
        for model in args.models:
            for task in sample:
                cells = [shapes[repeat][(model, task, k)] for k in range(args.attempts)]
                _say(
                    f"  {model:8s} {task:28s} "
                    + "  ".join(f"k{k} s{s} g{g} shapes {h}" for k, (s, g, h) in enumerate(cells))
                )
    total = len(tasks) * args.attempts
    _say(
        f"{len(args.models)} models x {len(args.repeats)} repeats x {len(tasks)} tasks x {args.attempts} attempts: "
        f"{total} seeded attempts a run; schedules in {out}"
    )
    for failure in failures:
        _say(f"PAIRING FAILED: {failure}")
    _say(
        "pairing holds: every model the same schedule at each repeat, attempts and repeats distinct"
        if not failures
        else f"{len(failures)} pairing failures"
    )
    return 1 if failures else 0


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("tasks")
    w.add_argument("--repeat", type=int, required=True)
    w.add_argument("--attempts", type=int, required=True)
    w.add_argument("--out", required=True)
    a = sub.add_parser("all")
    a.add_argument("tasks")
    a.add_argument("--models", nargs="+", required=True)
    a.add_argument("--repeats", nargs="+", type=int, required=True)
    a.add_argument("--attempts", type=int, required=True)
    a.add_argument("--out", required=True)
    u = sub.add_parser("used")
    u.add_argument("trajectories")
    u.add_argument("--repeat", type=int, required=True)
    u.add_argument("--out", required=True)
    c = sub.add_parser("check")
    c.add_argument("planned")
    c.add_argument("used", nargs="+")
    d = sub.add_parser("dry-run")
    d.add_argument("tasks")
    d.add_argument("--models", nargs="+", required=True)
    d.add_argument("--repeats", nargs="+", type=int, required=True)
    d.add_argument("--attempts", type=int, required=True)
    d.add_argument("--assay", required=True)
    d.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.cmd == "write":
        _say(_write(planned(_task_ids(args.tasks), args.repeat, args.attempts), args.out))
    elif args.cmd == "all":
        tasks, lines = _task_ids(args.tasks), ["\t".join(("model", *HEADER)) + "\n"]
        for model in args.models:  # each model's lines built on their own, as each run builds them
            text = "".join(render(planned(tasks, r, args.attempts)) for r in args.repeats)
            lines += [f"{model}\t{line}" for line in text.splitlines(keepends=True) if not line.startswith("repeat\t")]
            _say(f"{model} {digest(text)}")
        whole = "".join(lines)
        Path(args.out).write_text(whole, encoding="utf-8")
        Path(f"{args.out}.sha256").write_text(f"{digest(whole)}  {Path(args.out).name}\n", encoding="utf-8")
        _say(f"{args.out} {digest(whole)}")
    elif args.cmd == "used":
        _say(_write(_used(args.trajectories, args.repeat), args.out))
    elif args.cmd == "check":
        want = digest(Path(args.planned).read_text(encoding="utf-8"))
        bad = [p for p in args.used if digest(Path(p).read_text(encoding="utf-8")) != want]
        for path in bad:
            _say(f"SCHEDULE_MISMATCH: {path} differs from {args.planned} ({want[:16]})")
        sys.exit(1 if bad else 0)
    else:
        sys.exit(_dry_run(args))


if __name__ == "__main__":
    main()
