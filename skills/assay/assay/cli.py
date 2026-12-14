"""The `assay` command line: hash, lookup, diff, analyze, validate a record, check the history, print the map."""

import argparse
import json
import sys
from pathlib import Path

from assay import HARNESS_VERSION, checks  # noqa: F401  (importing checks registers them)
from assay.actions import ACTIONS
from assay.adapters import ADAPTERS, get_adapter
from assay.analyzer import Context, analyze, load_plugins
from assay.canonical import Experiment, diff
from assay.corpus import data_sha
from assay.record import load_record, record_path
from assay.registry import lookup, problems, read_entries
from assay.spec import load_mapping, load_spec
from assay.stats import ALPHA, compare, pool_seeds


def _emit(text: str) -> None:
    sys.stdout.write(text + "\n")


def _experiment(args) -> Experiment:
    if bool(args.data) == bool(args.data_sha):
        raise SystemExit("name the data once: --data <file>... or --data-sha <hash>")
    sha = args.data_sha or data_sha([Path(p) for p in args.data])
    return get_adapter(args.adapter).experiment(
        load_mapping(Path(args.config)),
        data_sha=sha,
        method=args.method,
        eval_split_id=args.eval_split,
        framework_version=args.framework_version,
    )


def cmd_hash(args) -> int:
    experiment = _experiment(args)
    if args.json:
        _emit(
            json.dumps(
                {
                    "config_hash": experiment.config_hash,
                    "family_hash": experiment.family_hash,
                    "canonical": experiment.canonical(),
                },
                indent=2,
                sort_keys=True,
            )
        )
    else:
        _emit(f"config  {experiment.config_hash}\nfamily  {experiment.family_hash}")
        _emit(
            f'trailers: --trailer "Config-Hash: {experiment.config_hash}" '
            f'--trailer "Recipe-Family: {experiment.family_hash}"'
        )
    return 0


def cmd_lookup(args) -> int:
    experiment = _experiment(args)
    found = lookup(experiment, args.seed, read_entries(Path(args.repo)), limit=args.limit)
    _emit(f"{found.status}  {found.config_hash}  (family {found.family_hash}: {len(found.family)} other configs)")
    for entry in found.exact:
        _emit(f"  same config  {entry.commit[:9]}  {entry.kind:<8} seed={entry.seed}  {entry.subject[:70]}")
    for neighbour in found.neighbours:
        entry = neighbour.entry
        _emit(f"  neighbour d={neighbour.distance:g}  {entry.commit[:9]}  {entry.subject[:70]}")
        for difference in neighbour.differences[:6]:
            _emit(f"      {difference}")
    return 1 if found.status in ("duplicate", "in-flight") else 0


def cmd_diff(args) -> int:
    adapter = get_adapter(args.adapter)
    left = adapter.lower_config(load_mapping(Path(args.left)), args.method)
    right = adapter.lower_config(load_mapping(Path(args.right)), args.method)
    differences = diff(left, right)
    for difference in differences:
        _emit(difference)
    if not differences:
        _emit("no difference after lowering")
    return 0


def cmd_analyze(args) -> int:
    spec = load_spec(Path(args.spec))
    load_plugins(spec)
    report = analyze(Context(spec), set(args.only.split(",")) if args.only else None)
    if args.record:
        target = Path(args.record)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report.to_json(), indent=2) + "\n", encoding="utf-8")
    if args.json:
        _emit(json.dumps(report.to_json(), indent=2))
    else:
        for finding in report.findings:
            _emit(f"[{finding.verdict.label:<10}] {finding.check}: {finding.message}")
            for location in finding.locations:
                _emit(f"               at {location}")
            if finding.action:
                _emit(f"               -> {finding.action}")
        _emit(f"\nverdict: {report.verdict.label}" + ("  (launch blocked)" if report.verdict.blocks_launch else ""))
        _emit(f'data {report.data_sha}; file a data-only result with --trailer "Data-Sha: {report.data_sha}"')
    return 1 if report.verdict.blocks_launch else 0


def cmd_validate(args) -> int:
    record = load_record(Path(args.record))
    broken = record.problems()
    for problem in broken:
        _emit(f"broken: {problem}")
    if broken:
        return 1
    _emit(f"holds: {record.verdict.label} record of {record.config_hash}, seed {record.seed}")
    _emit(f"commit it at {record_path(record)} and record with:")
    _emit(
        f'  --trailer "Config-Hash: {record.config_hash}" --trailer "Recipe-Family: {record.family_hash}" '
        f'--trailer "Seed: {record.seed}" --trailer "Assay-Record: {record_path(record)}"'
    )
    return 0


def cmd_check(args) -> int:
    entries = read_entries(Path(args.repo))
    broken = problems(entries)
    for problem in broken:
        _emit(problem)
    _emit(f"{len(entries)} registry commits, " + (f"{len(broken)} broken" if broken else "every rule holds"))
    return 1 if broken else 0


def _outcomes(paths: list[str], field: str) -> dict[str, float]:
    """Per-item solve rates from one or more answers files (one per seed) of the same arm."""
    runs = []
    for path in paths:
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
        missing = [row["id"] for row in rows if field not in row]
        if missing:
            raise SystemExit(f"{path}: {len(missing)} rows lack the field {field!r} (first: {missing[0]})")
        runs.append({row["id"]: bool(row[field]) for row in rows})
    return pool_seeds(runs)


def cmd_compare(args) -> int:
    result = compare(_outcomes(args.left, args.field), _outcomes(args.right, args.field), args.alpha)
    _emit(result.summary(args.left_name, args.right_name))
    for name, ids in ((args.left_name, result.left_only_ids), (args.right_name, result.right_only_ids)):
        if ids:
            _emit(f"  only {name} solved: {', '.join(ids[: args.show])}" + (" …" if len(ids) > args.show else ""))
    return 0


def cmd_actions(args) -> int:
    for action_id, action in ACTIONS.items():
        _emit(f"{action_id}\n  seen: {action.observation}\n  do:   {action.prescription}")
    return 0


def _experiment_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("config", help="the framework config (YAML or JSON)")
    parser.add_argument("--data", nargs="+", help="the data files the run trains on")
    parser.add_argument("--data-sha", help="the data's hash, from an earlier `assay hash --data`")
    parser.add_argument("--method", default="", help="sft, dpo, grpo-online, … as the framework names it")
    parser.add_argument("--eval-split", default="", help="the eval split's id")
    parser.add_argument("--framework-version", default="", help="for example halo-1.3.0")
    parser.add_argument("--adapter", default="halo", choices=sorted(ADAPTERS))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="assay", description=f"Assay {HARNESS_VERSION}")
    sub = parser.add_subparsers(dest="command", required=True)

    hashing = sub.add_parser("hash", help="the config and recipe-family hashes of an experiment")
    _experiment_arguments(hashing)
    hashing.add_argument("--json", action="store_true", help="also print the canonical form")
    hashing.set_defaults(run=cmd_hash)

    finding = sub.add_parser("lookup", help="has this run, or a neighbour of it, been done? exit 1 if so")
    _experiment_arguments(finding)
    finding.add_argument("--seed", type=int)
    finding.add_argument("--repo", default=".")
    finding.add_argument("--limit", type=int, default=5)
    finding.set_defaults(run=cmd_lookup)

    differ = sub.add_parser("diff", help="what differs between two configs once lowered")
    differ.add_argument("left")
    differ.add_argument("right")
    differ.add_argument("--method", default="")
    differ.add_argument("--adapter", default="halo", choices=sorted(ADAPTERS))
    differ.set_defaults(run=cmd_diff)

    analyzer = sub.add_parser("analyze", help="the no-GPU launch gate over a spec; exit 1 blocks the launch")
    analyzer.add_argument("spec")
    analyzer.add_argument("--only", help="comma-separated check names")
    analyzer.add_argument("--json", action="store_true")
    analyzer.add_argument("--record", help="also write the report as JSON to this path")
    analyzer.set_defaults(run=cmd_analyze)

    validate = sub.add_parser("validate", help="check a result record and print the trailers that file it")
    validate.add_argument("record")
    validate.set_defaults(run=cmd_validate)

    checker = sub.add_parser("check", help="validate every registry commit in the history")
    checker.add_argument("--repo", default=".")
    checker.set_defaults(run=cmd_check)

    comparer = sub.add_parser("compare", help="paired McNemar comparison of two arms on the same items")
    comparer.add_argument("--left", nargs="+", required=True, help="answers files of the first arm, one per seed")
    comparer.add_argument("--right", nargs="+", required=True, help="answers files of the second arm, one per seed")
    comparer.add_argument("--field", default="exact", help="the per-item boolean the task's score writes")
    comparer.add_argument("--left-name", default="left")
    comparer.add_argument("--right-name", default="right")
    comparer.add_argument("--alpha", type=float, default=ALPHA)
    comparer.add_argument("--show", type=int, default=10, help="discordant item ids to list per side")
    comparer.set_defaults(run=cmd_compare)

    sub.add_parser("actions", help="print the action map").set_defaults(run=cmd_actions)

    args = parser.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
