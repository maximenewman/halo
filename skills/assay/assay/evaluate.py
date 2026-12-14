"""One eval, any model: a task plug-in supplies items and scores answers, the caller supplies answers, and this
module turns them into a result record whose verdict says whether the number measures the model.

A task is a Python file that defines `NAME`, `PRIMARY_METRIC`, `items(**args)`, `score(item, answer)` and
`summarize(scores)`, and may define `data_files(**args)`. Each item is a dict with an `id`, chat `messages` and a
`slice`; `score` returns a dict with at least `parsed` (bool); `summarize` returns metrics keyed by name."""

import importlib.util
import random
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

from assay.canonical import Experiment
from assay.corpus import data_sha
from assay.record import Metric, Record
from assay.verdict import Verdict

TASK_ATTRIBUTES = ("NAME", "PRIMARY_METRIC", "items", "score", "summarize")
# Below this share of parsed answers the score mostly measures the output format; at zero, only the format.
PARSE_RATE_FLOOR = 0.5
# Above this share of answers cut at the token cap, the budget, not the model, sets the score.
LENGTH_CUT_CEILING = 0.1


@dataclass
class Response:
    """What came back for one item. `error` is set when no answer arrived, so the item never reached the model."""

    id: str
    content: str = ""
    reasoning: str = ""
    finish_reason: str = ""
    completion_tokens: int = 0
    error: str = ""


@dataclass
class Evaluation:
    record: Record
    scored: list[dict] = field(default_factory=list)


def load_task(path: Path) -> ModuleType:
    """The task module at `path`; one missing a required attribute raises, naming each."""
    spec = importlib.util.spec_from_file_location(f"assay_task_{Path(path).stem}", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"task {path} is not a Python file")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    missing = [name for name in TASK_ATTRIBUTES if not hasattr(module, name)]
    if missing:
        raise ValueError(f"task {path} lacks {', '.join(missing)}")
    return module


def parse_seeds(text: str, temperature: float) -> list[int]:
    """The seeds of a comma-separated list. More than one seed under greedy decoding raises: every seed would give
    the same answers, so the records would read as replications that measured nothing new."""
    seeds = [int(s) for s in text.split(",") if s.strip()]
    if len(seeds) > 1 and temperature <= 0:
        raise ValueError(
            f"{len(seeds)} seeds at temperature {temperature} decode the same answers each time: pass --temperature "
            "above 0 to sample, or run one seed"
        )
    return seeds


def select_items(items: list[dict], limit: int, seed: int) -> list[dict]:
    """At most `limit` items, dealt round-robin across slices in a seeded order, so a small sample still covers every
    slice instead of the first one in file order."""
    if not limit or limit >= len(items):
        return list(items)
    rng = random.Random(seed)
    by_slice: dict[str, list[dict]] = {}
    for item in items:
        by_slice.setdefault(str(item.get("slice", "")), []).append(item)
    for group in by_slice.values():
        rng.shuffle(group)
    queues = [by_slice[name] for name in sorted(by_slice)]
    chosen: list[dict] = []
    while len(chosen) < limit:
        for queue in queues:
            if queue and len(chosen) < limit:
                chosen.append(queue.pop())
    return chosen


def judge(n: int, reached: int, parsed: int, cut: int, dirty: bool = False) -> tuple[Verdict, list[str]]:
    """The record's verdict and the reasons for it, from how many items reached the model, parsed and were cut, and
    whether the launching checkout had changes its commit does not hold."""
    reasons = []
    if reached == 0:
        return Verdict.ERROR, ["no item reached the model"]
    if parsed == 0:
        return Verdict.INCOMPLETE, [
            f"0 of {reached} answers parsed: the score measures the decoding or the answer format, not the model"
        ]
    if reached < n:
        reasons.append(f"{n - reached} of {n} items never reached the model")
    if parsed / reached < PARSE_RATE_FLOOR:
        reasons.append(f"only {parsed} of {reached} answers parsed")
    if cut / reached > LENGTH_CUT_CEILING:
        reasons.append(f"{cut} of {reached} answers were cut at the token cap")
    if dirty:
        reasons.append("the checkout had uncommitted changes, so the recorded commit does not hold the code that ran")
    return (Verdict.REVIEW if reasons else Verdict.CLEAN), reasons


def evaluate(
    task: ModuleType,
    items: list[dict],
    responses: list[Response],
    *,
    experiment: Experiment,
    seed: int,
    provenance: dict,
    cost: dict,
) -> Evaluation:
    """Scores every response against its item and builds the record. An item with no response, or whose request
    failed, counts as not reached and is scored as the task scores an empty answer: a failure in every metric, so
    a run that lost half its items cannot report the score of the half that came back."""
    by_id = {response.id: response for response in responses}
    scored = []
    for item in items:
        response = by_id.get(item["id"], Response(item["id"], error="no response"))
        result = dict(task.score(item, "" if response.error else response.content))
        if response.error:
            result["parsed"] = False
        scored.append(
            {
                "id": item["id"],
                "slice": item.get("slice", ""),
                "reached": not response.error,
                "finish_reason": response.finish_reason,
                "completion_tokens": response.completion_tokens,
                "error": response.error,
                "answer": response.content,
                "reasoning": response.reasoning,
                **result,
            }
        )
    reached = [row for row in scored if row["reached"]]
    parsed = sum(bool(row["parsed"]) for row in reached)
    cut = sum(row["finish_reason"] == "length" for row in reached)
    verdict, reasons = judge(len(scored), len(reached), parsed, cut, dirty=bool(provenance.get("git_dirty")))
    summary = task.summarize(scored) if reached else {}
    split_id = experiment.eval_split_id
    metrics = [
        Metric(name, float(value), n=len(scored), split_id=split_id, n_reached=len(reached))
        for name, value in sorted(summary.items())
        if isinstance(value, int | float)
    ]
    metrics.sort(key=lambda metric: metric.name != task.PRIMARY_METRIC)
    by_slice = {}
    for name in sorted({row["slice"] for row in scored}):
        rows = [row for row in scored if row["slice"] == name]
        by_slice[name] = {"n": len(rows), "n_reached": sum(row["reached"] for row in rows), **task.summarize(rows)}
    diagnostics = {
        "reasons": reasons,
        "parse_rate": round(parsed / len(reached), 4) if reached else 0.0,
        "finish_reasons": dict(Counter(row["finish_reason"] or "none" for row in reached)),
        "mean_completion_tokens": round(sum(row["completion_tokens"] for row in reached) / len(reached), 1)
        if reached
        else 0.0,
        "by_slice": by_slice,
    }
    record = Record(
        config_hash=experiment.config_hash,
        family_hash=experiment.family_hash,
        seed=seed,
        kind="eval",
        verdict=verdict,
        metrics=metrics,
        config=experiment.canonical(),
        protocol={"items": len(scored), "selection": "round-robin over slices, seeded"},
        diagnostics=diagnostics,
        provenance=provenance,
        cost=cost,
    )
    return Evaluation(record, scored)


def task_data_sha(task: ModuleType, args: dict) -> str:
    """The content hash of the files the task reads, or of its name when it reads none."""
    files = [Path(p) for p in getattr(task, "data_files", lambda **_: [])(**args)]
    return data_sha(files) if files else f"data-task-{task.NAME}"
