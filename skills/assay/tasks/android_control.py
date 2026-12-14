"""AndroidControl step accuracy as an Assay task: eval rows from `competition/android_control/build.py emit`, scored
with that directory's own `score.py`, so the runner and the branch's one-command eval agree item for item.

    --task-args 'eval=<eval/*.jsonl>,code=<checkout>/competition/android_control'

A row's slice is its test subsplits joined (`app_unseen+category_unseen`, or `IDD`), so a smoke sample covers each."""

import json
import sys
from pathlib import Path

NAME = "android-control"
PRIMARY_METRIC = "step_accuracy"

_scorer = {}


def _score_module(code: str):
    if "module" not in _scorer:
        # The scorer lives beside the builder on the task's branch, which is not installed: load it from there.
        sys.path.insert(0, str(Path(code).resolve()))
        import score as module  # noqa: PLC0415

        _scorer["module"] = module
    return _scorer["module"]


def data_files(eval: str, code: str) -> list[str]:
    return [eval]


def items(eval: str, code: str) -> list[dict]:
    _score_module(code)
    rows = [json.loads(line) for line in Path(eval).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [
        {
            "id": row["id"],
            "messages": row["prompt"],
            "slice": "+".join(sorted(row.get("subsplits") or ["all"])),
            "row": row,
        }
        for row in rows
    ]


def score(item: dict, answer: str) -> dict:
    module, row = _scorer["module"], item["row"]
    predicted = module.parse_action(answer)
    target = row["target_action"]
    return {
        "parsed": predicted is not None,
        "exact": module.action_matches(predicted, target),
        "point": module.point_matches(predicted, row),
        "type": predicted is not None and predicted["action_type"] == target["action_type"],
        "action_type": target["action_type"],
        "subsplits": row.get("subsplits", []),
    }


def summarize(scores: list[dict]) -> dict:
    """Step, point and type accuracy over the items given, and step accuracy within each test subsplit."""
    n = len(scores)
    summary = {
        "step_accuracy": sum(s["exact"] for s in scores) / n,
        "point_accuracy": sum(s["point"] for s in scores) / n,
        "type_accuracy": sum(s["type"] for s in scores) / n,
        "parse_failures": float(sum(not s["parsed"] for s in scores)),
    }
    for name in sorted({name for s in scores for name in s.get("subsplits", [])}):
        within = [s for s in scores if name in s.get("subsplits", [])]
        summary[f"step_accuracy:{name}"] = sum(s["exact"] for s in within) / len(within)
    return summary
