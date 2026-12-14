"""The page-records eval as an Assay task: held-out pages from `prepare_page_records.py`, scored field by field with
the branch's own scorer. It needs a page-records checkout for the scorer.

    --task-arg heldout=<heldout.jsonl> --task-arg checkout=<page-records checkout>"""

import json
import sys
from pathlib import Path

NAME = "page-records"
PRIMARY_METRIC = "f1"

_scorer = {}


def _page_records(checkout: str):
    if "module" not in _scorer:
        # The scorer lives in the page-records branch, which is not installed: load it from the checkout.
        sys.path.insert(0, str(Path(checkout).resolve()))
        import scripts.page_records as module  # noqa: PLC0415

        _scorer["module"] = module
    return _scorer["module"]


def data_files(heldout: str, checkout: str) -> list[str]:
    return [heldout]


def items(heldout: str, checkout: str) -> list[dict]:
    _page_records(checkout)
    rows = [json.loads(line) for line in Path(heldout).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [
        {"id": row["url"], "messages": row["messages"], "slice": row["site"], "site": row["site"], "gold": row["gold"]}
        for row in rows
    ]


def score(item: dict, answer: str) -> dict:
    result = _scorer["module"].score_page(item["site"], answer, item["gold"])
    return {**result, "parsed": bool(result.get("parsed"))}


def summarize(scores: list[dict]) -> dict:
    summary = _scorer["module"].summarize(scores)
    return {key: value for key, value in summary.items() if isinstance(value, int | float)}
