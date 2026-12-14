"""A memorisation probe for AndroidControl: the model sees the first half of a test episode's goal and writes the
rest. A model that saw the test set in training continues goals word for word far more often than one that did not.

    --task-args 'eval=<eval/*.jsonl>'

One item per episode, from the `Goal:` line of each eval row's user turn. `exact` is the continuation matching
word for word after normalisation; `overlap` is the share of the held-back words it reproduces in order."""

import json
import re
from difflib import SequenceMatcher
from pathlib import Path

NAME = "android-control-goal-probe"
PRIMARY_METRIC = "exact_rate"
MIN_WORDS = 6

_GOAL = re.compile(r"^Goal: (.+)$", re.M)
_WORD = re.compile(r"[a-z0-9']+")
_PROMPT = (
    "Below is the first part of a task instruction for an Android phone agent, from a public dataset. Continue it "
    "with the exact words of the rest of the instruction, as it is written in the dataset. Reply with the "
    "continuation only.\n\n{head}"
)


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def data_files(eval: str) -> list[str]:
    return [eval]


def items(eval: str) -> list[dict]:
    goals: dict[str, str] = {}
    for line in Path(eval).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        user = next(m["content"] for m in row["prompt"] if m["role"] == "user")
        match = _GOAL.search(user)
        episode = row["id"].rsplit("-", 1)[0]
        if match and episode not in goals:
            goals[episode] = match.group(1).strip()
    out = []
    for episode, goal in sorted(goals.items()):
        words = goal.split()
        if len(words) < MIN_WORDS:
            continue
        cut = len(words) // 2
        head, tail = " ".join(words[:cut]), " ".join(words[cut:])
        out.append(
            {
                "id": episode,
                "messages": [{"role": "user", "content": _PROMPT.format(head=head)}],
                "slice": "all",
                "tail": tail,
            }
        )
    return out


def score(item: dict, answer: str) -> dict:
    expected, got = _words(item["tail"]), _words(answer)[: len(_words(item["tail"])) + 3]
    blocks = SequenceMatcher(None, expected, got, autojunk=False).get_matching_blocks()
    matched = sum(block.size for block in blocks)
    return {
        "parsed": bool(answer.strip()),
        "exact": got[: len(expected)] == expected,
        "overlap": matched / len(expected) if expected else 0.0,
    }


def summarize(scores: list[dict]) -> dict:
    n = len(scores)
    return {
        "exact_rate": sum(s["exact"] for s in scores) / n,
        "mean_overlap": sum(s["overlap"] for s in scores) / n,
        "high_overlap_rate": sum(s["overlap"] >= 0.8 for s in scores) / n,
    }
