"""Rows as the analyzer reads them: JSONL I/O, the prompt text of a row whatever its shape, and word shingles."""

import hashlib
import json
import re
from pathlib import Path

_WORD = re.compile(r"[a-z0-9]+")


def read_rows(path: Path) -> list[dict]:
    """Every row of a JSONL file. A line that is not a JSON object raises, naming the file and line."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for number, line in enumerate(fh, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{number} is not JSON: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number} is a JSON {type(row).__name__}, not an object")
            rows.append(row)
    return rows


def messages_of(row: dict) -> list[dict] | None:
    """The row's conversation: `messages`, or a `prompt` given as a message list; None for a plain-text row."""
    for key in ("messages", "prompt", "conversation"):
        value = row.get(key)
        if isinstance(value, list) and all(isinstance(m, dict) and "role" in m for m in value):
            return value
    return None


def prompt_text(row: dict) -> str:
    """What the model is shown, minus any system message, which every row of a task shares and would read as
    overlap: the user turns of a conversation, else a string `prompt`, else `text`."""
    messages = messages_of(row)
    if messages is not None:
        return "\n".join(content_of(m) for m in messages if m.get("role") in ("user", "tool"))
    for key in ("prompt", "text", "input"):
        if isinstance(row.get(key), str):
            return row[key]
    return ""


def content_of(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def get_path(row: dict, dotted: str):
    """The value at a dotted key path, or None where any step is missing."""
    value = row
    for part in dotted.split("."):
        if not isinstance(value, dict) or part not in value:
            return None
        value = value[part]
    return value


def shingles(text: str, width: int, keep_one_in: int) -> frozenset[int]:
    """Hashes of the text's `width`-word runs, keeping those whose hash is 0 modulo `keep_one_in`.

    The same hash picks the same runs in every document, so overlap between two sampled sets estimates the
    overlap of the full sets at a fraction of the memory."""
    words = _WORD.findall(text.lower())
    out = set()
    for start in range(len(words) - width + 1):
        run = " ".join(words[start : start + width]).encode()
        value = int.from_bytes(hashlib.blake2b(run, digest_size=8).digest(), "big")
        if value % keep_one_in == 0:
            out.add(value)
    return frozenset(out)


def data_sha(paths: list[Path]) -> str:
    """One content hash over data files, in name order, so a moved or renamed copy keeps its hash."""
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda p: p.name):
        digest.update(path.name.encode() + b"\0")
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                digest.update(block)
    return f"data-{digest.hexdigest()[:16]}"
