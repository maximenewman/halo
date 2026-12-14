"""The grader's loop for R6 (r6_job.sh), stopping each candidate at its first definitive failure (Astra's rule): once
a request of a key comes back failed on the kernel's side, the key's later requests are not graded and get a
`skipped` record, which settles nothing a failure has not already settled. A grader-side failure stops nothing.

    cd skills/assay && PYTHONPATH=. python <this file> tasks.jsonl requests.jsonl keys.txt > records.jsonl

One record per request line, in order, as `python -m assay.kernel.grader` writes them, each flushed."""

import json
import sys
from pathlib import Path

from assay.kernel.grader import grade
from assay.kernel.records import Request
from assay.kernel.task import Task

from r6_requests import INFRASTRUCTURE


def main() -> None:
    tasks_path, requests_path, keys_path = map(Path, sys.argv[1:4])
    tasks = {t.task_id: t for t in map(Task.from_json, map(json.loads, tasks_path.read_text().splitlines()))}
    keys = keys_path.read_text().split()
    lines = [line for line in requests_path.read_text().splitlines() if line.strip()]
    if len(keys) != len(lines):
        raise SystemExit(f"{len(keys)} keys for {len(lines)} requests")
    failed = set()
    for key, line in zip(keys, lines, strict=True):
        if key in failed:
            record = {"status": "skipped", "reason": "an earlier grade of this candidate failed"}
        else:
            request = Request.from_json(json.loads(line))
            record = grade(request, tasks[request.task_id]).to_json()
            if record.get("status") not in ("pass", *INFRASTRUCTURE):
                failed.add(key)
        sys.stdout.write(json.dumps(record) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
