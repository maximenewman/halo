"""Grade each request with the Assay kernel grader on this GPU, one record per line, written as it goes; a grader
crash is recorded and the loop moves on. `python ablation_grade.py tasks.jsonl requests.jsonl records.jsonl`
(skills/assay on PYTHONPATH)."""

import json
import sys
import time

from assay.kernel import grader
from assay.kernel.records import Request
from assay.kernel.task import Task


def main() -> None:
    tasks = {t.task_id: t for t in map(Task.from_json, map(json.loads, open(sys.argv[1], encoding="utf-8")))}
    requests = [json.loads(line) for line in open(sys.argv[2], encoding="utf-8") if line.strip()]
    with open(sys.argv[3], "w", encoding="utf-8") as sink:
        for n, payload in enumerate(requests, 1):
            start = time.time()
            try:
                record = grader.grade(Request.from_json(payload), tasks[payload["task_id"]]).to_json()
            except Exception as error:  # noqa: BLE001  (a grader crash is recorded, never fatal to the run)
                record = {"status": "grader_error", "error": f"{type(error).__name__}: {error}"[-1500:]}
            record["episode"] = payload["episode"]
            record["grade_s"] = round(time.time() - start, 1)
            sink.write(json.dumps(record) + "\n")
            sink.flush()
            print(f"{n}/{len(requests)} {payload['episode']} {record['status']} "
                  f"{(record.get('timing') or {}).get('speedup')} {record['grade_s']}s", flush=True)


if __name__ == "__main__":
    main()
