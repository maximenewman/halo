"""Table of the context ablation: per card variant and task, attempts, outcomes, passes and speedups over the task's
eager baseline. `python ablation_summary.py replies.jsonl records.jsonl summary.json` (standard library only)."""

import json
import statistics
import sys
from collections import Counter, defaultdict


def main() -> None:
    replies = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")]
    records = {r["episode"]: r for r in map(json.loads, open(sys.argv[2], encoding="utf-8"))}
    cells = defaultdict(lambda: {"attempts": 0, "outcomes": Counter(), "speedups": [], "completion_tokens": []})
    for reply in replies:
        for key in ((reply["variant"], reply["task_id"]), (reply["variant"], "all")):
            cell = cells[key]
            cell["attempts"] += 1
            cell["completion_tokens"].append(reply["completion_tokens"])
            if reply["finish"] == "length":
                cell["outcomes"]["truncated"] += 1
            elif not reply["has_code"]:
                cell["outcomes"]["no_code"] += 1
            else:
                record = records.get(reply["episode"], {"status": "not_graded"})
                cell["outcomes"][record["status"]] += 1
                speedup = (record.get("timing") or {}).get("speedup")
                if record["status"] == "pass" and speedup:
                    cell["speedups"].append(speedup)
    summary = {}
    for (variant, task), cell in sorted(cells.items()):
        sp = cell["speedups"]
        summary[f"{variant}/{task}"] = {
            "attempts": cell["attempts"],
            "passed": cell["outcomes"]["pass"],
            "outcomes": dict(cell["outcomes"]),
            "median_speedup_of_passes": round(statistics.median(sp), 3) if sp else None,
            "best_speedup": round(max(sp), 3) if sp else None,
            "median_completion_tokens": int(statistics.median(cell["completion_tokens"])),
        }
        row = summary[f"{variant}/{task}"]
        print(f"{variant} {task:28s} pass {row['passed']}/{row['attempts']}  best {row['best_speedup']}  "
              f"tokens {row['median_completion_tokens']}  {row['outcomes']}")
    json.dump(summary, open(sys.argv[3], "w"), indent=1)


if __name__ == "__main__":
    main()
