"""Summary of a hill_climb_trial result directory: one-shot (A0) against feedback rounds (A1) at equal grader calls.

A1's round 0 is A0's samples, so the comparison is paired. A0 is scored by the unbiased pass@k over its n samples,
k = rounds; A1 by the fraction of the same n samples that passed in any of its k rounds. n counts every round-0
reply, those with no gradeable kernel included, since each is an attempt that failed. The family table is repeated
split by A0's count: tasks A0 never solved (where A0 pass@k is 0 by selection and A1 can only rescue), tasks it solved
in some samples (where the paired comparison is decided) and tasks it solved in all.
    python hill_climb_summary.py <result_dir> --rounds N
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from math import comb
from pathlib import Path


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k from n samples with c correct: 1 - C(n-c, k) / C(n, k)."""
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def _sample_of(episode: str) -> tuple[str, int]:
    _, task_id, sample = episode.split("/")
    return task_id, int(sample)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dir")
    ap.add_argument("--rounds", type=int, required=True)
    args = ap.parse_args()
    out, k = Path(args.result_dir), args.rounds

    tasks = _jsonl(out / "tasks.jsonl")
    family = {t["task_id"]: t["family"] for t in tasks}
    replies_r0 = _jsonl(out / "a0" / "replies_r0.jsonl")
    n = Counter(r["task_id"] for r in replies_r0)
    a0_pass = Counter(g["task_id"] for g in _jsonl(out / "a0" / "grades_r0.jsonl") if g["status"] == "pass")

    first_pass: dict[tuple[str, int], int] = {}
    no_code = Counter()
    for r in range(k):
        no_code[r] = sum(not x["has_code"] for x in _jsonl(out / "a1" / f"replies_r{r}.jsonl"))
        for g in _jsonl(out / "a1" / f"grades_r{r}.jsonl"):
            if g["status"] == "pass":
                first_pass.setdefault(_sample_of(g["episode"]), r)
    a1_pass = Counter(task_id for task_id, _ in first_pass)

    print(f"{'task':40s} {'n':>3s} {'A0 c':>5s} {'A0 pass@1':>9s} {f'A0 pass@{k}':>9s} {f'A1 any/{k}':>9s}  new passes by round")
    by_family = defaultdict(lambda: [0, 0.0, 0.0, 0.0])
    by_stratum = defaultdict(lambda: [0, 0.0, 0.0, 0, 0])
    for t in tasks:
        tid = t["task_id"]
        a0_p1, a0_pk = pass_at_k(n[tid], a0_pass[tid], 1), pass_at_k(n[tid], a0_pass[tid], k)
        a1_any = a1_pass[tid] / n[tid] if n[tid] else 0.0
        rounds = Counter(r for (task_id, _), r in first_pass.items() if task_id == tid)
        print(f"{tid:40s} {n[tid]:3d} {a0_pass[tid]:5d} {a0_p1:9.3f} {a0_pk:9.3f} {a1_any:9.3f}  "
              + " ".join(f"r{r}+{c}" for r, c in sorted(rounds.items())))
        agg = by_family[family[tid]]
        agg[0] += 1
        agg[1] += a0_p1
        agg[2] += a0_pk
        agg[3] += a1_any
        c = a0_pass[tid]
        stratum = f"A0 0/{n[tid]}" if c == 0 else f"A0 {n[tid]}/{n[tid]}" if c == n[tid] else "A0 some"
        cell = by_stratum[(family[tid], stratum)]
        cell[0] += 1
        cell[1] += a0_pk
        cell[2] += a1_any
        cell[3] += a1_pass[tid] > 0
        cell[4] += a1_pass[tid] > c

    print(f"\n{'family (mean over tasks)':40s} {'tasks':>5s} {'A0 pass@1':>9s} {f'A0 pass@{k}':>9s} {f'A1 any/{k}':>9s} {'delta':>7s}")
    for fam, (count, p1, pk, any_k) in sorted(by_family.items()):
        print(f"{fam:40s} {count:5d} {p1 / count:9.3f} {pk / count:9.3f} {any_k / count:9.3f} {(any_k - pk) / count:+7.3f}")
    print(f"\n{'family, A0 stratum (mean over tasks)':40s} {'tasks':>5s} {f'A0 pass@{k}':>9s} {f'A1 any/{k}':>9s} {'delta':>7s}"
          f" {'A1 any pass':>11s} {'A1 > A0 c':>9s}")
    for (fam, stratum), (count, pk, any_k, solved, more) in sorted(by_stratum.items()):
        print(f"{fam + ', ' + stratum:40s} {count:5d} {pk / count:9.3f} {any_k / count:9.3f} {(any_k - pk) / count:+7.3f}"
              f" {solved:11d} {more:9d}")
    print("\nA1 replies without a gradeable kernel, by round: "
          + " ".join(f"r{r}={no_code[r]}" for r in range(k)))


if __name__ == "__main__":
    main()
