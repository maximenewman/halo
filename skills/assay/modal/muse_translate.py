"""Muse option (b): a teacher translates winning `muse_bf16_proj` Triton submissions into Helion, one layer per
episode, through the grader's own tools. Every episode is kept with its grader records. A row counts as kept when
its submitted kernel passes `grade` on hidden shapes.

    python skills/assay/modal/muse_translate.py --episodes 25 --out /home/saad/Halo/data/muse/pilot

Needs OPENROUTER_API_KEY in the environment and the deployed `assay-kernel-grader` service. Muse shards are read
from --muse (parquet files)."""

import argparse
import glob
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from assay.kernel.controls import PROJ  # noqa: E402
from assay.kernel.muse_tasks import TASKS  # noqa: E402
from teacher_loop import MAX_TOOL_CALLS, run_episode  # noqa: E402

MAX_MUSE_CHARS = 12000

SYSTEM = f"""You write Helion kernels for an NVIDIA H100. Helion is PyTorch's tile DSL that compiles to Triton.

Rules the grader enforces before running anything:
- The file imports only torch, helion, helion.language as hl, math, typing.
- It defines exactly one `@helion.kernel` function with the required name. Module level holds only imports and constants.
- Host code (outside `for ... in hl.tile(...)` or `hl.grid(...)`) only reads sizes, shapes, dtypes and strides, allocates
  outputs (torch.empty, empty_like, zeros, full) and calls hl.register_block_size / hl.register_tunable / hl.specialize.
  Every op that reads an input runs inside a device loop.
- No raw Triton (hl.inline_triton, hl.triton_kernel), no torch.ops, torch.cuda, torch.compile, file or clock access.
- Decorator keywords allowed: config, configs, static_shapes, dot_precision ("tf32", "tf32x3", "ieee"), ignore_warnings,
  index_dtype. The grader turns autotuning off: you choose the config.

Helion basics: `for tile_m, tile_n in hl.tile([m, n]):` launches one program per tile; index tensors with tiles
(x[tile_m, tile_k]); `hl.zeros([tile_m, tile_n], dtype=torch.float32)` makes an accumulator; a nested `for tile_k in
hl.tile(k):` loops inside a program; torch ops (torch.addmm, hl.dot, torch.sum, casts) run on tiles; hl.atomic_add(out,
[tile_m, tile_n], value) adds into global memory (split-K). Config fields: block_sizes (one per hl.tile dimension, in
order of appearance), num_warps, num_stages, indexing ("pointer", "block_ptr", "tensor_descriptor"), pid_type ("flat",
"xyz", "persistent_blocked", "persistent_interleaved"), l2_groupings, loop_orders, range_unroll_factors, range_num_stages.

A correct but untuned example for y = x @ w.T:
```python
{PROJ.strip()}
```

Tools: `compile`, `test` (visible shapes, correctness), `bench` (visible shapes, correctness then paired timing
against the PyTorch eager reference), `submit` (final answer, graded on hidden shapes from the same family: correct
first, then faster). Each takes the whole kernel file as `kernel_src` and an optional `config` object. You have at most
{MAX_TOOL_CALLS} tool calls; call `submit` once with your best kernel."""


def load_rows(pattern: str, count: int, seed: int) -> list[dict]:
    """Winning bf16_proj runs short enough to fit a prompt, one per participant, shortest first then sampled."""
    best: dict[str, dict] = {}
    for path in sorted(glob.glob(pattern)):
        table = pq.read_table(
            path,
            columns=["run_id", "github_login", "problem", "speedup", "code"],
            filters=[("problem", "=", "muse_bf16_proj")],
        )
        for row in table.to_pylist():
            if row["speedup"] and row["speedup"] > 1.05 and len(row["code"]) <= MAX_MUSE_CHARS:
                held = best.get(row["github_login"])
                if held is None or row["speedup"] > held["speedup"]:
                    best[row["github_login"]] = row
    rows = sorted(best.values(), key=lambda r: r["run_id"])
    random.Random(seed).shuffle(rows)
    return rows[:count]


def episode(index: int, row: dict, task, grader, model: str) -> dict:
    prompt = (
        f"{task.prompt_spec()}\n\n{task.notes}\n\nThe kernel must be named `{task.entry}`. Below is a winning Triton "
        f"submission to the Muse Spark challenge for these projections (all layers; yours is `{task.extra['layer']}`). "
        f"Translate its idea into Helion for this one layer, keep it correct on every m in 1..256, and make it fast.\n\n"
        f"```python\n{row['code']}\n```"
    )
    result = run_episode(
        SYSTEM, prompt, task, grader, model, language="helion", seed=10_000 + index, tag=f"muse-pilot/{index}"
    )
    final = result["final"]
    return {
        "index": index,
        "run_id": row["run_id"],
        "muse_speedup": row["speedup"],
        "task_id": task.task_id,
        "model": model,
        "kept": bool(final and final["status"] == "pass"),
        **result,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=25)
    parser.add_argument("--out", required=True)
    parser.add_argument("--muse", default="/home/saad/Halo/data/muse/kernels/*.parquet")
    parser.add_argument("--model", default="openai/gpt-oss-120b")
    parser.add_argument("--parallel", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.muse, args.episodes, args.seed)
    grader = modal.Cls.from_name("assay-kernel-grader", "Grader")()
    jobs = [(i, row, TASKS[i % len(TASKS)]) for i, row in enumerate(rows)]
    with ThreadPoolExecutor(args.parallel) as pool, open(out / "episodes.jsonl", "a", encoding="utf-8") as sink:
        for result in pool.map(lambda job: episode(*job, grader, args.model), jobs):
            sink.write(json.dumps(result) + "\n")
            sink.flush()
            t = (result["final"] or {}).get("timing") or {}
            sys.stdout.write(
                f"{result['index']:3d} {result['task_id']:28s} kept={result['kept']!s:5s} speedup={t.get('speedup')} "
                f"calls={len(result['records'])} cost=${result['usage']['cost']:.3f}\n"
            )
            sys.stdout.flush()


if __name__ == "__main__":
    main()
