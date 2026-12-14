"""Lane A's warm-up SFT rows: the teacher (gpt-oss-120b on OpenRouter) writes Triton kernels for tier-3 tasks through
the grader's tools (`teacher_loop`), on the census's own system primer and card (task block, regime block when the task
has one, Triton API reference). Episodes run under KernelEnvironment's rules for the `timing` arm: its system prompt
(`assay.kernel.prompting`), `train` timing and a `bench` budget of 3. Every episode is written with its grader
records; a row is kept when its final kernel passes `grade` on hidden shapes at a speedup of at least --min-speedup.

    python skills/assay/modal/teacher_rows.py --tasks assay.kernel.muse_attention,assay.kernel.muse_moe \\
        --episodes-per-task 4 --out /home/saad/Halo/data/teacher/pilot

Needs OPENROUTER_API_KEY in the environment and the deployed `assay-kernel-grader`."""

import argparse
import importlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from assay.kernel.prompting import card, census_constants, system_prompt  # noqa: E402
from teacher_loop import run_episode  # noqa: E402

BENCH_BUDGET = 3  # KernelEnvironment's default bench_budget


def episode(
    task, index: int, system: str, grader, model: str, min_speedup: float, effort: str, provider: str, reference: str
) -> dict:
    result = run_episode(
        system,
        card(task, reference),
        task,
        grader,
        model,
        language="triton",
        seed=20_000 + index,
        tag=f"teacher-rows/{task.task_id}/{index}",
        effort=effort,
        provider=provider,
        timing="train",
        bench_budget=BENCH_BUDGET,
    )
    final = result["final"] or {}
    speedup = (final.get("timing") or {}).get("speedup")
    kept = final.get("status") == "pass" and speedup is not None and speedup >= min_speedup
    return {"task_id": task.task_id, "index": index, "model": model, "kept": kept, "speedup": speedup, **result}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", required=True, help="comma-separated modules, each with a TASKS list")
    parser.add_argument("--episodes-per-task", type=int, default=4)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="openai/gpt-oss-120b")
    parser.add_argument("--parallel", type=int, default=6)
    parser.add_argument("--min-speedup", type=float, default=1.0)
    parser.add_argument("--effort", default="medium", choices=("low", "medium", "high"))
    parser.add_argument("--provider", default=None, help="one OpenRouter upstream, pinned with no fallback")
    parser.add_argument("--card-rules", default=None, help="a text file appended to the card's Triton reference")
    args = parser.parse_args()
    tasks = [t for name in args.tasks.split(",") for t in importlib.import_module(name).TASKS]
    system = system_prompt("timing")
    reference = census_constants()["TRITON_REFERENCE"]
    if args.card_rules:
        reference += "\n\n" + Path(args.card_rules).read_text(encoding="utf-8").strip()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    grader = modal.Cls.from_name("assay-kernel-grader", "Grader")()
    jobs = [(t, i) for t in tasks for i in range(args.episodes_per_task)]
    kept = 0
    with ThreadPoolExecutor(args.parallel) as pool, open(out / "episodes.jsonl", "a", encoding="utf-8") as sink:

        def run(job: tuple) -> dict:
            return episode(
                *job,
                system,
                grader,
                args.model,
                args.min_speedup,
                args.effort,
                args.provider,
                reference,
            )

        for result in pool.map(run, jobs):
            sink.write(json.dumps(result) + "\n")
            sink.flush()
            kept += result["kept"]
            status = (result["final"] or {}).get("status")
            sys.stdout.write(
                f"{result['task_id']:32s} {result['index']:2d} kept={result['kept']!s:5s} final={status} "
                f"speedup={result['speedup']} calls={len(result['records'])} cost=${result['usage']['cost']:.3f}\n"
            )
            sys.stdout.flush()
    sys.stdout.write(f"{kept} of {len(jobs)} episodes kept\n")


if __name__ == "__main__":
    main()
