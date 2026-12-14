"""Zero-shot probe: a model writes kernels in Helion, Triton or CUDA for domain tasks and an LLM-op control, one
reply per sample, graded with `bench` by the deployed `assay-kernel-grader`. Shows where a model falters, by domain
and by language, before either is chosen.

    python skills/assay/modal/domain_probe.py --out /home/saad/Halo/data/logs/language-probe.jsonl

Needs OPENROUTER_API_KEY in the environment."""

import argparse
import json
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from assay.kernel.domain_tasks import STENCIL_TIERS  # noqa: E402
from assay.kernel.domain_tasks import TASKS as DOMAIN_TASKS  # noqa: E402
from assay.kernel.seed_tasks import TASKS as SEED_TASKS  # noqa: E402
from assay.kernel.task import Task  # noqa: E402
from teacher_loop import OPENROUTER  # noqa: E402

PROBE_TASKS = (
    "stencil-heat2d-1step", "stencil-heat3d-7pt", "stencil-heat2d-2step", "stencil-heat2d-4step", "stencil-heat2d-8step",
    "stencil-acoustic2d-r4",
    "lbm-d2q9-step", "poisson-redblack-sweep", "field-ntt-1024", "gptoss-rmsnorm",
)
CODE_BLOCK = re.compile(r"```(?:python|py|cuda|cu|cpp|c\+\+)?\n(.*?)```", re.S)
SHARED = (
    "You write GPU kernels for an NVIDIA H100 (sm_90). A grader checks your kernel against the PyTorch reference on "
    "hidden shapes from the stated family, then times it against the reference. Inputs are contiguous CUDA tensors. "
    "Answer with the complete file in one fenced code block."
)
PRIMERS = {
    "helion": SHARED + """

Language: Helion (PyTorch's tile DSL, `import helion`, `import helion.language as hl`).
- Exactly one `@helion.kernel()` function with the required name; the config class is `helion.Config` (there is no
  `hl.Config` and no `helion.config`); optional: `@helion.kernel(config=helion.Config(block_sizes=[...]))`, one block
  size per hl.tile dimension.
- Host code (outside the device loops) only reads sizes (`x.size()`, `x.shape`), allocates outputs (torch.empty,
  empty_like, zeros) and may `.view` an input. Every op that reads an input runs inside `for ... in hl.tile(...)`.
- `for tile_m, tile_n in hl.tile([m, n]):` gives Tile objects. Index tensors with tiles (`x[tile_m, tile_n]`). Do not do
  arithmetic on a Tile; use `tile_m.index` (a tensor of row indices) for offsets, e.g. neighbours via
  `x[torch.clamp(tile_m.index - 1, min=0), tile_n]`. Masks come from comparisons on `.index`.
- Reductions over a dimension: a nested `for tile_k in hl.tile(k):` with an `hl.zeros([...], dtype=torch.float32)`
  accumulator, or a torch reduction over a full `:` dimension.
- Allowed imports: torch, helion, helion.language, math. No torch.ops, torch.cuda, hl.inline_triton.""",
    "triton": SHARED + """

Language: Triton (`import triton`, `import triton.language as tl`).
- Write one or more `@triton.jit` kernels plus a plain Python launcher function with the required name.
- The launcher only reads sizes (`x.shape`, `x.numel()`, `x.stride()`), allocates outputs (torch.empty, empty_like,
  zeros), computes grids with `triton.cdiv`, and launches kernels `kernel[grid](...)`, several times or in a loop if
  needed. No torch compute on the host: no torch ops, arithmetic or indexing on tensors outside a kernel.
- Allowed imports: torch, triton, triton.language, math.""",
    "cuda": SHARED + """

Language: CUDA C++ (compiled with torch's load_inline, nvcc -O3 -arch=sm_90). Write a ```cuda block, not Python.
- A host function `torch::Tensor <name>(torch::Tensor a, ...)` with the required name and argument order, returning
  the output tensor. It only allocates (torch::empty, torch::empty_like, torch::zeros), reads sizes (`a.size(0)`,
  `a.numel()`), and launches your `__global__` kernels on the current stream:
  `my_kernel<<<grid, block, smem, at::cuda::getCurrentCUDAStream()>>>(a.data_ptr<float>(), ...)`.
- Includes allowed: torch/extension.h, ATen/cuda/CUDAContext.h, cuda_runtime.h, cuda_fp16.h, cuda_bf16.h,
  cooperative_groups.h, cuda/pipeline, mma.h, cstdint, cmath. No ATen ops on the host, no cuBLAS/cuDNN/CUTLASS/thrust/cub,
  no streams, events or device syncs. float32 tensors use data_ptr<float>(), int64 use data_ptr<int64_t>().""",
    "nvrtc": SHARED + """

Language: CUDA C++ kernels compiled at runtime with NVRTC, launched from a small Python launcher. Write Python.
- Put the CUDA source in a module-level string and compile each kernel once at module level:
  `K = kernelrt.compile(SOURCE, "my_kernel")`, optionally with `options=["--use_fast_math", "-maxrregcount=64",
  "-DTILE=32"]`. Declare kernels `extern "C" __global__ void my_kernel(...)`.
  NVRTC has no host headers: you may include cuda_fp16.h, cuda_bf16.h and cuda/std/* headers only; no torch headers.
- The launcher function (the required name) only reads sizes (`x.shape`, `x.numel()`), allocates outputs
  (torch.empty, empty_like, zeros), does integer size math, and launches:
  `kernelrt.launch(K, grid=(gx, gy, gz), block=(bx, by, bz), args=(t1, t2, n), shared_mem=bytes)`.
  Arguments are converted to the C types your kernel signature declares: pass tensors (or `t.data_ptr()`) for
  pointer parameters (float32 -> `float*`, int64 -> `long long*`) and plain Python numbers for scalars. Launch several
  kernels, or launch in a loop, if needed.
- No torch compute on the host. Allowed imports: torch, math, kernelrt.""",
}


def cuda_signature(task) -> str:
    names = re.findall(r"(\w+)\s*:", task.signature.split("->")[0])
    return f"torch::Tensor {task.entry}({', '.join(f'torch::Tensor {n}' for n in names)})"


def prompt(task, language: str) -> str:
    signature = cuda_signature(task) if language == "cuda" else f"{task.entry}{task.signature}"
    return (
        f"Task {task.task_id}: write a {language} kernel `{signature}` equal to this PyTorch reference.\n\n"
        f"{task.reference_src.strip()}\n\nShapes: {task.shapes.describe()}. Dtypes: {', '.join(task.dtypes)}.\n\n"
        f"{task.notes}"
    )


def ask(system: str, user: str, model: str) -> tuple[str, float]:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "reasoning": {"effort": "medium"},
        "max_tokens": 16000,
        "usage": {"include": True},
    }
    request = urllib.request.Request(
        OPENROUTER,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}", "Content-Type": "application/json"},
    )
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=600) as response:
                reply = json.loads(response.read())
            return reply["choices"][0]["message"].get("content") or "", (reply.get("usage") or {}).get("cost") or 0.0
        except Exception:  # noqa: BLE001  (network errors retry; a third failure scores as no code)
            if attempt == 2:
                return "", 0.0
    return "", 0.0


def sample(task, language: str, index: int, grader, model: str) -> dict:
    text, cost = ask(PRIMERS[language], prompt(task, language), model)
    blocks = CODE_BLOCK.findall(text)
    row = {"task": task.task_id, "language": language, "i": index, "cost": cost}
    if not blocks:
        return {**row, "status": "no_code"}
    request = {"op": "bench", "task_id": task.task_id, "kernel_src": blocks[-1], "language": language}
    try:
        record = grader.grade.remote(task.to_json(), request)
    except Exception as error:  # noqa: BLE001  (a grader crash is recorded, never fatal to the probe)
        record = {"status": "grader_error", "reason": str(error)[-300:]}
    timing = record.get("timing") or {}
    return {
        **row,
        "status": record.get("status"),
        "speedup": timing.get("speedup"),
        "vs_compile": [s.get("vs_compile") for s in timing.get("shapes", [])],
        "roofline_pct": [s.get("dram_roofline_pct") for s in timing.get("shapes", [])],
        "compile_s": record.get("compile_s"),
        "error": (record.get("error") or record.get("reason") or "")[-400:],
        "violations": record.get("violations"),
        "kernel_src": blocks[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="openai/gpt-oss-20b")
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--languages", default="helion,triton,cuda,nvrtc")
    parser.add_argument("--tasks-file", help="probe the tasks in a Task JSONL instead of PROBE_TASKS")
    parser.add_argument("--family", help="with --tasks-file: keep tasks of this family only")
    parser.add_argument("--split", help="with --tasks-file: keep tasks of this split only")
    args = parser.parse_args()
    if args.tasks_file:
        lines = Path(args.tasks_file).read_text(encoding="utf-8").splitlines()
        tasks = [Task.from_json(json.loads(line)) for line in lines if line.strip()]
        tasks = [t for t in tasks if args.family in (None, t.family) and args.split in (None, t.split)]
    else:
        by_id = {t.task_id: t for t in DOMAIN_TASKS + STENCIL_TIERS + SEED_TASKS}
        tasks = [by_id[t] for t in PROBE_TASKS]
    grader = modal.Cls.from_name("assay-kernel-grader", "Grader")()
    jobs = [(task, lang, i) for task in tasks for lang in args.languages.split(",") for i in range(args.samples)]
    with ThreadPoolExecutor(12) as pool, open(args.out, "w", encoding="utf-8") as sink:
        for row in pool.map(lambda job: sample(*job, grader, args.model), jobs):
            sink.write(json.dumps(row) + "\n")
            sink.flush()
            sys.stdout.write(f"{row['task']} {row['language']} {row['i']} {row['status']} {row.get('speedup')}\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
