"""The four task-card variants of the context ablation, each adding one block to the last: (1) reference and
interface, (2) + decode regime and H100 facts, (3) + vLLM's own Triton MoE kernel, (4) + a Triton API reference and
a worked kernel. `python context_cards.py tasks.jsonl prompts.jsonl` (in the vLLM image, which (3) reads)."""

import json
import pathlib
import re
import sys

import vllm

# The probe's system primer for Triton (skills/assay/modal/domain_probe.py), so the rules match the grader's checks.
SYSTEM = (
    "You write GPU kernels for an NVIDIA H100 (sm_90). A grader checks your kernel against the PyTorch reference on "
    "hidden shapes from the stated family, then times it against the reference. Inputs are contiguous CUDA tensors. "
    "Answer with the complete file in one fenced code block.\n\n"
    "Language: Triton (`import triton`, `import triton.language as tl`).\n"
    "- Write one or more `@triton.jit` kernels plus a plain Python launcher function with the required name.\n"
    "- The launcher only reads sizes (`x.shape`, `x.numel()`, `x.stride()`), allocates outputs (torch.empty, "
    "empty_like, zeros), computes grids with `triton.cdiv`, and launches kernels `kernel[grid](...)`, several times or "
    "in a loop if needed. No torch compute on the host: no torch ops, arithmetic or indexing on tensors outside a "
    "kernel.\n"
    "- Allowed imports: torch, triton, triton.language, math."
)

TRITON_REFERENCE = '''Triton reference (Triton 3.x). Use only these forms; other names (tl.matmul, tl.tensor(...), numpy) do not exist.
- Kernel: `@triton.jit` on a function; block sizes are `NAME: tl.constexpr` arguments and must be powers of 2.
- Program ids: `pid = tl.program_id(0)`; a 2D grid adds `tl.program_id(1)`; `tl.num_programs(0)`.
- Offsets: `offs = pid * BLOCK + tl.arange(0, BLOCK)`; 2D tiles by broadcasting: `rows[:, None] * stride + cols[None, :]`.
- Memory: `tl.load(ptr + offs, mask=offs < n, other=0.0)` and `tl.store(ptr + offs, val, mask=offs < n)`; masks are
  boolean tensors of the same shape, combined with `&`.
- Matrix multiply: `acc = tl.dot(a, b, acc)` with a [M, K], b [K, N], every dim at least 16, bf16/fp16 inputs and a
  float32 accumulator from `tl.zeros((M, N), dtype=tl.float32)`. For one row (decode), use
  `tl.sum(x[None, :] * w, axis=1)` instead.
- Math: tl.exp, tl.exp2, tl.log, tl.sqrt, tl.rsqrt, tl.abs, tl.maximum, tl.minimum, tl.where(cond, a, b),
  tl.sigmoid, tl.clamp(x, lo, hi). Reductions: tl.sum, tl.max, tl.min, tl.argmax (each with axis=).
- Types: `x.to(tl.float32)`; dtypes tl.float32, tl.bfloat16, tl.float16, tl.int32, tl.int64, tl.uint8.
  Integer bit ops: `&`, `|`, `>>`, `<<`. Reinterpret bits: `x.to(tl.float32, bitcast=True)`.
- Loops: `for k0 in range(0, K, BLOCK_K):` runs on device; `tl.static_range(N)` unrolls.
- A tensor cannot be indexed by another tensor inside a kernel: gather with `tl.load(ptr + idx)`.
- Launcher: `grid = (triton.cdiv(n, BLOCK),)` then `kernel[grid](x, y, n, x.stride(0), BLOCK=1024)`.

Worked example, a masked tiled linear layer y = x @ w.T + b (x [M, K], w [N, K], contiguous):

```python
import torch
import triton
import triton.language as tl


@triton.jit
def linear_kernel(x_ptr, w_ptr, b_ptr, y_ptr, M, N, K, stride_xm, stride_wn, stride_ym,
                  BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    rm = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(x_ptr + rm[:, None] * stride_xm + rk[None, :], mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        w = tl.load(w_ptr + rn[None, :] * stride_wn + rk[:, None], mask=(rn[None, :] < N) & (rk[:, None] < K), other=0.0)
        acc = tl.dot(x, w, acc)
    acc += tl.load(b_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(y_ptr + rm[:, None] * stride_ym + rn[None, :], acc.to(y_ptr.dtype.element_ty), mask=mask)


def linear(x, w, b):
    M, K = x.shape
    N = w.shape[0]
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    grid = (triton.cdiv(M, 16), triton.cdiv(N, 64))
    linear_kernel[grid](x, w, b, y, M, N, K, x.stride(0), w.stride(0), y.stride(0), BLOCK_M=16, BLOCK_N=64, BLOCK_K=64)
    return y
```'''


def engine_kernel_source() -> str:
    """vLLM's `fused_moe_kernel`, cut from the installed package's source."""
    root = pathlib.Path(vllm.__file__).parent
    for path in sorted(root.rglob("*.py")):
        text = path.read_text(encoding="utf-8", errors="replace")
        match = re.search(r"(@triton\.jit\s*\ndef fused_moe_kernel\(.*?)(?=\n@|\ndef |\nclass )", text, re.S)
        if match:
            return f"# {path.relative_to(root.parent)} (vLLM {vllm.__version__})\n{match.group(1).rstrip()}\n"
    raise SystemExit("fused_moe_kernel not found in the installed vLLM")


def task_block(task: dict) -> str:
    shapes = ", ".join(f"{d} in [{lo}, {hi}]" for d, (lo, hi) in task["shapes"]["dims"].items())
    return (
        f"Task {task['task_id']}: write a triton kernel `{task['entry']}{task['signature']}` equal to this PyTorch "
        f"reference.\n\n{task['reference_src'].strip()}\n\nShapes: {shapes}. Dtypes: {', '.join(task['dtypes'])}.\n\n"
        f"{task['notes']}"
    )


def cards(task: dict, engine: str) -> dict[str, str]:
    blocks = [
        task_block(task),
        task["extra"]["regime"],
        "For reference, the Triton kernel vLLM serves bf16 MoE models with. You may borrow its techniques; your "
        f"kernel must still follow the task's interface and rules.\n\n```python\n{engine}```",
        TRITON_REFERENCE,
    ]
    return {f"v{n}": "\n\n".join(blocks[:n]) for n in range(1, 5)}


def main() -> None:
    engine = engine_kernel_source()
    with open(sys.argv[2], "w", encoding="utf-8") as sink:
        for line in open(sys.argv[1], encoding="utf-8"):
            task = json.loads(line)
            for variant, user in cards(task, engine).items():
                sink.write(json.dumps({"task_id": task["task_id"], "variant": variant, "system": SYSTEM, "user": user}) + "\n")
    print(f"engine kernel: {len(engine.splitlines())} lines")


if __name__ == "__main__":
    main()
