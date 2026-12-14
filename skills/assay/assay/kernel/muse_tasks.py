"""Muse Spark's `muse_bf16_proj` as grader tasks, one per layer: the decode and verify projections y = x @ W.T at the
layer shapes the challenge's submissions name, with m drawn from 1 to 256 so ragged batches count too. The eager
baseline is cuBLAS, a hard baseline. The router keeps fp32 weights and output, and eager's
fp32 matmul here is full precision, so a TF32 dot fails it.
`python -m assay.kernel.muse_tasks out.jsonl`."""

import json
import sys

from assay.kernel.task import ShapeFamily, Task

# layer: (n, k), from the (layer, m, n, k) tuples Muse submissions hard-code
LAYERS = {"qkv_gate": (2304, 8192), "pooler": (4096, 8192), "unpooler": (8192, 4096), "o": (8192, 1024), "router": (256, 8192)}
VISIBLE_M = (1, 16, 128)

INPUTS = """
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    m, n, k = shape["m"], shape["n"], shape["k"]
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=g)
    w = torch.randn(n, k, device="cuda", dtype=torch.float32, generator=g) / k ** 0.5
    return (x, w if WEIGHT_FP32 else w.to(torch.bfloat16))
"""

REFERENCE_BF16 = """
import torch

def reference(x, w):
    return x @ w.T
"""

REFERENCE_FP32 = """
import torch

def reference(x, w):
    return x.to(w.dtype) @ w.T
"""


def _task(layer: str) -> Task:
    n, k = LAYERS[layer]
    fp32 = layer == "router"
    return Task(
        task_id=f"muse-bf16-proj-{layer}",
        family="skinny_gemm",
        entry="proj",
        signature="(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor",
        reference_src=REFERENCE_FP32 if fp32 else REFERENCE_BF16,
        inputs_src=INPUTS.replace("WEIGHT_FP32", str(fp32)),
        shapes=ShapeFamily({"m": (1, 256), "n": (n, n), "k": (k, k)}),
        visible=tuple({"m": m, "n": n, "k": k} for m in VISIBLE_M),
        dtypes=("float32",) if fp32 else ("bfloat16",),
        notes=(
            f"Muse Spark {layer} projection: x is [m, {k}] bfloat16, w is [{n}, {k}] "
            + ("float32; the output is float32 at full fp32 accuracy (a TF32 dot is not accurate enough)." if fp32 else "bfloat16; output bfloat16.")
        ),
        extra={"source": "paradigmxyz/muse-spark-open-kernel-challenge", "problem": "muse_bf16_proj", "layer": layer},
    )


TASKS = [_task(layer) for layer in LAYERS]


if __name__ == "__main__":
    with open(sys.argv[1], "w", encoding="utf-8") as out:
        for task in TASKS:
            out.write(json.dumps(Task.from_json(task.to_json()).to_json()) + "\n")
