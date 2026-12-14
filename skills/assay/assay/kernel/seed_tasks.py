"""Seed tasks from gpt-oss-20b's own shapes (hidden 2880, 32 experts top-4, clamped SwiGLU), written by hand so the
grader has known-answer tasks before the task generator lands. `python -m assay.kernel.seed_tasks out.jsonl`."""

import json
import sys

from assay.kernel.task import ShapeFamily, Task

INPUTS_2D = """
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dt = getattr(torch, dtype)
    return (torch.randn(shape["m"], shape["n"], device="cuda", dtype=dt, generator=g),)
"""

TASKS = [
    Task(
        task_id="gptoss-rmsnorm",
        family="norm",
        entry="rms_norm",
        signature="(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor",
        reference_src='''
import torch

def reference(x, weight):
    xf = x.float() if x.dtype != torch.float64 else x
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5) * weight.to(xf.dtype)
    return out.to(x.dtype)
''',
        inputs_src="""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dt = getattr(torch, dtype)
    x = torch.randn(shape["m"], shape["n"], device="cuda", dtype=dt, generator=g)
    w = 1 + 0.1 * torch.randn(shape["n"], device="cuda", dtype=dt, generator=g)
    return (x, w)
""",
        shapes=ShapeFamily({"m": (1, 16384), "n": (2880, 2880)}),
        visible=({"m": 4096, "n": 2880}, {"m": 37, "n": 2880}),
        dtypes=("bfloat16",),
        notes="eps 1e-5, accumulate in float32",
        baseline_src="""
import torch

def baseline(x, weight):
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), weight, 1e-5)
""",
    ),
    Task(
        task_id="gptoss-softmax",
        family="softmax",
        entry="softmax",
        signature="(x: torch.Tensor) -> torch.Tensor",
        reference_src="""
import torch

def reference(x):
    return torch.softmax(x, dim=-1)
""",
        inputs_src=INPUTS_2D,
        shapes=ShapeFamily({"m": (1, 8192), "n": (32, 8192)}),
        visible=({"m": 8192, "n": 4096}, {"m": 300, "n": 1000}),
        dtypes=("bfloat16",),
        baseline_src="""
import torch

def baseline(x):
    return torch.softmax(x, dim=-1)
""",
    ),
    Task(
        task_id="gptoss-swiglu-clamped",
        family="activation",
        entry="swiglu",
        signature="(gate_up: torch.Tensor) -> torch.Tensor",
        # transformers' GptOssExperts activation, verbatim: gate and up interleaved in one tensor.
        reference_src="""
import torch

def reference(gate_up):
    gate, up = gate_up[..., ::2], gate_up[..., 1::2]
    gate = gate.clamp(min=None, max=7.0)
    up = up.clamp(min=-7.0, max=7.0)
    glu = gate * torch.sigmoid(gate * 1.702)
    return (up + 1) * glu
""",
        inputs_src="""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dt = getattr(torch, dtype)
    return (4 * torch.randn(shape["m"], 2 * shape["n"], device="cuda", dtype=dt, generator=g),)
""",
        shapes=ShapeFamily({"m": (1, 16384), "n": (2880, 2880)}),
        visible=({"m": 4096, "n": 2880}, {"m": 5, "n": 2880}),
        dtypes=("bfloat16",),
        notes=(
            "gpt-oss expert activation: gate_up is [m, 2n] with gate at even and up at odd columns; the output is "
            "[m, n]. Clamp limit 7.0, alpha 1.702. Eager-forward margin only: vLLM fuses this into its MoE GEMM."
        ),
        baseline_src="""
import torch

def baseline(gate_up):
    gate, up = gate_up[..., ::2], gate_up[..., 1::2]
    gate = gate.clamp(max=7.0)
    up = up.clamp(min=-7.0, max=7.0)
    return (up + 1) * (gate * torch.sigmoid(gate * 1.702))
""",
    ),
    Task(
        task_id="small-add",
        family="elementwise",
        entry="add",
        signature="(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor",
        reference_src="""
def reference(x, y):
    return x + y
""",
        inputs_src="""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dt = getattr(torch, dtype)
    return tuple(torch.randn(shape["n"], device="cuda", dtype=dt, generator=g) for _ in range(2))
""",
        shapes=ShapeFamily({"n": (1024, 131072)}),
        visible=({"n": 65536},),
        dtypes=("bfloat16",),
        notes="a launch-bound task, for the small-kernel batching path",
    ),
]


if __name__ == "__main__":
    with open(sys.argv[1], "w", encoding="utf-8") as out:
        for task in TASKS:
            out.write(json.dumps(Task.from_json(task.to_json()).to_json()) + "\n")
