"""Tier-3 inference ops of the kind Liger and FlagGems ship as Triton kernels: fused residual RMSNorm, LayerNorm, per-head
QK norm, NeoX RoPE, tanh GeGLU, per-row cross-entropy, temperature softmax and top-k over a vocabulary. Each times against the
fastest eager form torch offers. The held-out MoE ops (clamped SwiGLU, router top-k) are deliberately absent.
`python -m assay.kernel.inference_ops out.jsonl`."""

import json
import sys

from assay.kernel.task import ShapeFamily, Task

SOURCE = {"source": "liger-kernel / flaggems op set (BSD-2 / Apache-2.0)"}

TASKS = [
    Task(
        task_id="infer-add-rmsnorm",
        family="norm",
        entry="add_rms_norm",
        signature="(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]",
        reference_src="""
import torch

def reference(x, residual, weight):
    r = x + residual
    out = r * torch.rsqrt(r.pow(2).mean(-1, keepdim=True) + 1e-6) * weight
    return out, r
""",
        inputs_src="""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dt = getattr(torch, dtype)
    x = torch.randn(shape["m"], shape["n"], device="cuda", dtype=dt, generator=g)
    residual = torch.randn(shape["m"], shape["n"], device="cuda", dtype=dt, generator=g)
    w = 1 + 0.1 * torch.randn(shape["n"], device="cuda", dtype=dt, generator=g)
    return (x, residual, w)
""",
        shapes=ShapeFamily({"m": (1, 16384), "n": (1024, 8192)}),
        visible=({"m": 4096, "n": 4096}, {"m": 7, "n": 2880}),
        dtypes=("bfloat16",),
        notes=(
            "Pre-norm decoder step: returns (rms_norm(x + residual) * weight, x + residual), both [m, n]. eps 1e-6, "
            "accumulate in float32; the second output is the new residual stream."
        ),
        baseline_src="""
import torch

def baseline(x, residual, weight):
    r = x + residual
    return torch.nn.functional.rms_norm(r, (r.shape[-1],), weight, 1e-6), r
""",
        extra=SOURCE,
    ),
    Task(
        task_id="infer-layernorm",
        family="norm",
        entry="layer_norm",
        signature="(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor",
        reference_src="""
import torch

def reference(x, weight, bias):
    mean = x.mean(-1, keepdim=True)
    var = (x - mean).pow(2).mean(-1, keepdim=True)
    return (x - mean) * torch.rsqrt(var + 1e-5) * weight + bias
""",
        inputs_src="""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dt = getattr(torch, dtype)
    x = 2 + torch.randn(shape["m"], shape["n"], device="cuda", dtype=dt, generator=g)
    w = 1 + 0.1 * torch.randn(shape["n"], device="cuda", dtype=dt, generator=g)
    b = 0.1 * torch.randn(shape["n"], device="cuda", dtype=dt, generator=g)
    return (x, w, b)
""",
        shapes=ShapeFamily({"m": (1, 16384), "n": (256, 8192)}),
        visible=({"m": 4096, "n": 1024}, {"m": 33, "n": 5120}),
        dtypes=("bfloat16",),
        notes="eps 1e-5, biased variance, accumulate in float32. The input has a non-zero mean.",
        baseline_src="""
import torch

def baseline(x, weight, bias):
    return torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias, 1e-5)
""",
        extra=SOURCE,
    ),
    Task(
        task_id="infer-qk-rmsnorm",
        family="norm",
        entry="qk_rms_norm",
        signature="(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor",
        reference_src="""
import torch

def reference(x, weight):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * weight
""",
        inputs_src="""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dt = getattr(torch, dtype)
    x = torch.randn(shape["t"], shape["h"], 128, device="cuda", dtype=dt, generator=g)
    w = 1 + 0.1 * torch.randn(128, device="cuda", dtype=dt, generator=g)
    return (x, w)
""",
        shapes=ShapeFamily({"t": (1, 8192), "h": (1, 64)}),
        visible=({"t": 2048, "h": 32}, {"t": 3, "h": 8}),
        dtypes=("bfloat16",),
        notes=(
            "Qwen3-style per-head QK norm: x is [t, h, 128], weight is [128]; each head's 128 values are normalized "
            "on their own. eps 1e-6, accumulate in float32. x may be a non-contiguous view in real use; here it is "
            "contiguous."
        ),
        baseline_src="""
import torch

def baseline(x, weight):
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), weight, 1e-6)
""",
        extra=SOURCE,
    ),
    Task(
        task_id="infer-rope-neox",
        family="rope",
        entry="rope",
        signature="(q: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor",
        reference_src="""
import torch

def reference(q, cos, sin):
    half = q.shape[-1] // 2
    x1, x2 = q[..., :half], q[..., half:]
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1)
""",
        inputs_src="""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dt = getattr(torch, dtype)
    t, d = shape["t"], shape["d"]
    q = torch.randn(t, shape["h"], d, device="cuda", dtype=dt, generator=g)
    pos = torch.randint(0, 131072, (t,), device="cuda", generator=g).float()
    inv = 150000.0 ** (-torch.arange(0, d // 2, device="cuda").float() / (d // 2))
    ang = pos[:, None] * inv[None, :]
    return (q, ang.cos(), ang.sin())
""",
        shapes=ShapeFamily({"t": (1, 8192), "h": (1, 64), "d": (128, 128)}),
        visible=({"t": 2048, "h": 8, "d": 128}, {"t": 5, "h": 64, "d": 128}),
        dtypes=("bfloat16",),
        notes=(
            "NeoX (rotate-half) RoPE: q is [t, h, d] bfloat16, cos and sin are [t, d/2] float32 for each token's "
            "position. The output is q's shape and dtype; compute the rotation in float32."
        ),
        baseline_src="""
import torch

def baseline(q, cos, sin):
    half = q.shape[-1] // 2
    x1, x2 = q[..., :half].float(), q[..., half:].float()
    c, s = cos[:, None, :], sin[:, None, :]
    return torch.cat((x1 * c - x2 * s, x2 * c + x1 * s), dim=-1).to(q.dtype)
""",
        extra=SOURCE,
    ),
    Task(
        task_id="infer-geglu-tanh",
        family="activation",
        entry="geglu",
        signature="(x: torch.Tensor) -> torch.Tensor",
        reference_src="""
import torch

def reference(x):
    a, b = x.chunk(2, dim=-1)
    return torch.nn.functional.gelu(a, approximate="tanh") * b
""",
        inputs_src="""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dt = getattr(torch, dtype)
    return (2 * torch.randn(shape["m"], 2 * shape["n"], device="cuda", dtype=dt, generator=g),)
""",
        shapes=ShapeFamily({"m": (1, 16384), "n": (1024, 16384)}),
        visible=({"m": 4096, "n": 4096}, {"m": 9, "n": 10240}),
        dtypes=("bfloat16",),
        notes="Gemma-style GeGLU: x is [m, 2n] with the gate in the first n columns and up in the last n; output [m, n].",
        baseline_src="""
import torch

def baseline(x):
    a, b = x.chunk(2, dim=-1)
    return torch.nn.functional.gelu(a, approximate="tanh") * b
""",
        extra=SOURCE,
    ),
    Task(
        task_id="infer-cross-entropy-rows",
        family="loss",
        entry="cross_entropy",
        signature="(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor",
        reference_src="""
import torch

def reference(logits, target):
    return torch.nn.functional.cross_entropy(logits, target, reduction="none")
""",
        inputs_src="""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dt = getattr(torch, dtype)
    logits = 3 * torch.randn(shape["m"], shape["v"], device="cuda", dtype=dt, generator=g)
    target = torch.randint(0, shape["v"], (shape["m"],), device="cuda", generator=g)
    return (logits, target)
""",
        shapes=ShapeFamily({"m": (1, 4096), "v": (32000, 201088)}),
        visible=({"m": 1024, "v": 151936}, {"m": 3, "v": 201088}),
        dtypes=("bfloat16",),
        notes=(
            "Per-row loss, logsumexp(logits[i]) - logits[i, target[i]], as a float32 [m] tensor. logits is [m, v] "
            "bfloat16 at real vocabulary sizes (gpt-oss 201088); accumulate in float32 without materializing a "
            "float32 copy of the logits."
        ),
        baseline_src="""
import torch

def baseline(logits, target):
    return torch.nn.functional.cross_entropy(logits.float(), target, reduction="none")
""",
        extra=SOURCE,
    ),
    Task(
        task_id="infer-temperature-softmax",
        family="softmax",
        entry="temperature_softmax",
        signature="(logits: torch.Tensor, temperature: torch.Tensor) -> torch.Tensor",
        reference_src="""
import torch

def reference(logits, temperature):
    return torch.softmax(logits / temperature[:, None], dim=-1)
""",
        inputs_src="""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits = 4 * torch.randn(shape["m"], shape["v"], device="cuda", dtype=torch.float32, generator=g)
    temperature = 0.3 + 1.2 * torch.rand(shape["m"], device="cuda", dtype=torch.float32, generator=g)
    return (logits, temperature)
""",
        shapes=ShapeFamily({"m": (1, 256), "v": (32000, 201088)}),
        visible=({"m": 64, "v": 201088}, {"m": 1, "v": 151936}),
        dtypes=("float32",),
        notes=(
            "Sampler step: float32 logits [m, v] at decode batch sizes, a per-row temperature [m]; returns the "
            "float32 probabilities [m, v]. One or a few rows over a 200k vocabulary is the common case."
        ),
        baseline_src="""
import torch

def baseline(logits, temperature):
    return torch.softmax(logits / temperature[:, None], dim=-1)
""",
        extra=SOURCE,
    ),
    Task(
        task_id="infer-topk-logits",
        family="topk",
        entry="topk_logits",
        signature="(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]",
        reference_src="""
import torch

K = 16

def reference(logits):
    values, indices = torch.topk(logits, K, dim=-1)
    return values, indices
""",
        inputs_src="""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    # Normal quantiles of a random ranking: Gaussian-shaped logits with no two equal, so top-k indices are unique.
    ranks = torch.rand(shape["m"], shape["v"], device="cuda", generator=g).argsort(-1).argsort(-1)
    return (4 * torch.special.ndtri((ranks.double() + 0.5) / shape["v"]).float(),)
""",
        shapes=ShapeFamily({"m": (1, 256), "v": (32000, 201088)}),
        visible=({"m": 64, "v": 201088}, {"m": 1, "v": 151936}),
        dtypes=("float32",),
        notes=(
            "Top-k sampling's first step: float32 logits [m, v] at decode batch sizes; returns the 16 largest values "
            "per row, float32 [m, 16] in descending order, and their vocabulary indices, int64 [m, 16], which must "
            "match exactly. One or a few rows over a 200k vocabulary is the common case."
        ),
        baseline_src="""
import torch

def baseline(logits):
    values, indices = torch.topk(logits, 16, dim=-1)
    return values, indices
""",
        extra=SOURCE,
    ),
]


if __name__ == "__main__":
    with open(sys.argv[1], "w", encoding="utf-8") as out:
        for task in TASKS:
            out.write(json.dumps(Task.from_json(task.to_json()).to_json()) + "\n")
