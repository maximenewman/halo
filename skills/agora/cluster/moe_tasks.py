"""gpt-oss-20b MoE tasks (family F1) in the Assay kernel task format, from the router to the full mxfp4 expert layer,
each with the decode-regime text the context ablation's second card block adds. `python moe_tasks.py tasks.jsonl`
(run with skills/assay on PYTHONPATH)."""

import json
import sys

from assay.kernel.seed_tasks import TASKS as SEED_TASKS
from assay.kernel.task import ShapeFamily, Task

H100 = (
    "Hardware: one H100 SXM (sm_90): 132 SMs, HBM3 at 3.35 TB/s, 50 MB L2, up to 228 KB shared memory per SM, "
    "989 TFLOPS dense bf16 on tensor cores. Below about 295 FLOP per byte of weights a kernel waits on memory."
)

ROUTER_REFERENCE = """
import torch

def reference(logits):
    vals, idx = torch.topk(logits, 4, dim=-1)
    return torch.zeros_like(logits).scatter(-1, idx, torch.softmax(vals, dim=-1))
"""

EXPERT_MATH = """
def _experts(x, w13, b13, w2, b2, topk_ids, topk_weights):
    acc = torch.float64 if x.dtype == torch.float64 else torch.float32
    out = torch.zeros(x.shape[0], x.shape[1], dtype=acc, device=x.device)
    xf = x.to(acc)
    for e in topk_ids.unique().tolist():
        rows, slot = (topk_ids == e).nonzero(as_tuple=True)
        gate_up = xf[rows] @ w13[e].to(acc).T + b13[e].to(acc)
        gate, up = gate_up[:, ::2].clamp(max=7.0), gate_up[:, 1::2].clamp(min=-7.0, max=7.0)
        act = (up + 1) * (gate * torch.sigmoid(gate * 1.702))
        y = act @ w2[e].to(acc).T + b2[e].to(acc)
        out.index_add_(0, rows, y * topk_weights[rows, slot].to(acc)[:, None])
    return out.to(x.dtype)
"""

# A dense loop over every expert: no host sync, so the grader can capture it in a CUDA graph.
EXPERT_BASELINE = """
def _dense(x, w13, b13, w2, b2, topk_ids, topk_weights):
    out = torch.zeros(x.shape[0], x.shape[1], dtype=torch.float32, device=x.device)
    for e in range(w13.shape[0]):
        gate_up = x @ w13[e].T + b13[e]
        gate, up = gate_up[:, ::2].clamp(max=7.0), gate_up[:, 1::2].clamp(min=-7.0, max=7.0)
        y = ((up + 1) * (gate * torch.sigmoid(gate * 1.702))) @ w2[e].T + b2[e]
        out += y.float() * (topk_weights * (topk_ids == e)).sum(-1, keepdim=True)
    return out.to(x.dtype)
"""

DEQUANT = """
FP4 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]

def _dequant(blocks, scales, dtype):
    lut = torch.tensor(FP4, dtype=dtype, device=blocks.device)
    vals = torch.stack([lut[(blocks & 0x0F).long()], lut[(blocks >> 4).long()]], dim=-1)
    vals = vals.reshape(*blocks.shape[:-2], blocks.shape[-2] * 32)
    return vals * torch.exp2(scales.to(dtype) - 127).repeat_interleave(32, dim=-1)
"""

ROUTING_INPUTS = """
    ids = torch.rand(t, e, device="cuda", generator=g).topk(k, dim=-1).indices.to(torch.int32)
    weights = torch.softmax(torch.randn(t, k, device="cuda", generator=g), dim=-1)
"""

BF16_INPUTS = (
    """
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dt = getattr(torch, dtype)
    t, h, i, e, k = shape["t"], shape["h"], shape["i"], shape["e"], shape["k"]
    x = torch.randn(t, h, device="cuda", dtype=dt, generator=g)
    w13 = 0.02 * torch.randn(e, 2 * i, h, device="cuda", dtype=dt, generator=g)
    b13 = 0.02 * torch.randn(e, 2 * i, device="cuda", dtype=dt, generator=g)
    w2 = 0.02 * torch.randn(e, h, i, device="cuda", dtype=dt, generator=g)
    b2 = 0.02 * torch.randn(e, h, device="cuda", dtype=dt, generator=g)"""
    + ROUTING_INPUTS
    + "    return (x, w13, b13, w2, b2, ids, weights)\n"
)

MXFP4_INPUTS = (
    """
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dt = getattr(torch, dtype)
    t, h, i, e, k = shape["t"], shape["h"], shape["i"], shape["e"], shape["k"]
    u8 = dict(device="cuda", dtype=torch.uint8, generator=g)
    x = torch.randn(t, h, device="cuda", dtype=dt, generator=g)
    w13_blocks = torch.randint(0, 256, (e, 2 * i, h // 32, 16), **u8)
    w13_scales = torch.randint(118, 123, (e, 2 * i, h // 32), **u8)
    b13 = 0.02 * torch.randn(e, 2 * i, device="cuda", dtype=dt, generator=g)
    w2_blocks = torch.randint(0, 256, (e, h, i // 32, 16), **u8)
    w2_scales = torch.randint(118, 123, (e, h, i // 32), **u8)
    b2 = 0.02 * torch.randn(e, h, device="cuda", dtype=dt, generator=g)"""
    + ROUTING_INPUTS
    + "    return (x, w13_blocks, w13_scales, b13, w2_blocks, w2_scales, b2, ids, weights)\n"
)

EXPERT_SHAPES = ShapeFamily({"t": (1, 128), "h": (2880, 2880), "i": (2880, 2880), "e": (32, 32), "k": (4, 4)})
EXPERT_VISIBLE = ({"t": 1, "h": 2880, "i": 2880, "e": 32, "k": 4}, {"t": 32, "h": 2880, "i": 2880, "e": 32, "k": 4})
LAYOUT = (
    "Layout (gpt-oss): x [t, h]; w13 [e, 2i, h] with gate rows at even and up rows at odd indices; b13 [e, 2i]; "
    "w2 [e, h, i]; b2 [e, h]; topk_ids [t, k] int32, the k distinct experts of each token; topk_weights [t, k] "
    "float32. Output [t, h] in x's dtype."
)


def regime(floor_1: str, floor_32: str, bytes_note: str) -> str:
    return (
        f"Regime: decode, t = 1 to 128 tokens per call, so each expert gets about t * k / e = t / 8 rows: far too "
        f"few for tensor-core tiles to pay, and the kernel is bound by reading weights. {bytes_note} The memory "
        f"floor is about {floor_1} at t = 1 and {floor_32} at t = 32. Read each needed weight once; skip experts "
        f"no token uses.\n{H100}"
    )


def build_tasks() -> list[Task]:
    swiglu = next(t for t in SEED_TASKS if t.task_id == "gptoss-swiglu-clamped")
    router = Task(
        task_id="gptoss-router-topk",
        family="moe-router",
        entry="route",
        signature="(logits: torch.Tensor) -> torch.Tensor",
        reference_src=ROUTER_REFERENCE,
        inputs_src="""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (2 * torch.randn(shape["t"], shape["e"], device="cuda", dtype=getattr(torch, dtype), generator=g),)
""",
        shapes=ShapeFamily({"t": (1, 16384), "e": (32, 32)}),
        visible=({"t": 1, "e": 32}, {"t": 32, "e": 32}, {"t": 4096, "e": 32}),
        dtypes=("float32",),
        notes="gpt-oss router: top-4 of 32 logits per token, softmax over those 4; output [t, 32] float32, zero "
        "outside each token's top 4.",
        baseline_src=ROUTER_REFERENCE.replace("def reference", "def baseline"),
        extra={
            "regime": "Regime: t = 1 to 16384 tokens; at decode t is 1 to 128, so the kernel is tiny and bound by "
            "launch cost (a few microseconds); at prefill it reads t * 32 * 4 bytes.\n" + H100
        },
    )
    swiglu_regime = (
        "Regime: m rows of [2n] in, [m, n] out, purely elementwise and bound by memory: at m = 4096 it moves "
        "about 71 MB, a floor of about 21 us.\n" + H100
    )
    swiglu = Task(**{**swiglu.__dict__, "extra": {**swiglu.extra, "regime": swiglu_regime}})
    bf16 = Task(
        task_id="gptoss-moe-experts-bf16",
        family="moe-experts",
        entry="moe_experts",
        signature="(x, w13, b13, w2, b2, topk_ids, topk_weights) -> torch.Tensor",
        reference_src="import torch\n" + EXPERT_MATH + "\n\ndef reference(x, w13, b13, w2, b2, topk_ids, topk_weights):"
        "\n    return _experts(x, w13, b13, w2, b2, topk_ids, topk_weights)\n",
        inputs_src=BF16_INPUTS,
        shapes=EXPERT_SHAPES,
        visible=EXPERT_VISIBLE,
        dtypes=("bfloat16",),
        notes=LAYOUT + " Activation: clamped SwiGLU, limit 7.0, alpha 1.702, as in the reference.",
        baseline_src="import torch\n" + EXPERT_BASELINE + "\n\ndef baseline(x, w13, b13, w2, b2, topk_ids, topk_weights):"
        "\n    return _dense(x, w13, b13, w2, b2, topk_ids, topk_weights)\n",
        extra={"regime": regime("59 us", "470 us", "Each expert holds 3 * 2880 * 2880 bf16 weights, 50 MB.")},
    )
    mxfp4 = Task(
        task_id="gptoss-moe-experts-mxfp4",
        family="moe-experts",
        entry="moe_experts_mxfp4",
        signature="(x, w13_blocks, w13_scales, b13, w2_blocks, w2_scales, b2, topk_ids, topk_weights) -> torch.Tensor",
        reference_src="import torch\n" + DEQUANT + EXPERT_MATH + "\n\ndef reference(x, w13_blocks, w13_scales, b13, "
        "w2_blocks, w2_scales, b2, topk_ids, topk_weights):\n    acc = torch.float64 if x.dtype == torch.float64 else "
        "torch.float32\n    w13 = _dequant(w13_blocks, w13_scales, acc)\n    w2 = _dequant(w2_blocks, w2_scales, acc)\n"
        "    return _experts(x, w13, b13, w2, b2, topk_ids, topk_weights)\n",
        inputs_src=MXFP4_INPUTS,
        shapes=EXPERT_SHAPES,
        visible=EXPERT_VISIBLE,
        dtypes=("bfloat16",),
        notes=LAYOUT.replace("w13 [e, 2i, h]", "w13 (dequantized) [e, 2i, h]").replace("w2 [e, h, i]", "w2 (dequantized) [e, h, i]")
        + " Weights are mxfp4 as in the gpt-oss checkpoint: `*_blocks` uint8 [e, rows, cols/32, 16], each byte two "
        "e2m1 values, low nibble first; `*_scales` uint8 [e, rows, cols/32], one e8m0 exponent per 32 values: "
        "weight = fp4_value * 2**(scale - 127). The reference's _dequant is the exact decoding.",
        baseline_src="import torch\n" + DEQUANT + EXPERT_BASELINE + "\n\ndef baseline(x, w13_blocks, w13_scales, b13, "
        "w2_blocks, w2_scales, b2, topk_ids, topk_weights):\n    w13 = _dequant(w13_blocks, w13_scales, x.dtype)\n"
        "    w2 = _dequant(w2_blocks, w2_scales, x.dtype)\n    return _dense(x, w13, b13, w2, b2, topk_ids, topk_weights)\n",
        extra={
            "regime": regime(
                "16 us", "125 us", "Each expert holds 3 * 2880 * 2880 weights at 4.25 bits (values plus scales), 13 MB."
            )
        },
    )
    return [router, swiglu, bf16, mxfp4]


if __name__ == "__main__":
    with open(sys.argv[1], "w", encoding="utf-8") as sink:
        for task in build_tasks():
            sink.write(json.dumps(task.to_json()) + "\n")
