"""Muse Spark's `muse_moe_w4a16` as a grader task: the routed experts of one EP8 rank, top-8 of 256 at width 4096,
32 local NVFP4 experts (E2M1 codes, E4M3 block scales per 16, an fp32 scale per expert), SwiGLU, and an RMSNorm on
each expert's output before it is weighted and summed. Routing is skewed toward this rank, as in the challenge. The
timed baseline dequantizes every local expert to bf16 on every call, so the gain is in reading only the experts the
step routes to, and dequantizing in registers.
`python -m assay.kernel.muse_moe out.jsonl`."""

import json
import sys

from assay.kernel.task import ShapeFamily, Task

D_HIDDEN = D_EXPERT = 4096
N_EXPERTS, N_LOCAL, TOP_K = 256, 32, 8
VISIBLE_M = (1, 16, 128)

INPUTS = """
import math
import torch

D_HIDDEN = D_EXPERT = 4096
N_EXPERTS, N_LOCAL, TOP_K = 256, 32, 8


def _nvfp4(rows, k, g):
    # Codes uniform over all 16 patterns, block scales log2 ~ N(7, 0.4), the expert scale normalizing by sqrt(k).
    packed = torch.randint(0, 256, (N_LOCAL, rows, k // 2), dtype=torch.uint8, generator=g, device="cuda")
    z = torch.randn(N_LOCAL, rows, k // 16, generator=g, device="cuda")
    sf = torch.exp2(7.0 + 0.4 * z).clamp(8.0, 448.0).to(torch.float8_e4m3fn)
    mean_sq = 4.0**7 * math.exp(2 * (math.log(2) * 0.4) ** 2)
    gs = torch.full((N_LOCAL,), 1.0 / (8.6 * mean_sq * k) ** 0.5, dtype=torch.float32, device="cuda")
    return packed, sf, gs


def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    m = shape["m"]
    x = torch.randn(m, D_HIDDEN, generator=g, device="cuda")
    scores = torch.rand(m, N_EXPERTS, generator=g, device="cuda")
    if seed % 4:  # heavy-tailed per-expert popularity
        z = torch.randn(N_EXPERTS, generator=g, device="cuda")
        u = torch.rand(N_EXPERTS, generator=g, device="cuda").clamp(min=1e-12)
        scores = scores + 0.03 * z / (-u.log()).sqrt()
    else:  # a few hot experts take most tokens, plus outlier activation channels
        scores = scores + torch.rand(N_EXPERTS, generator=g, device="cuda").pow(6) * 4
        x[:, torch.randperm(D_HIDDEN, generator=g, device="cuda")[: D_HIDDEN // 100]] *= 30
    routed = scores.topk(TOP_K, dim=-1)
    ids = routed.indices
    # Rotate expert ids so experts 0..31, this rank's, carry the most pairs of any rank.
    busiest = torch.bincount((ids // N_LOCAL).flatten(), minlength=N_EXPERTS // N_LOCAL).argmax()
    ids = ((ids - N_LOCAL * busiest) % N_EXPERTS).to(torch.int32)
    weights = (routed.values / routed.values.sum(-1, keepdim=True)).float()
    w13, w13_sf, w13_gs = _nvfp4(2 * D_EXPERT, D_HIDDEN, g)
    w2, w2_sf, w2_gs = _nvfp4(D_HIDDEN, D_EXPERT, g)
    post_norm_w = (0.1 * torch.randn(D_HIDDEN, generator=g, device="cuda")).to(torch.bfloat16)
    return (x.to(getattr(torch, dtype)), ids, weights, w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w)
"""

REFERENCE = """
import torch

D_EXPERT = 4096
N_LOCAL = 32


def _dequant(packed, sf, gs, ct):
    codes = torch.stack((packed & 0x0F, packed >> 4), -1).flatten(-2)
    c = (codes & 0x7).to(ct)
    # E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6, computed rather than looked up so the call captures in a graph.
    mag = torch.where(c < 2, 0.5 * c, torch.exp2(torch.floor(c / 2) - 1) * (1 + 0.5 * torch.remainder(c, 2)))
    vals = torch.where((codes & 0x8) != 0, -mag, mag)
    return (vals.unflatten(-1, (-1, 16)) * (sf.to(ct) * gs.to(ct))[..., None]).flatten(-2)


def reference(x, topk_ids, topk_weights, w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w):
    ct = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(ct)
    out = torch.zeros(xf.shape, dtype=ct, device=x.device)
    for e in range(N_LOCAL):
        # Token m's router weight on local expert e, 0 when it does not route there.
        gate = ((topk_ids == e) * topk_weights.to(ct)).sum(-1)
        h = xf @ _dequant(w13[e], w13_sf[e], w13_gs[e], ct).T
        inter = torch.nn.functional.silu(h[:, :D_EXPERT]) * h[:, D_EXPERT:]
        y = (inter @ _dequant(w2[e], w2_sf[e], w2_gs[e], ct).T) * (1.0 + post_norm_w.to(ct))
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
        out += gate[:, None] * y
    return out.to(x.dtype)
"""

# The fastest eager form: bf16 dequantization by table lookup and bf16 GEMMs, every local expert every call.
BASELINE = """
import torch

D_EXPERT = 4096
N_LOCAL = 32


def _dequant(packed, sf, gs):
    c = torch.arange(16, device=packed.device)
    mag = (c & 7).float()
    mag = torch.where(mag < 2, 0.5 * mag, torch.exp2(torch.floor(mag / 2) - 1) * (1 + 0.5 * torch.remainder(mag, 2)))
    grid = torch.where(c >= 8, -mag, mag).to(torch.bfloat16)
    codes = torch.stack((packed & 0x0F, packed >> 4), -1).flatten(-2).long()
    scale = (sf.float() * gs).to(torch.bfloat16)
    return (grid[codes].unflatten(-1, (-1, 16)) * scale[..., None]).flatten(-2)


def baseline(x, topk_ids, topk_weights, w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, post_norm_w):
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    scale = 1.0 + post_norm_w.float()
    for e in range(N_LOCAL):
        gate = ((topk_ids == e) * topk_weights).sum(-1)
        h = x @ _dequant(w13[e], w13_sf[e], w13_gs[e]).T
        inter = torch.nn.functional.silu(h[:, :D_EXPERT]) * h[:, D_EXPERT:]
        y = (inter @ _dequant(w2[e], w2_sf[e], w2_gs[e]).T).float() * scale
        out += gate[:, None] * y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
    return out.to(x.dtype)
"""


TASK = Task(
    task_id="muse-moe-w4a16",
    family="moe_nvfp4",
    entry="moe_experts",
    signature=(
        "(x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, w13: torch.Tensor, "
        "w13_sf: torch.Tensor, w13_gs: torch.Tensor, w2: torch.Tensor, w2_sf: torch.Tensor, w2_gs: torch.Tensor, "
        "post_norm_w: torch.Tensor) -> torch.Tensor"
    ),
    reference_src=REFERENCE,
    inputs_src=INPUTS,
    baseline_src=BASELINE,
    shapes=ShapeFamily({"m": (1, 256)}),
    visible=tuple({"m": m} for m in VISIBLE_M),
    dtypes=("bfloat16",),
    notes=(
        f"Muse Spark routed experts on one expert-parallel rank. x is [m, {D_HIDDEN}] bfloat16; topk_ids [m, {TOP_K}] "
        f"int32 are global expert ids in [0, {N_EXPERTS}) and only ids 0..{N_LOCAL - 1} are local (skip the rest); "
        f"topk_weights [m, {TOP_K}] float32. Local expert e has NVFP4 weights: w13[e] [{2 * D_EXPERT}, "
        f"{D_HIDDEN // 2}] uint8 packs two E2M1 codes per byte, element 2i in the low nibble (codes 0-7 are 0, 0.5, "
        "1, 1.5, 2, 3, 4, 6; bit 3 is the sign); w13_sf[e] [.., K/16] float8_e4m3fn is one scale per 16 values; "
        "w13_gs[e] float32 scales the expert, so W = e2m1 * sf * gs. Rows [:4096] of W13 are gate, [4096:] up; w2, "
        f"w2_sf, w2_gs likewise for W2 [{D_HIDDEN}, {D_EXPERT}]. Per routed (token, local expert): h = x @ W13.T, "
        "a = silu(gate) * up, y = a @ W2.T, y = y * (1 + post_norm_w), y = y * rsqrt(mean(y^2) + 1e-8), and "
        "out[token] += weight * y. Tokens with no local route get zeros. Output [m, 4096] bfloat16. Routing is "
        "skewed: a few hot experts can take many tokens while most get 0 to 5."
    ),
    extra={"source": "paradigmxyz/muse-spark-open-kernel-challenge", "problem": "muse_moe_w4a16"},
)

TASKS = [TASK]


if __name__ == "__main__":
    with open(sys.argv[1], "w", encoding="utf-8") as out:
        for task in TASKS:
            out.write(json.dumps(Task.from_json(task.to_json()).to_json()) + "\n")
