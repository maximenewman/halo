"""Drill tasks: training tasks aimed at the three mistakes round 4's broken states repeat most (a launcher that assumes
the input's rank, a small operand broadcast the wrong way, row loops that drop the block offset or count padded
lanes), each with a correct Triton kernel the grader must pass and one carrying the targeted bug it must fail.
`held_out_reason` and the KernelBench gate run on every task, as for the generated tier.
`python -m assay.kernel.drill_tasks tasks.jsonl requests.jsonl` writes the tasks and the control grade requests."""

import json
import re
import sys

from assay.kernel import kernelbench
from assay.kernel.generated_ops import held_out_reason, held_out_signatures
from assay.kernel.task import ShapeFamily, Task

SOURCE = {"source": "drill: written for the mistakes of round 4's broken states (coach-pilot-r4-20261211/mistakes.txt)"}
HEADER = "import torch\nimport triton\nimport triton.language as tl\n\n\n"
GOOD_SEEDS = (11, 12, 13)
BUGGY_SEEDS = (21, 22, 23)

# x's leading dimensions vary between shapes, separate or merged, so x is 2D, 3D or 4D; 2D comes one time in four,
# so three hidden shapes are all 2D (where a launcher that assumes 2D still passes) one grade in 64.
LEAD = ShapeFamily({"b": (1, 4), "h": (1, 8), "m": (1, 512), "n": (16, 4096)})
LEAD_VISIBLE = ({"b": 2, "h": 4, "m": 96, "n": 1000}, {"b": 1, "h": 3, "m": 9, "n": 3000})
LEAD_SRC = ('    lead = ((shape["b"] * shape["h"] * shape["m"],), (shape["b"] * shape["h"], shape["m"]), '
            '(shape["b"], shape["h"], shape["m"]), (shape["b"], shape["h"], shape["m"]))'
            '[(shape["b"] + shape["h"] + shape["m"]) % 4]\n')
# x is [b, channels, *spatial] with 1 or 2 spatial dimensions: on a 2D input the channel axis is also the last one,
# so a kernel that works on the last axis would pass there.
CHANNELS = ShapeFamily({"b": (1, 8), "c": (1, 128), "s": (1, 64), "t": (1, 32)})
CHANNELS_VISIBLE = ({"b": 2, "c": 64, "s": 16, "t": 8}, {"b": 3, "c": 5, "s": 7, "t": 4})
CHANNELS_SRC = ('    spatial = ((shape["s"],), (shape["s"], shape["t"]))[(shape["b"] + shape["c"] + shape["s"] + '
                'shape["t"]) % 2]\n')
# Rows of 2**p - 1, 2**p or 2**p + 1 columns, so a row ends just below, at or just past a power-of-two block.
ROWS = ShapeFamily({"m": (2, 2048), "p": (6, 13), "d": (0, 2)})
ROWS_VISIBLE = ({"m": 64, "p": 10, "d": 1}, {"m": 3, "p": 11, "d": 2})
WIDTH_SRC = '    n = 2 ** shape["p"] + shape["d"] - 1\n'
# Two independent sizes, so a swapped row and column index reads the wrong operand.
GRID = ShapeFamily({"m": (1, 4096), "n": (1, 4096)})
GRID_VISIBLE = ({"m": 300, "n": 1000}, {"m": 2049, "n": 7})
RANK3 = ShapeFamily({"b": (1, 8), "m": (1, 512), "n": (16, 4096)})
RANK3_VISIBLE = ({"b": 2, "m": 96, "n": 1000}, {"b": 5, "m": 3, "n": 3001})


def _randn(shape: str, dtype: str) -> str:
    return f"torch.randn({shape}, device='cuda', dtype=torch.{dtype}, generator=g)"


def _inputs_src(body: str, names: str) -> str:
    return ("\nimport torch\n\n\ndef make_inputs(shape, dtype, seed):\n"
            '    g = torch.Generator(device="cuda").manual_seed(seed)\n' f"{body}    return ({names},)\n")


# ---- Rank: the launcher must work for every rank the shape family gives.

MAD_GOOD = HEADER + """@triton.jit
def _mad(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    base = x_ptr + tl.program_id(0).to(tl.int64) * n
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        acc += tl.load(base + offs, mask=offs < n, other=0.0)
    mean = tl.sum(acc, 0) / n
    dev = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        v = tl.load(base + offs, mask=offs < n, other=0.0)
        dev += tl.where(offs < n, tl.abs(v - mean), 0.0)
    tl.store(out_ptr + tl.program_id(0), tl.sum(dev, 0) / n)


def rank_row_mad_keepdim(x):
    n = x.shape[-1]
    out = torch.empty((*x.shape[:-1], 1), device=x.device, dtype=torch.float32)
    _mad[(x.numel() // n,)](x, out, n, BLOCK=1024)
    return out
"""
MAD_BUGGY = MAD_GOOD.replace("torch.empty((*x.shape[:-1], 1),", "torch.empty((x.numel() // n,),")

GATE_KERNEL = HEADER + """@triton.jit
def _gate(x_ptr, out_ptr, total, half, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    src = (offs // half) * 2 * half + offs % half
    a = tl.load(x_ptr + src, mask=mask, other=0.0)
    g = tl.load(x_ptr + src + half, mask=mask, other=0.0)
    tl.store(out_ptr + offs, a * (2.0 / (1.0 + tl.exp(-2.0 * g)) - 1.0), mask=mask)


"""
GATE_GOOD = GATE_KERNEL + """def rank_split_channels_tanh_gate(x):
    c = x.shape[1] // 2
    out = torch.empty((x.shape[0], c, *x.shape[2:]), device=x.device, dtype=x.dtype)
    total = out.numel()
    _gate[(triton.cdiv(total, 1024),)](x, out, total, total // x.shape[0], BLOCK=1024)
    return out
"""
# The bug halves the last axis; a trailing axis of 1 leaves nothing to compute, and the launch stays so the grader
# reads the wrong shape rather than a kernel that never ran.
GATE_BUGGY = GATE_KERNEL + """def rank_split_channels_tanh_gate(x):
    h = x.shape[-1] // 2
    out = torch.empty((*x.shape[:-1], h), device=x.device, dtype=x.dtype)
    total = out.numel()
    _gate[(max(triton.cdiv(total, 1024), 1),)](x, out, total, max(h, 1), BLOCK=1024)
    return out
"""

LINEAR_GOOD = HEADER + """@triton.jit
def _linear(x_ptr, w_ptr, b_ptr, out_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rm = tl.program_id(0) * BM + tl.arange(0, BM)
    rn = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(x_ptr + rm[:, None] * K + rk[None, :], mask=(rm[:, None] < M) & (rk[None, :] < K), other=0.0)
        w = tl.load(w_ptr + rk[:, None] * N + rn[None, :], mask=(rk[:, None] < K) & (rn[None, :] < N), other=0.0)
        acc += tl.dot(a, w)
    acc += tl.load(b_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]
    tl.store(out_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


def rank_linear_bias_lastdim(x, w, bias):
    K = x.shape[-1]
    N = w.shape[1]
    M = x.numel() // K
    out = torch.empty((*x.shape[:-1], N), device=x.device, dtype=x.dtype)
    _linear[(triton.cdiv(M, 64), triton.cdiv(N, 64))](x, w, bias, out, M, N, K, BM=64, BN=64, BK=32)
    return out
"""
LINEAR_BUGGY = LINEAR_GOOD.replace("M = x.numel() // K", "M = x.shape[0]").replace(
    "torch.empty((*x.shape[:-1], N),", "torch.empty((M, N),")

CHAN_RANGE_KERNEL = HEADER + """@triton.jit
def _chan_range(x_ptr, out_ptr, total, C, inner, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    base = (offs // inner) * C * inner + offs % inner
    hi = tl.full([BLOCK], float("-inf"), tl.float32)
    lo = tl.full([BLOCK], float("inf"), tl.float32)
    for ch in range(0, C):
        v = tl.load(x_ptr + base + ch * inner, mask=mask, other=0.0)
        hi = tl.maximum(hi, v)
        lo = tl.minimum(lo, v)
    tl.store(out_ptr + offs, hi - lo, mask=mask)


"""
CHAN_RANGE_GOOD = CHAN_RANGE_KERNEL + """def rank_channel_range(x):
    C = x.shape[1]
    out = torch.empty((x.shape[0], *x.shape[2:]), device=x.device, dtype=x.dtype)
    total = out.numel()
    _chan_range[(triton.cdiv(total, 256),)](x, out, total, C, total // x.shape[0], BLOCK=256)
    return out
"""
CHAN_RANGE_BUGGY = CHAN_RANGE_KERNEL + """def rank_channel_range(x):
    C = x.shape[-1]
    out = torch.empty(x.shape[:-1], device=x.device, dtype=x.dtype)
    total = out.numel()
    _chan_range[(triton.cdiv(total, 256),)](x, out, total, C, 1, BLOCK=256)
    return out
"""

# ---- Broadcast: each small operand indexed along its own axis.

COL_ROW_KERNEL = HEADER + """@triton.jit
def _tanh_scale_shift(x_ptr, col_ptr, row_ptr, out_ptr, total, m, n, SWAP: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    r = offs // n
    c = offs % n
    if SWAP:
        r = offs % n
        c = offs // n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    s = tl.load(col_ptr + r, mask=mask & (r < m), other=0.0)
    t = tl.load(row_ptr + c, mask=mask & (c < n), other=0.0)
    z = x * s
    tl.store(out_ptr + offs, 2.0 / (1.0 + tl.exp(-2.0 * z)) - 1.0 + t, mask=mask)


def bcast_tanh_col_scale_row_shift(x, col, row):
    n = x.shape[-1]
    out = torch.empty_like(x)
    total = x.numel()
    _tanh_scale_shift[(triton.cdiv(total, 1024),)](x, col, row, out, total, total // n, n, SWAP=False, BLOCK=1024)
    return out
"""
COL_ROW_GOOD = COL_ROW_KERNEL
COL_ROW_BUGGY = COL_ROW_KERNEL.replace("SWAP=False", "SWAP=True")

RBF_KERNEL = HEADER + """@triton.jit
def _rbf(a_ptr, b_ptr, out_ptr, m, n, BM: tl.constexpr, BN: tl.constexpr, SWAP: tl.constexpr):
    i = tl.program_id(0) * BM + tl.arange(0, BM)
    j = tl.program_id(1) * BN + tl.arange(0, BN)
    if SWAP:
        a = tl.load(a_ptr + j, mask=j < m, other=0.0)[None, :]
        b = tl.load(b_ptr + i, mask=i < n, other=0.0)[:, None]
    else:
        a = tl.load(a_ptr + i, mask=i < m, other=0.0)[:, None]
        b = tl.load(b_ptr + j, mask=j < n, other=0.0)[None, :]
    d = a - b
    tl.store(out_ptr + i[:, None] * n + j[None, :], tl.exp(-d * d), mask=(i[:, None] < m) & (j[None, :] < n))


def bcast_rbf_outer(a, b):
    m = a.shape[0]
    n = b.shape[0]
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    _rbf[(triton.cdiv(m, 32), triton.cdiv(n, 128))](a, b, out, m, n, BM=32, BN=128, SWAP=False)
    return out
"""
RBF_GOOD = RBF_KERNEL
RBF_BUGGY = RBF_KERNEL.replace("SWAP=False", "SWAP=True")

MID_KERNEL = HEADER + """@triton.jit
def _mid_affine_relu(x_ptr, s_ptr, t_ptr, out_ptr, total, m, n, LAST: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    k = offs % n
    i = (offs // n) % m
    if LAST:
        i = k
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    s = tl.load(s_ptr + i, mask=mask & (i < m), other=0.0)
    t = tl.load(t_ptr + (offs // (m * n)) * n + k, mask=mask, other=0.0)
    tl.store(out_ptr + offs, tl.maximum(x * s + t, 0.0), mask=mask)


def bcast_mid_axis_affine_relu(x, s, t):
    m = x.shape[1]
    n = x.shape[2]
    out = torch.empty_like(x)
    total = x.numel()
    _mid_affine_relu[(triton.cdiv(total, 1024),)](x, s, t, out, total, m, n, LAST=False, BLOCK=1024)
    return out
"""
MID_GOOD = MID_KERNEL
MID_BUGGY = MID_KERNEL.replace("LAST=False", "LAST=True")

CLAMP_KERNEL = HEADER + """@triton.jit
def _clamp(x_ptr, lo_ptr, hi_ptr, out_ptr, total, rows, n, SWAP: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    r = offs // n
    c = offs % n
    if SWAP:
        r = offs % n
        c = offs // n
    x = tl.load(x_ptr + offs, mask=mask, other=0.0)
    lo = tl.load(lo_ptr + c, mask=mask & (c < n), other=0.0)
    hi = tl.load(hi_ptr + r, mask=mask & (r < rows), other=0.0)
    tl.store(out_ptr + offs, tl.minimum(tl.maximum(x, lo), hi), mask=mask)


def bcast_clamp_row_floor_col_ceiling(x, lo, hi):
    n = x.shape[-1]
    out = torch.empty_like(x)
    total = x.numel()
    _clamp[(triton.cdiv(total, 1024),)](x, lo, hi, out, total, total // n, n, SWAP=False, BLOCK=1024)
    return out
"""
CLAMP_GOOD = CLAMP_KERNEL
CLAMP_BUGGY = CLAMP_KERNEL.replace("SWAP=False", "SWAP=True")

# ---- Row loops: the block offset in every index and mask, and padded lanes kept out of each reduction.

RANGE_GOOD = HEADER + """@triton.jit
def _row_range(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    base = x_ptr + tl.program_id(0).to(tl.int64) * n
    hi = tl.full([BLOCK], float("-inf"), tl.float32)
    lo = tl.full([BLOCK], float("inf"), tl.float32)
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        hi = tl.maximum(hi, tl.load(base + offs, mask=offs < n, other=float("-inf")))
        lo = tl.minimum(lo, tl.load(base + offs, mask=offs < n, other=float("inf")))
    tl.store(out_ptr + tl.program_id(0), tl.max(hi, 0) - tl.min(lo, 0))


def off_row_range(x):
    n = x.shape[-1]
    out = torch.empty((x.shape[0],), device=x.device, dtype=torch.float32)
    _row_range[(x.shape[0],)](x, out, n, BLOCK=256)
    return out
"""
RANGE_BUGGY = RANGE_GOOD.replace("offs = start + tl.arange(0, BLOCK)", "offs = tl.arange(0, BLOCK)")

L1_GOOD = HEADER + """@triton.jit
def _l1_normalize(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        acc += tl.abs(tl.load(x_ptr + row * n + offs, mask=offs < n, other=0.0))
    scale = 1.0 / tl.maximum(tl.sum(acc, 0), 1e-6)
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        v = tl.load(x_ptr + row * n + offs, mask=offs < n, other=0.0)
        tl.store(out_ptr + row * n + offs, v * scale, mask=offs < n)


def off_row_l1_normalize(x):
    out = torch.empty_like(x)
    _l1_normalize[(x.shape[0],)](x, out, x.shape[-1], BLOCK=1024)
    return out
"""
L1_BUGGY = L1_GOOD.replace("mask=offs < n", "mask=row * n + offs < n")

RELU_SQ_GOOD = HEADER + """@triton.jit
def _relu_sq_mean(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    base = x_ptr + tl.program_id(0).to(tl.int64) * n
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        v = tl.load(base + offs, mask=offs < n, other=0.0)
        r = tl.maximum(v, 0.0)
        acc += r * r
    tl.store(out_ptr + tl.program_id(0), tl.sum(acc, 0) / n)


def off_row_relu_square_mean(x):
    n = x.shape[-1]
    out = torch.empty((x.shape[0],), device=x.device, dtype=torch.float32)
    _relu_sq_mean[(x.shape[0],)](x, out, n, BLOCK=1024)
    return out
"""
RELU_SQ_BUGGY = RELU_SQ_GOOD.replace("tl.sum(acc, 0) / n)", "tl.sum(acc, 0) / (tl.cdiv(n, BLOCK) * BLOCK))")

GEOMEAN_GOOD = HEADER + """@triton.jit
def _geomean_abs(x_ptr, out_ptr, n, BLOCK: tl.constexpr):
    base = x_ptr + tl.program_id(0).to(tl.int64) * n
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, n, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        v = tl.load(base + offs, mask=offs < n, other=0.0)
        acc += tl.where(offs < n, tl.log(tl.abs(v) + 1e-3), 0.0)
    tl.store(out_ptr + tl.program_id(0), tl.exp(tl.sum(acc, 0) / n))


def off_row_geomean_abs(x):
    n = x.shape[-1]
    out = torch.empty((x.shape[0],), device=x.device, dtype=torch.float32)
    _geomean_abs[(x.shape[0],)](x, out, n, BLOCK=1024)
    return out
"""
GEOMEAN_BUGGY = GEOMEAN_GOOD.replace("tl.where(offs < n, tl.log(tl.abs(v) + 1e-3), 0.0)", "tl.log(tl.abs(v) + 1e-3)")

# (task id, family, inputs: (name, shape expression, how it is drawn), reference expression, dtype, shapes, visible,
#  notes, correct kernel, buggy kernel)
DRILLS = (
    ("rank-row-mad-keepdim", "drill-rank", (("x", "(*lead, shape['n'])", "randn"),),
     "(x.float() - x.float().mean(-1, keepdim=True)).abs().mean(-1, keepdim=True)", "float32", LEAD, LEAD_VISIBLE,
     "Mean absolute deviation over the last dimension, keeping it; output float32 [..., 1]. n is x's last dimension; "
     "its leading dimensions (b, h, m) vary between shapes, separate or merged, so x may be 2D, 3D or 4D.",
     MAD_GOOD, MAD_BUGGY),
    ("rank-split-channels-tanh-gate", "drill-rank", (("x", "(shape['b'], 2 * shape['c'], *spatial)", "randn"),),
     "x[:, : x.shape[1] // 2] * torch.tanh(x[:, x.shape[1] // 2 :])", "float32", CHANNELS, CHANNELS_VISIBLE,
     "Split dimension 1 (2c channels) in half and gate the first half with tanh of the second; output float32 "
     "[b, c, ...]. x is [b, 2c, *spatial] with 1 or 2 spatial dimensions (s, t), so x may be 3D or 4D.",
     GATE_GOOD, GATE_BUGGY),
    ("rank-linear-bias-lastdim", "drill-rank",
     (("x", "(*lead, shape['k'])", "randn"), ("w", "(shape['k'], shape['o'])", "weight"), ("bias", "(shape['o'],)", "randn")),
     "(x.float() @ w.float() + bias.float()).to(torch.bfloat16)", "bfloat16",
     ShapeFamily({"b": (1, 4), "h": (1, 8), "m": (1, 512), "k": (16, 512), "o": (16, 512)}),
     ({"b": 2, "h": 4, "m": 96, "k": 128, "o": 64}, {"b": 1, "h": 3, "m": 9, "k": 40, "o": 200}),
     "x @ w + bias over x's last dimension, w is [k, o]; float32 accumulation, output bfloat16 [..., o]. x's leading "
     "dimensions (b, h, m) vary between shapes, separate or merged, so x may be 2D, 3D or 4D.",
     LINEAR_GOOD, LINEAR_BUGGY),
    ("rank-channel-range", "drill-rank", (("x", "(shape['b'], shape['c'], *spatial)", "randn"),),
     "x.amax(1) - x.amin(1)", "float32", CHANNELS, CHANNELS_VISIBLE,
     "Max minus min over dimension 1 (the c channels); output float32 [b, ...]. x is [b, c, *spatial] with 1 or 2 "
     "spatial dimensions (s, t), so x may be 3D or 4D.",
     CHAN_RANGE_GOOD, CHAN_RANGE_BUGGY),
    ("bcast-tanh-col-scale-row-shift", "drill-broadcast",
     (("x", "(*lead, shape['n'])", "randn"), ("col", "(*lead, 1)", "randn"), ("row", "(shape['n'],)", "randn")),
     "torch.tanh(x * col) + row", "float32", LEAD, LEAD_VISIBLE,
     "tanh(x * col) + row: col holds one value per row of x (its last dimension is 1), row one value per column. n is "
     "x's last dimension; its leading dimensions (b, h, m) vary between shapes, so x may be 2D, 3D or 4D.",
     COL_ROW_GOOD, COL_ROW_BUGGY),
    ("bcast-rbf-outer", "drill-broadcast", (("a", "(shape['m'],)", "randn"), ("b", "(shape['n'],)", "randn")),
     "torch.exp(-(a[:, None] - b[None, :]).square())", "float32", GRID, GRID_VISIBLE,
     "exp(-(a_i - b_j)^2) for a [m] down the rows and b [n] across the columns; output float32 [m, n].",
     RBF_GOOD, RBF_BUGGY),
    ("bcast-mid-axis-affine-relu", "drill-broadcast",
     (("x", "(shape['b'], shape['m'], shape['n'])", "randn"), ("s", "(1, shape['m'], 1)", "randn"),
      ("t", "(shape['b'], 1, shape['n'])", "randn")),
     "torch.relu(x * s + t)", "float32", RANK3, RANK3_VISIBLE,
     "relu(x * s + t) for x [b, m, n], s [1, m, 1] (one value per middle index) and t [b, 1, n] (one row per batch); "
     "output float32 [b, m, n].",
     MID_GOOD, MID_BUGGY),
    ("bcast-clamp-row-floor-col-ceiling", "drill-broadcast",
     (("x", "(*lead, shape['n'])", "randn"), ("lo", "(shape['n'],)", "floor"), ("hi", "(*lead, 1)", "ceiling")),
     "torch.minimum(torch.maximum(x, lo), hi)", "float32", LEAD, LEAD_VISIBLE,
     "Clamp x from below by lo (one value per column) and then from above by hi (one value per row, its last "
     "dimension 1). n is x's last dimension; its leading dimensions (b, h, m) vary, so x may be 2D, 3D or 4D.",
     CLAMP_GOOD, CLAMP_BUGGY),
    ("off-row-range", "drill-offsets", (("x", "(shape['m'], n)", "randn"),),
     "x.amax(-1) - x.amin(-1)", "float32", ROWS, ROWS_VISIBLE,
     "Max minus min of each row of x [m, n]; output float32 [m]. n = 2**p + d - 1, so a row ends one short of, at "
     "or one past a power of two.",
     RANGE_GOOD, RANGE_BUGGY),
    ("off-row-l1-normalize", "drill-offsets", (("x", "(shape['m'], n)", "randn"),),
     "x / x.abs().sum(-1, keepdim=True).clamp_min(1e-6)", "float32", ROWS, ROWS_VISIBLE,
     "Each row of x [m, n] divided by its L1 norm (at least 1e-6); output float32 [m, n]. n = 2**p + d - 1, so a "
     "row ends one short of, at or one past a power of two.",
     L1_GOOD, L1_BUGGY),
    ("off-row-relu-square-mean", "drill-offsets", (("x", "(shape['m'], n)", "randn"),),
     "x.clamp_min(0).square().mean(-1)", "float32", ROWS, ROWS_VISIBLE,
     "Mean over each row of x [m, n] of relu(x) squared; output float32 [m]. n = 2**p + d - 1, so a row ends one "
     "short of, at or one past a power of two.",
     RELU_SQ_GOOD, RELU_SQ_BUGGY),
    ("off-row-geomean-abs", "drill-offsets", (("x", "(shape['m'], n)", "randn"),),
     "torch.exp(torch.log(x.abs() + 1e-3).mean(-1))", "float32", ROWS, ROWS_VISIBLE,
     "Geometric mean of |x| + 1e-3 over each row of x [m, n]; output float32 [m]. n = 2**p + d - 1, so a row ends "
     "one short of, at or one past a power of two.",
     GEOMEAN_GOOD, GEOMEAN_BUGGY),
)
DRAWS = {
    "randn": "torch.randn({s}, device='cuda', dtype={dt}, generator=g)",
    "weight": "torch.randn({s}, device='cuda', dtype={dt}, generator=g) / shape['k'] ** 0.5",
    "floor": "-0.5 - torch.rand({s}, device='cuda', dtype={dt}, generator=g)",
    "ceiling": "0.5 + torch.rand({s}, device='cuda', dtype={dt}, generator=g)",
}


def _task(drill: tuple) -> Task:
    task_id, family, inputs, expr, dtype, shapes, visible, notes, _good, _buggy = drill
    names = ", ".join(name for name, _, _ in inputs)
    dims = set(shapes.dims)
    shapes_src = LEAD_SRC if {"b", "h", "m"} <= dims else CHANNELS_SRC if "s" in dims else WIDTH_SRC if "p" in dims else ""
    body = shapes_src + "".join(f"    {name} = {DRAWS[draw].format(s=shape, dt=f'torch.{dtype}')}\n"
                                for name, shape, draw in inputs)
    return Task(
        task_id=f"drill-{task_id}",
        family=family,
        entry=re.sub(r"\W", "_", task_id),
        signature=f"({', '.join(n + ': torch.Tensor' for n, _, _ in inputs)}) -> torch.Tensor",
        reference_src=f"\nimport torch\n\n\ndef reference({names}):\n    return {expr}\n",
        inputs_src=_inputs_src(body, names),
        shapes=shapes,
        visible=visible,
        dtypes=(dtype,),
        notes=notes,
        extra={**SOURCE, "drill": family.removeprefix("drill-")},
    )


def build() -> tuple[list[Task], dict[str, str], list[dict]]:
    """The drill tasks that pass the held-out and KernelBench gates, the dropped ids with their reasons, and the
    control grade requests of the kept ones: the correct kernel must pass every seed, the buggy one fail every seed."""
    held_out = held_out_signatures()
    kept, dropped, controls = [], {}, []
    for drill in DRILLS:
        task = _task(drill)
        reason = held_out_reason(task, held_out)
        if reason:
            dropped[task.task_id] = reason
            continue
        kept.append((task, drill[-2], drill[-1]))
    passed, repeats = kernelbench.gate([t.to_json() for t, _, _ in kept])
    dropped |= {task_id: "kernelbench:" + ",".join(problems) for task_id, problems in repeats.items()}
    passing = {t["task_id"] for t in passed}
    tasks = []
    for task, good, buggy in kept:
        if task.task_id not in passing:
            continue
        tasks.append(task)
        for kind, source, seeds, expect in (("good", good, GOOD_SEEDS, "pass"), ("buggy", buggy, BUGGY_SEEDS, "fail")):
            assert kind == "good" or source != good, f"{task.task_id}: the buggy kernel equals the correct one"
            controls += [{"op": "grade", "task_id": task.task_id, "kernel_src": source, "language": "triton",
                          "timing": "train", "seed": seed, "call_index": i, "episode": f"drills/{task.task_id}/{kind}",
                          "expect": expect} for i, seed in enumerate(seeds)]
    return tasks, dropped, controls


if __name__ == "__main__":
    TASKS, DROPPED, CONTROLS = build()
    with open(sys.argv[1], "w", encoding="utf-8") as out:
        out.writelines(json.dumps(Task.from_json(t.to_json()).to_json()) + "\n" for t in TASKS)
    with open(sys.argv[2], "w", encoding="utf-8") as out:
        out.writelines(json.dumps(c) + "\n" for c in CONTROLS)
    sys.stderr.write(f"{len(TASKS)} tasks, {len(CONTROLS)} control requests; dropped {DROPPED or 'none'}\n")
