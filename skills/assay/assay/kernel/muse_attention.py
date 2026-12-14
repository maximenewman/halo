"""Muse Spark's `muse_attention_decode` as grader tasks, one per layer kind: a decode step or verify block of gated GQA
over a page-1 FP8 E4M3 KV cache (QK RMSNorm, interleaved RoPE and a 2,048-token window on sliding layers, the whole
context on full ones, RMSNorm'd output gated by sigmoid). The new block's keys and values attend unrounded and are
not written back: an FP8 rounding flip between bf16 and fp64 cost eager 8.7e-2 scaled error on one shape. TP8 heads: 16 query, 2 key/value, head dim 64.
`python -m assay.kernel.muse_attention out.jsonl`."""

import json
import sys

from assay.kernel.task import ShapeFamily, Task

HQ, HKV, HEAD_DIM = 16, 2, 64
SLIDING_WINDOW = 2048
VISIBLE = ({"b": 1, "l": 1, "ctx": 4096}, {"b": 8, "l": 8, "ctx": 3000}, {"b": 32, "l": 1, "ctx": 16384})

INPUTS = """
import math
import torch

HQ, HKV, D = 16, 2, 64
SOFT_C2 = SOFT_RANGE


def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    b, l, ctx = shape["b"], shape["l"], shape["ctx"]
    # Agentic spread: past lengths within 25% below ctx, so requests are ragged.
    seq_lens = (ctx * (1 - 0.25 * torch.rand(b, generator=g, device="cuda"))).long().clamp(1, ctx).to(torch.int32)
    page_table = torch.randperm(b * ctx, generator=g, device="cuda").view(b, ctx).to(torch.int32)
    # Soft keys: each KV head's keys share a direction, so attention spreads over many of them.
    u = torch.randn(HKV, D, generator=g, device="cuda")
    u = u * torch.rsqrt(u.pow(2).mean(-1, keepdim=True))
    c2 = SOFT_C2[0] + (SOFT_C2[1] - SOFT_C2[0]) * torch.rand(HKV, 1, generator=g, device="cuda")
    keys = c2.sqrt() * u + (1 - c2).sqrt() * torch.randn(b * ctx, HKV, D, generator=g, device="cuda")
    k_cache = keys.to(torch.float8_e4m3fn)
    v_cache = torch.randn(b * ctx, HKV, D, generator=g, device="cuda").to(torch.float8_e4m3fn)
    qkv = torch.randn(b, l, (2 * HQ + 2 * HKV) * D, generator=g, device="cuda").to(getattr(torch, dtype))
    return (qkv, k_cache, v_cache, page_table, seq_lens)
"""

REFERENCE = """
import torch

HQ, HKV, D = 16, 2, 64
WINDOW = WINDOW_TOKENS
ROPE_THETA = 500000.0
QK_SCALE = 5.4730064863875
SM_SCALE = D ** -0.5
EPS = 1e-5


def _rms(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)


def _rope(x, pos):
    inv_freq = 1.0 / ROPE_THETA ** (torch.arange(0, D, 2, device=x.device, dtype=x.dtype) / D)
    ang = pos.to(x.dtype)[..., None, None] * inv_freq
    cos, sin = ang.cos(), ang.sin()
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], -1).flatten(-2)


def reference(qkv, k_cache, v_cache, page_table, seq_lens):
    ct = torch.float64 if qkv.dtype == torch.float64 else torch.float32
    b, l, _ = qkv.shape
    q, k, v, gate = qkv.to(ct).split([HQ * D, HKV * D, HKV * D, HQ * D], -1)
    q, k, v = q.view(b, l, HQ, D), k.view(b, l, HKV, D), v.view(b, l, HKV, D)
    seq = seq_lens.long()
    pos = seq[:, None] + torch.arange(l, device=qkv.device)  # [b, l]
    q, k = _rms(q) * QK_SCALE, _rms(k)
    if WINDOW:
        q, k = _rope(q, pos), _rope(k, pos)
    k_new, v_new = k, v
    # Each request's last `span` positions: the window (or whole context) of its last block token.
    span = (WINDOW + l - 1) if WINDOW else page_table.shape[1] + l
    kpos = seq[:, None] + l - span + torch.arange(span, device=qkv.device)  # [b, span]
    in_cache = (kpos >= 0) & (kpos < seq[:, None])
    slot = torch.gather(page_table.long(), 1, kpos.clamp(0, page_table.shape[1] - 1))
    keys = k_cache.to(ct)[slot]  # [b, span, HKV, D]
    vals = v_cache.to(ct)[slot]
    blk = (kpos - seq[:, None]).clamp(0, l - 1)
    from_block = (kpos >= seq[:, None])[..., None, None]
    keys = torch.where(from_block, torch.gather(k_new, 1, blk[..., None, None].expand(-1, -1, HKV, D)), keys)
    vals = torch.where(from_block, torch.gather(v_new, 1, blk[..., None, None].expand(-1, -1, HKV, D)), vals)
    # Token j sees positions in [pos_j - WINDOW + 1, pos_j], causal inside the block.
    visible = (kpos[:, None, :] <= pos[:, :, None]) & (in_cache | (kpos >= seq[:, None]))[:, None, :]
    if WINDOW:
        visible = visible & (kpos[:, None, :] > pos[:, :, None] - WINDOW)
    group = HQ // HKV
    att = torch.einsum("blkgd,bskd->blkgs", q.view(b, l, HKV, group, D), keys) * SM_SCALE
    att = att.masked_fill(~visible[:, :, None, None, :], float("-inf")).softmax(-1)
    out = torch.einsum("blkgs,bskd->blkgd", att, vals).reshape(b, l, HQ, D)
    out = _rms(out) * torch.sigmoid(gate).view(b, l, HQ, D)
    return out.reshape(b, l, HQ * D).to(qkv.dtype)
"""

LAYERS = {
    "sliding": {"window": SLIDING_WINDOW, "soft": (0.3, 0.75), "ctx": (16, 32768)},
    "full": {"window": 0, "soft": (0.5, 0.62), "ctx": (16, 32768)},
}


def _task(layer: str) -> Task:
    spec = LAYERS[layer]
    attends = (
        f"the last {SLIDING_WINDOW} positions up to and including its own, with interleaved (GPT-J) RoPE at theta "
        "500000 on q and k after their norms"
        if spec["window"]
        else "every position up to and including its own, no RoPE"
    )
    return Task(
        task_id=f"muse-attention-decode-{layer}",
        family="paged_attention",
        entry="attention_decode",
        signature=(
            "(qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, page_table: torch.Tensor, "
            "seq_lens: torch.Tensor) -> torch.Tensor"
        ),
        reference_src=REFERENCE.replace("WINDOW_TOKENS", str(spec["window"])),
        inputs_src=INPUTS.replace("SOFT_RANGE", repr(spec["soft"])),
        shapes=ShapeFamily({"b": (1, 32), "l": (1, 8), "ctx": spec["ctx"]}),
        visible=VISIBLE,
        dtypes=("bfloat16",),
        notes=(
            f"Muse Spark gated attention, {layer} layer, one decode step (l=1) or speculative verify block (l up to 8) "
            f"for b requests. qkv is [b, l, {(2 * HQ + 2 * HKV) * HEAD_DIM}] bfloat16, per token q ({HQ} heads) | "
            f"k ({HKV} heads) | v ({HKV} heads) | gate ({HQ * HEAD_DIM}), head dim {HEAD_DIM}. k_cache and v_cache "
            f"are [b*ctx, {HKV}, {HEAD_DIM}] float8_e4m3fn with scale 1; page_table [b, ctx] int32 gives the cache "
            "row of each past position (page size 1, rows scattered); seq_lens [b] int32 is each request's past "
            "length, so block token j sits at position seq_lens[i] + j. q and k get RMSNorm without weight (eps "
            f"1e-5), q is then scaled by 5.4730064863875; each token attends {attends}, causal inside the block, "
            "with softmax scale 1/8; the block's own k and v attend from qkv (not rounded to FP8, not written to the cache). The output, "
            f"[b, l, {HQ * HEAD_DIM}] bfloat16, is RMSNorm(attention) * sigmoid(gate) per head. Keep the query in "
            "bfloat16 or finer, and attend to every visible key."
        ),
        extra={
            "source": "paradigmxyz/muse-spark-open-kernel-challenge",
            "problem": "muse_attention_decode",
            "layer": layer,
        },
    )


TASKS = [_task(layer) for layer in LAYERS]


if __name__ == "__main__":
    with open(sys.argv[1], "w", encoding="utf-8") as out:
        for task in TASKS:
            out.write(json.dumps(Task.from_json(task.to_json()).to_json()) + "\n")
