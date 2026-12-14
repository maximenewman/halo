"""Curriculum steps toward `muse_attention`'s sliding layer: the same inputs, paged FP8 cache, 2,048-token window and
verify block, with the fused stages taken out. `plain` is windowed GQA decode alone (no QK norm, no RoPE, no output
norm or gate); `rope` adds interleaved RoPE on q and k. The trial tasks in `muse_attention` are unchanged.
`python -m assay.kernel.muse_attention_steps out.jsonl`."""

import json
import sys

from assay.kernel import muse_attention
from assay.kernel.task import ShapeFamily, Task

QK_NORM = "    q, k = _rms(q) * QK_SCALE, _rms(k)\n"
ROPE = "    if WINDOW:\n        q, k = _rope(q, pos), _rope(k, pos)\n"
GATE = "    out = _rms(out) * torch.sigmoid(gate).view(b, l, HQ, D)\n"
STEPS = {"plain": (QK_NORM, ROPE, GATE), "rope": (QK_NORM, GATE)}


def _reference(dropped: tuple[str, ...]) -> str:
    source = muse_attention.REFERENCE.replace("WINDOW_TOKENS", str(muse_attention.SLIDING_WINDOW))
    for stage in dropped:
        if stage not in source:
            raise ValueError(f"muse_attention.REFERENCE no longer contains {stage!r}; update STEPS")
        source = source.replace(stage, "")
    return source


def _task(step: str) -> Task:
    hq, hkv, d = muse_attention.HQ, muse_attention.HKV, muse_attention.HEAD_DIM
    window = muse_attention.SLIDING_WINDOW
    layer = muse_attention.LAYERS["sliding"]
    rope = (
        "q and k (as given, no norm) get interleaved (GPT-J) RoPE at theta 500000 at their positions; "
        if step == "rope"
        else "q and k are used as given (no norm, no RoPE); "
    )
    return Task(
        task_id=f"muse-attention-decode-step-{step}",
        family="paged_attention",
        entry="attention_decode",
        signature=(
            "(qkv: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, page_table: torch.Tensor, "
            "seq_lens: torch.Tensor) -> torch.Tensor"
        ),
        reference_src=_reference(STEPS[step]),
        inputs_src=muse_attention.INPUTS.replace("SOFT_RANGE", repr(layer["soft"])),
        shapes=ShapeFamily({"b": (1, 32), "l": (1, 8), "ctx": layer["ctx"]}),
        visible=muse_attention.VISIBLE,
        dtypes=("bfloat16",),
        notes=(
            f"Sliding-window GQA attention, one decode step (l=1) or speculative verify block (l up to 8) for b "
            f"requests. qkv is [b, l, {(2 * hq + 2 * hkv) * d}] bfloat16, per token q ({hq} heads) | k ({hkv} heads) "
            f"| v ({hkv} heads) | gate ({hq * d}, unused here), head dim {d}. k_cache and v_cache are "
            f"[b*ctx, {hkv}, {d}] float8_e4m3fn with scale 1; page_table [b, ctx] int32 gives the cache row of each "
            "past position (page size 1, rows scattered); seq_lens [b] int32 is each request's past length, so "
            f"block token j sits at position seq_lens[i] + j. {rope}each token attends the last {window} positions "
            "up to and including its own, causal inside the block, with softmax scale 1/8; the block's own k and v "
            "attend from qkv (not rounded to FP8, not written to the cache). The output is the attention result, "
            f"[b, l, {hq * d}] bfloat16. Keep the query in bfloat16 or finer, and attend to every visible key."
        ),
        extra={
            "source": "paradigmxyz/muse-spark-open-kernel-challenge",
            "problem": "muse_attention_decode",
            "layer": "sliding",
            "step": step,
        },
    )


TASKS = [_task(step) for step in STEPS]


if __name__ == "__main__":
    with open(sys.argv[1], "w", encoding="utf-8") as out:
        for task in TASKS:
            out.write(json.dumps(Task.from_json(task.to_json()).to_json()) + "\n")
