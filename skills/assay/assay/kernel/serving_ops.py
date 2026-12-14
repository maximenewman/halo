"""Tier-3 serving ops of the kind vLLM and SGLang ship as Triton kernels: merging two partial attention results by
their log-sum-exps (split-KV and cascade decode), timed against the eager form a framework falls back to. In-place
ops such as a paged KV-cache write are absent: the grader refuses a candidate that changes its inputs.
`python -m assay.kernel.serving_ops out.jsonl`."""

import json
import sys

from assay.kernel.task import ShapeFamily, Task

SOURCE = {"source": "vllm / sglang serving op set (Apache-2.0)"}

MERGE_STATES = """
import torch

def reference(prefix_out, prefix_lse, suffix_out, suffix_lse):
    p = prefix_lse.transpose(0, 1).unsqueeze(-1)
    s = suffix_lse.transpose(0, 1).unsqueeze(-1)
    m = torch.maximum(p, s)
    wp, ws = torch.exp(p - m), torch.exp(s - m)
    out = (prefix_out.to(wp.dtype) * wp + suffix_out.to(ws.dtype) * ws) / (wp + ws)
    lse = (m + torch.log(wp + ws)).squeeze(-1).transpose(0, 1)
    return out.to(prefix_out.dtype), lse
"""


TASKS = [
    Task(
        task_id="serve-merge-attn-states",
        family="attention",
        entry="merge_attn_states",
        signature=(
            "(prefix_out: torch.Tensor, prefix_lse: torch.Tensor, suffix_out: torch.Tensor, suffix_lse: torch.Tensor)"
            " -> tuple[torch.Tensor, torch.Tensor]"
        ),
        reference_src=MERGE_STATES,
        inputs_src="""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dt = getattr(torch, dtype)
    t, h, d = shape["t"], shape["h"], shape["d"]
    prefix_out = torch.randn(t, h, d, device="cuda", dtype=dt, generator=g)
    suffix_out = torch.randn(t, h, d, device="cuda", dtype=dt, generator=g)
    prefix_lse = 8 * torch.randn(h, t, device="cuda", dtype=torch.float32, generator=g)
    suffix_lse = 8 * torch.randn(h, t, device="cuda", dtype=torch.float32, generator=g)
    return (prefix_out, prefix_lse, suffix_out, suffix_lse)
""",
        shapes=ShapeFamily({"t": (1, 8192), "h": (8, 64), "d": (64, 128)}),
        visible=({"t": 1, "h": 64, "d": 64}, {"t": 4096, "h": 32, "d": 128}, {"t": 37, "h": 8, "d": 128}),
        dtypes=("bfloat16",),
        notes=(
            "Merge two partial attention results over disjoint key ranges. prefix_out and suffix_out are [t, h, d] "
            "in the input dtype, prefix_lse and suffix_lse their float32 log-sum-exps laid out [h, t]. Return the "
            "merged output [t, h, d] in the input dtype and the merged float32 lse [h, t]."
        ),
        baseline_src=MERGE_STATES.replace("def reference(", "def baseline("),
        extra=SOURCE,
    ),
]


if __name__ == "__main__":
    with open(sys.argv[1], "w", encoding="utf-8") as out:
        for task in TASKS:
            out.write(json.dumps(Task.from_json(task.to_json()).to_json()) + "\n")
