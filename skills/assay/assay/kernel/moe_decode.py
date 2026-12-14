"""Tier-2 tasks: the gpt-oss-20b MoE layer at decode, from router logits to output, timed against vLLM's own kernels.

The inputs route like real traffic: each sample's top-4 experts are those vLLM's router picked at one decode step
(`assay.kernel.routing`), so rows per expert are skewed. The baseline is vLLM 0.32's served H100 path: the weights go
through vLLM's own mxfp4 conversion for its TRITON backend, and each call is `triton_kernel_moe_forward` (fused
routing, then two `_matmul_ogs` launches). These tasks need the grader on the vLLM image (`grader_image: vllm`), and
both arms are timed inside CUDA graphs, as vLLM serves decode. vLLM's kernel keeps bf16 between its stages and lands
up to about 0.09 scaled error from fp64 (clamped activations reach about 56), so the tolerance comes from the
baseline's own error (`tolerance_from_baseline`): a candidate may be as far from fp64 as twice what vLLM is."""

from dataclasses import replace

from assay.kernel.routing import routed_ids_source
from assay.kernel.task import Task

TOP_K = 4
VLLM_IMAGE = "vllm"

ROUTED_REFERENCE = """

def reference(x, router_logits, w13_blocks, w13_scales, b13, w2_blocks, w2_scales, b2):
    vals, ids = torch.topk(router_logits.to(torch.float64), 4, dim=-1)
    weights = torch.softmax(vals, dim=-1)
    return _expert_reference(x, w13_blocks, w13_scales, b13, w2_blocks, w2_scales, b2, ids.to(torch.int32), weights)
"""

# Chosen experts get logits 3 to 5, the rest at most about 2: top-4 is the recorded routing, with no near-ties.
ROUTED_LOGITS = """

def make_inputs(shape, dtype, seed):
    (x, w13_blocks, w13_scales, b13, w2_blocks, w2_scales, b2, _ids, _weights) = _expert_inputs(shape, dtype, seed)
    t, e = shape["t"], shape["e"]
    g = torch.Generator(device="cuda").manual_seed(seed + 7)
    ids = routed_ids(t, seed).long()
    logits = (0.5 * torch.randn(t, e, device="cuda", generator=g)).clamp(-2.0, 2.0)
    chosen = 3.0 + 2.0 * torch.rand(t, ids.shape[1], device="cuda", generator=g)
    logits.scatter_(1, ids, chosen)
    return (x, logits.to(x.dtype), w13_blocks, w13_scales, b13, w2_blocks, w2_scales, b2)
"""

VLLM_BASELINE = """
import types

import torch
from vllm.model_executor.layers.fused_moe.experts.gpt_oss_triton_kernels_moe import triton_kernel_moe_forward
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    convert_gpt_oss_weight_to_mxfp4_moe_kernel_format,
    make_mxfp4_moe_quant_config,
)

# One conversion per input set. Each entry keeps its source tensor alive, so a freed set's address is never reused
# by another set while the entry stands (a graph captured over the converted weights stays valid too).
_converted = {}


def _vllm_weights(w13_blocks, w13_scales, b13, w2_blocks, w2_scales, b2):
    key = (w13_blocks.data_ptr(), w2_blocks.data_ptr(), b13.data_ptr(), b2.data_ptr())
    if key not in _converted:
        e, rows = w13_blocks.shape[:2]
        w13 = w13_blocks.reshape(e, rows, -1)
        w2 = w2_blocks.reshape(e, w2_blocks.shape[1], -1)
        layer = types.SimpleNamespace(w13_weight=w13, w2_weight=w2, w13_weight_scale=w13_scales, w2_weight_scale=w2_scales)
        w13, w2, s13, s2, bias13, bias2 = convert_gpt_oss_weight_to_mxfp4_moe_kernel_format(
            Mxfp4MoeBackend.TRITON, layer, w13, w2, w13_scales, w2_scales, b13, b2
        )
        config = make_mxfp4_moe_quant_config(
            Mxfp4MoeBackend.TRITON, s13, s2, gemm1_alpha=1.702, gemm1_beta=1.0, swiglu_limit=7.0,
            w1_bias=bias13, w2_bias=bias2,
        )
        _converted[key] = ((w13_blocks, w2_blocks, b13, b2), (w13, w2, config))
    return _converted[key][1]


def baseline(x, router_logits, w13_blocks, w13_scales, b13, w2_blocks, w2_scales, b2):
    w13, w2, config = _vllm_weights(w13_blocks, w13_scales, b13, w2_blocks, w2_scales, b2)
    return triton_kernel_moe_forward(x, w13, w2, router_logits, topk=4, renormalize=True, quant_config=config)
"""

LAYER_NOTES = (
    " The router comes first: router_logits [t, e] in x's dtype; each token uses its top 4 experts, weighted by the "
    "softmax of those 4 logits. Rows per expert are skewed as in real decoding: at t = 32 the busiest expert often "
    "gets 15 to 20 of the 128 rows while about a quarter of the experts get none, so tile for the hot expert and "
    "skip idle ones. Timing runs inside CUDA graphs against vLLM's own kernels for this layer (fused routing, then "
    "two matmul_ogs launches), so the kernel must not sync with the host: no .item(), .tolist(), nonzero() or "
    "unique() on the GPU path. Accuracy: vLLM keeps bf16 between its stages, so the output may be as far from an "
    "fp64 reference as twice vLLM's kernel is on the same inputs."
)


def build_moe_layer_task(expert_task: Task) -> Task:
    """The decode MoE layer task from the mxfp4 expert task (`moe_tasks.py`, `gptoss-moe-experts-mxfp4`): its fp64
    reference and input builder behind a router, real routing, and vLLM's kernels as the baseline."""
    reference = expert_task.reference_src.replace("def reference(", "def _expert_reference(")
    inputs = expert_task.inputs_src.replace("def make_inputs(", "def _expert_inputs(")
    return replace(
        expert_task,
        task_id="gptoss-moe-layer-mxfp4",
        family="moe-layer",
        entry="moe_layer_mxfp4",
        signature="(x, router_logits, w13_blocks, w13_scales, b13, w2_blocks, w2_scales, b2) -> torch.Tensor",
        reference_src=reference + ROUTED_REFERENCE,
        inputs_src=inputs + routed_ids_source() + ROUTED_LOGITS,
        baseline_src=VLLM_BASELINE,
        notes=expert_task.notes.replace(
            "; topk_ids [t, k] int32, the k distinct experts of each token; topk_weights [t, k] float32.", "."
        )
        + LAYER_NOTES,
        extra={**expert_task.extra, "graphed": True, "grader_image": VLLM_IMAGE, "tolerance_from_baseline": True},
    )
