"""Eager-PyTorch inference baseline of gpt-oss-20b on one GPU (transformers, Halo image).

usage: hf_inference_baseline.py <out.json> [model]
Measures prefill and greedy-decode speed, a per-module GPU-time breakdown of one prefill and one decode step,
and saves greedy token ids on fixed prompts: a checkpoint's kernels swapped into this path must reproduce them.
"""

import json
import sys
import time
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Mxfp4Config

OUT = sys.argv[1]
MODEL = sys.argv[2] if len(sys.argv) > 2 else "openai/gpt-oss-20b"
PROMPTS = [
    "Write a Triton kernel that computes a row-wise softmax over a 4096-wide bf16 matrix.",
    "Explain why a grouped GEMM helps a mixture-of-experts layer on an H100.",
    "def rms_norm(x, w, eps=1e-6):",
    "The three main costs of decoding one token in a transformer are",
]
torch.manual_seed(0)


def timed(fn, warmup=2, iters=5):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    times.sort()
    return {"median_s": times[len(times) // 2], "min_s": times[0], "max_s": times[-1], "iters": iters}


def module_label(module):
    name = type(module).__name__
    for key, label in (("Attention", "attention"), ("Experts", "experts"), ("Router", "router"), ("TopK", "router"),
                       ("RMSNorm", "rmsnorm"), ("Rotary", "rope"), ("Embedding", "embedding")):
        if key in name:
            return label
    return None


def install_labels(model):
    """Wrap each labeled module's forward in a profiler range, so device time is summed per op family."""
    for module in model.modules():
        label = module_label(module)
        if label is None:
            continue
        module.register_forward_pre_hook(lambda m, a, label=label: setattr(m, "_rf", torch.profiler.record_function(f"op::{label}").__enter__()))
        module.register_forward_hook(lambda m, a, o: m._rf.__exit__(None, None, None))
    head = model.get_output_embeddings()
    head.register_forward_pre_hook(lambda m, a: setattr(m, "_rf", torch.profiler.record_function("op::lm_head").__enter__()))
    head.register_forward_hook(lambda m, a, o: m._rf.__exit__(None, None, None))


def breakdown(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    per_op = defaultdict(float)
    total_kernels = 0.0
    for ev in prof.key_averages():
        dev = getattr(ev, "device_time_total", None) or getattr(ev, "cuda_time_total", 0.0)
        if ev.key.startswith("op::"):
            per_op[ev.key[4:]] += dev / 1e3
        elif getattr(ev, "device_type", None) == torch.autograd.DeviceType.CUDA:
            total_kernels += dev / 1e3
    top = sorted(((ev.key, (getattr(ev, "device_time_total", 0.0)) / 1e3) for ev in prof.key_averages()
                  if getattr(ev, "device_type", None) == torch.autograd.DeviceType.CUDA), key=lambda kv: -kv[1])[:25]
    return {"gpu_ms_by_op": dict(per_op), "gpu_ms_all_kernels": total_kernels, "top_kernels_ms": top}


def main():
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16, device_map="cuda", attn_implementation="eager",
        quantization_config=Mxfp4Config(dequantize=True),
    ).eval()
    result = {"model": MODEL, "gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
              "attn_implementation": "eager", "experts": "mxfp4 dequantized to bf16",
              "classes": sorted({type(m).__name__ for m in model.modules() if module_label(m)})}

    with torch.inference_mode():
        for bs, seq in ((1, 2048), (8, 2048)):
            ids = torch.randint(1000, 100000, (bs, seq), device="cuda")
            try:
                t = timed(lambda: model(input_ids=ids, use_cache=False))
                t["tokens_per_s"] = bs * seq / t["median_s"]
            except torch.OutOfMemoryError as err:
                t = {"error": f"OOM: {str(err)[:200]}"}
                torch.cuda.empty_cache()
            result[f"prefill_bs{bs}_seq{seq}"] = t

        for bs in (1, 16):
            ids = torch.randint(1000, 100000, (bs, 512), device="cuda")
            new = 128
            gen = lambda: model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=new,
                                         min_new_tokens=new, do_sample=False, pad_token_id=tok.eos_token_id)
            t = timed(gen, warmup=1, iters=3)
            t["decode_tokens_per_s"] = bs * new / t["median_s"]
            result[f"generate_bs{bs}_in512_out{new}"] = t

        install_labels(model)
        ids = torch.randint(1000, 100000, (1, 2048), device="cuda")
        result["breakdown_prefill_bs1_seq2048"] = breakdown(lambda: model(input_ids=ids, use_cache=False))
        for bs in (1, 16):
            ids = torch.randint(1000, 100000, (bs, 512), device="cuda")
            out = model(input_ids=ids, use_cache=True)
            step = out.logits[:, -1:].argmax(-1)
            past = out.past_key_values
            result[f"breakdown_decode_step_bs{bs}_ctx512"] = breakdown(
                lambda: model(input_ids=step, past_key_values=past, use_cache=True))

        enc = tok(PROMPTS, return_tensors="pt", padding=True).to("cuda")
        gen = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.eos_token_id)
        result["parity_greedy"] = {"prompts": PROMPTS, "new_token_ids": gen[:, enc.input_ids.shape[1]:].tolist()}

    json.dump(result, open(OUT, "w"), indent=1)
    print(json.dumps({k: v for k, v in result.items() if not k.startswith(("parity", "breakdown"))}, indent=1))
    for k, v in result.items():
        if k.startswith("breakdown"):
            print(k, {op: round(ms, 2) for op, ms in v["gpu_ms_by_op"].items()}, "all kernels", round(v["gpu_ms_all_kernels"], 2))


if __name__ == "__main__":
    main()
