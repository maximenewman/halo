"""Real decode routing of gpt-oss-20b under vLLM: the top-4 expert ids every MoE layer picks at every decode step,
for batch 1, 4, 16 and 32 of distinct, sampled real-text requests, with sorted rows-per-expert histograms. Tier-2 MoE
tasks sample their per-expert row counts from this file instead of assuming even routing.

    modal run skills/assay/modal/vllm_moe_routing.py --out skills/assay/assay/kernel/data/gptoss20b_decode_routing.json.gz

vLLM runs eager and in process; a forward hook on every MoE router records each decode step's top-k ids."""

import gzip
import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

import modal

IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
MODEL = "openai/gpt-oss-20b"

image = (
    modal.Image.from_registry(IMAGE_TAG, add_python="3.12")
    .entrypoint([])
    .pip_install("modal==1.7.0")
    .env({"HF_HOME": "/mnt/halo/hf", "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "TRITON_CACHE_DIR": "/tmp/triton"})
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App(f"vllm-moe-routing-{uuid.uuid4().hex[:8]}")

MEASURE = r'''
import json, sys
import torch
from vllm import LLM, SamplingParams

HIDDEN, INTERMEDIATE, TOP_K, EXPERTS = 2880, 2880, 4, 32
# mxfp4: 4-bit values plus one 8-bit scale per 32 values; gate_up is [2I, H], down is [H, I]; biases are bf16.
EXPERT_BYTES = (2 * INTERMEDIATE * HIDDEN + HIDDEN * INTERMEDIATE) * (4 + 8 / 32) / 8 + (2 * INTERMEDIATE + HIDDEN) * 2
PARAGRAPHS = [
    "The history of the printing press shows how a single technical change can reshape religion, science and politics across a whole continent within a century.",
    "To configure a reverse proxy, first decide which upstream services need TLS termination, then write one server block per hostname and test each route.",
    "In thermodynamics, entropy measures the number of microscopic configurations consistent with a macroscopic state, which is why heat flows from hot to cold.",
    "def merge_sort(xs):\n    if len(xs) <= 1:\n        return xs\n    mid = len(xs) // 2\n    return merge(merge_sort(xs[:mid]), merge_sort(xs[mid:]))",
    "Write a short story about a lighthouse keeper who discovers that the ships she guides have stopped carrying any passengers at all.",
    "Compare the monetary policy responses of central banks during the 2008 financial crisis and the 2020 pandemic, focusing on asset purchases.",
    "Photosynthesis converts light energy into chemical energy through two linked stages: the light-dependent reactions and the Calvin cycle.",
    "Explain to a ten-year-old why the sky looks blue during the day but red and orange at sunset, using a simple analogy.",
]
records = []  # one (layer, tokens, distinct experts) per router call


def install(model):
    layer = 0
    for name, module in model.named_modules():
        if name.endswith("router") or name.endswith(".gate"):
            def hook(_module, _inputs, output, _layer=layer):
                logits = output[0] if isinstance(output, tuple) else output
                if logits.dim() == 2 and logits.shape[-1] == EXPERTS:
                    chosen = torch.topk(logits.float(), TOP_K, dim=-1).indices
                    records.append((_layer, logits.shape[0], chosen.cpu().tolist()))
            module.register_forward_hook(hook)
            layer += 1
    return layer


llm = LLM(model=sys.argv[1], enforce_eager=True, max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
layers = llm.apply_model(install)
layers = layers[0] if isinstance(layers, list) else layers


def prompts(b):
    """`b` distinct requests: request i opens with its own index and mixes the paragraphs in its own order, so no two
    requests route the same tokens."""
    out = []
    for i in range(b):
        order = [PARAGRAPHS[(i * 3 + j * (i % 5 + 1)) % len(PARAGRAPHS)] for j in range(6)]
        out.append(f"Request {i}. " + " ".join(order))
    return out


def run(b, n, profile):
    records.clear()
    params = [SamplingParams(max_tokens=n, min_tokens=n, temperature=0.8, ignore_eos=True, seed=i) for i in range(b)]
    if not profile:
        llm.generate(prompts(b), params, use_tqdm=False)
        return None
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        llm.generate(prompts(b), params, use_tqdm=False)
        torch.cuda.synchronize()
    return {e.key: e.device_time_total / 1e3 for e in prof.key_averages() if "matmul_ogs" in e.key}


report = {"model": sys.argv[1], "top_k": TOP_K, "experts": EXPERTS, "layers": layers, "batches": {}}
for b in (1, 4, 16, 32):
    run(b, 4, False)
    run(b, 33, False)
    decode = [r for r in records if r[1] == b]  # decode calls carry exactly b tokens
    steps = []
    for start in range(0, len(decode) - layers + 1, layers):
        steps.append([ids for _, _, ids in decode[start : start + layers]])
    histograms = []
    for step in steps:
        per_layer = []
        for ids in step:
            counts = [0] * EXPERTS
            for token in ids:
                for expert in token:
                    counts[expert] += 1
            per_layer.append(sorted(counts, reverse=True))
        histograms.append(per_layer)
    report["batches"][str(b)] = {"steps": len(steps), "topk_ids": steps, "rows_per_expert_sorted": histograms}
print("REPORT " + json.dumps(report))
'''


def _image_python() -> str:
    vllm = subprocess.run(["which", "vllm"], capture_output=True, text=True).stdout.strip()
    return Path(vllm).read_text().splitlines()[0].removeprefix("#!").strip()


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=3600)
def measure() -> dict:
    script = Path("/tmp/measure_moe.py")
    script.write_text(MEASURE)
    done = subprocess.run([_image_python(), str(script), MODEL], capture_output=True, text=True)
    lines = [line for line in done.stdout.splitlines() if line.startswith("REPORT ")]
    report = json.loads(lines[-1][7:]) if lines else {"error": done.stderr[-4000:]}
    target = Path("/mnt/halo/kernels") / f"vllm-moe-routing-{time.strftime('%Y%m%d-%H%M%S')}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    return report


@app.local_entrypoint()
def main(out: str = "gptoss20b_decode_routing.json.gz") -> None:
    report = measure.remote()
    with gzip.open(out, "wt", encoding="utf-8") as sink:
        json.dump(report, sink)
    summary = {b: v["steps"] for b, v in report.get("batches", {}).items()} if "batches" in report else report
    sys.stdout.write(json.dumps(summary) + "\n")
