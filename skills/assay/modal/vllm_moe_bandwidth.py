"""The share of H100 peak memory bandwidth vLLM's own gpt-oss-20b MoE kernels reach during decode, from the experts
the router actually picks: the number that says how much room vLLM leaves at each batch size. Every request in a
batch is distinct (its own paragraph mix and sampling seed), so a batch routes like real traffic, not repeats.

    modal run skills/assay/modal/vllm_moe_bandwidth.py

vLLM runs eager, in process, on real text prompts. A forward hook on every MoE router records the distinct experts
each decode step touches in each layer. torch.profiler gives the `_matmul_ogs` kernel time per decode step (a 33-token
generation minus a 1-token one, over 32 steps). Bytes = distinct experts x the mxfp4 bytes of one expert's gate_up and
down weights; bandwidth = bytes / kernel time, against the 3.35 TB/s paper peak. Saved under `kernels/`."""

import json
import subprocess
import sys
import time
import uuid
from pathlib import Path

import modal

IMAGE_TAG = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
MODEL = "openai/gpt-oss-20b"
H100_PEAK_BYTES_PER_S = 3.35e12

image = (
    modal.Image.from_registry(IMAGE_TAG, add_python="3.12")
    .entrypoint([])
    .pip_install("modal==1.7.0")
    .env({"HF_HOME": "/mnt/halo/hf", "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "TRITON_CACHE_DIR": "/tmp/triton"})
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App(f"vllm-moe-bandwidth-{uuid.uuid4().hex[:8]}")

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
                    records.append((_layer, logits.shape[0], int(torch.unique(chosen).numel())))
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


report = {"layers_hooked": layers, "expert_bytes": EXPERT_BYTES}
for b in (1, 4, 16, 32):
    run(b, 4, False)
    one = run(b, 1, True)
    many = run(b, 33, True)
    decode = [r for r in records if r[1] == b]  # decode calls carry exactly b tokens
    steps = len(decode) / max(layers, 1)
    distinct_per_step = sum(r[2] for r in decode) / max(steps, 1)
    gate_up = sum(v for k, v in many.items() if "swiglu" in k) - sum(v for k, v in one.items() if "swiglu" in k)
    down = sum(v for k, v in many.items() if "swiglu" not in k) - sum(v for k, v in one.items() if "swiglu" not in k)
    ms_per_step = (gate_up + down) / 32
    bytes_per_step = distinct_per_step * EXPERT_BYTES
    report[b] = {
        "decode_steps_seen": round(steps, 1),
        "distinct_experts_per_layer": round(distinct_per_step / max(layers, 1), 2),
        "even_routing_expectation": round(EXPERTS * (1 - (1 - TOP_K / EXPERTS) ** b), 2),
        "gb_per_step": round(bytes_per_step / 1e9, 3),
        "moe_kernel_ms_per_step": round(ms_per_step, 4),
        "gate_up_ms_per_step": round(gate_up / 32, 4),
        "down_ms_per_step": round(down / 32, 4),
        "achieved_tb_per_s": round(bytes_per_step / (ms_per_step / 1e3) / 1e12, 3),
        "pct_of_peak": round(100 * bytes_per_step / (ms_per_step / 1e3) / 3.35e12, 1),
    }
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
    target = Path("/mnt/halo/kernels") / f"vllm-moe-bandwidth-{time.strftime('%Y%m%d-%H%M%S')}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    return report


@app.local_entrypoint()
def main() -> None:
    sys.stdout.write(json.dumps(measure.remote(), indent=2) + "\n")
