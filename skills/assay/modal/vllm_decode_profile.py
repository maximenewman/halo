"""Where vLLM's own gpt-oss-20b decode time goes on one H100, and how far each stock kernel sits from the hardware
limit: the measurement that picks which vendor kernels are worth training a model to beat.

    modal run skills/assay/modal/vllm_decode_profile.py

1. torch.profiler, eager, batch 1/4/16/32 with 512-token prompts: GPU time per kernel per decode step (a 33-token
   generation minus a 1-token one, over 32 steps), plus end-to-end ms/token with CUDA graphs on.
2. Nsight Compute (`--clock-control none`) on the top decode kernels at batch 1 and 32: DRAM and compute throughput as
   a share of peak, the roofline column.

The report is printed and saved on the `halo-runs` volume under `kernels/`."""

import contextlib
import json
import os
import re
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
    # The vLLM image ships no Nsight Compute: install it from the NVIDIA CUDA apt repository it already lists.
    .run_commands("apt-get update && apt-get install -y cuda-nsight-compute-13-0")  # the CUDA repo is configured
    .pip_install("modal==1.7.0")
    .env({"HF_HOME": "/mnt/halo/hf", "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "TRITON_CACHE_DIR": "/tmp/triton"})
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
app = modal.App(f"vllm-decode-profile-{uuid.uuid4().hex[:8]}")

# Runs under the image's own interpreter (the one `vllm` is installed for), in a fresh process per phase.
PROFILE = r"""
import json, sys, time
import torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

model, eager, batches = sys.argv[1], sys.argv[2] == "eager", [int(b) for b in sys.argv[3].split(",")]
llm = LLM(model=model, enforce_eager=eager, max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
g = torch.Generator().manual_seed(0)

def prompts(b):
    return [TokensPrompt(prompt_token_ids=torch.randint(1000, 100000, (512,), generator=g).tolist()) for _ in range(b)]

def generate(b, n):
    return llm.generate(prompts(b), SamplingParams(max_tokens=n, min_tokens=n, temperature=0.0, ignore_eos=True),
                        use_tqdm=False)

def kernels(b, n):
    generate(b, n)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        generate(b, n)
        torch.cuda.synchronize()
    return {e.key: (e.device_time_total / 1e3, e.count) for e in prof.key_averages() if e.device_time_total > 0}

report = {}
for b in batches:
    if eager:
        one, many = kernels(b, 1), kernels(b, 33)
        per_step = {}
        for name, (ms, count) in many.items():
            base_ms, base_count = one.get(name, (0.0, 0))
            if ms - base_ms > 0:
                per_step[name] = {"ms_per_step": (ms - base_ms) / 32, "launches_per_step": (count - base_count) / 32}
        total = sum(v["ms_per_step"] for v in per_step.values())
        top = sorted(per_step.items(), key=lambda kv: -kv[1]["ms_per_step"])[:15]
        report[b] = {"kernel_ms_per_step": round(total, 4),
                     "top": [{"kernel": k[:140], "ms": round(v["ms_per_step"], 4),
                              "share": round(v["ms_per_step"] / total, 3), "launches": round(v["launches_per_step"], 1)}
                             for k, v in top]}
    else:
        generate(b, 8)
        torch.cuda.synchronize()
        start = time.perf_counter(); generate(b, 1); prefill = time.perf_counter() - start
        start = time.perf_counter(); generate(b, 129); full = time.perf_counter() - start
        report[b] = {"graph_ms_per_token": round((full - prefill) / 128 * 1e3, 3)}
print("REPORT " + json.dumps(report))
"""

NCU_TARGET = r"""
import sys, torch
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
llm = LLM(model=sys.argv[1], enforce_eager=True, max_model_len=4096, gpu_memory_utilization=0.85, seed=0)
b = int(sys.argv[2])
g = torch.Generator().manual_seed(0)
p = [TokensPrompt(prompt_token_ids=torch.randint(1000, 100000, (512,), generator=g).tolist()) for _ in range(b)]
llm.generate(p, SamplingParams(max_tokens=4, min_tokens=4, ignore_eos=True), use_tqdm=False)
torch.cuda.synchronize()
with torch.cuda.nvtx.range("decode_probe"):
    llm.generate(p, SamplingParams(max_tokens=6, min_tokens=6, ignore_eos=True), use_tqdm=False)
torch.cuda.synchronize()
"""

NCU_METRICS = {
    "gpu__time_duration.sum": "duration_ns",
    "dram__bytes_read.sum": "dram_read_bytes",
    "dram__bytes_write.sum": "dram_write_bytes",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed": "dram_pct",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed": "compute_pct",
    "sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active": "tensor_pct",
    "sm__warps_active.avg.pct_of_peak_sustained_active": "occupancy_pct",
    "launch__grid_size": "grid_size",
}


def _image_python() -> str:
    vllm = subprocess.run(["which", "vllm"], capture_output=True, text=True).stdout.strip()
    return Path(vllm).read_text().splitlines()[0].removeprefix("#!").strip()


def _libcuda_dir() -> str:
    listing = subprocess.run(["/sbin/ldconfig", "-p"], capture_output=True, text=True).stdout
    for line in listing.splitlines():
        if "libcuda.so.1" in line and "=>" in line:
            return str(Path(line.split("=>")[-1].strip()).parent)
    return ""


def _ncu_binary() -> str:
    found = subprocess.run(
        "ls /usr/local/cuda*/nsight-compute*/ncu /usr/local/cuda*/bin/ncu 2>/dev/null | head -1",
        shell=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return found or "ncu"


def _ncu(python: str, batch: int, kernel_regex: str) -> list[dict]:
    target = Path("/tmp/ncu_target.py")
    target.write_text(NCU_TARGET)
    command = [
        _ncu_binary(),
        "--clock-control",
        "none",
        "--csv",
        "--target-processes",
        "all",
        "--nvtx",
        "--nvtx-include",
        "decode_probe/",
        "-k",
        f"regex:{kernel_regex}",
        "-c",
        "300",
        "--metrics",
        ",".join(NCU_METRICS),
        python,
        str(target),
        MODEL,
        str(batch),
    ]
    env = {**os.environ, "TRITON_LIBCUDA_PATH": _libcuda_dir()}
    done = subprocess.run(command, capture_output=True, text=True, timeout=3000, env=env)
    rows: dict[str, dict] = {}
    header = None
    for line in done.stdout.splitlines():
        if not line.startswith('"'):
            continue
        cells = [c.strip('"') for c in line.split('","')]
        if header is None:
            header = {name: i for i, name in enumerate(cells)}
            continue
        launch = rows.setdefault(cells[header["ID"]], {"kernel": cells[header["Kernel Name"]][:140]})
        metric = cells[header["Metric Name"]]
        if metric in NCU_METRICS:
            with contextlib.suppress(ValueError):
                launch[NCU_METRICS[metric]] = float(cells[header["Metric Value"]].replace(",", ""))
    if not rows:
        return [{"ncu_error": (done.stderr or done.stdout)[-2000:]}]
    by_kernel: dict[str, list[dict]] = {}
    for launch in rows.values():
        by_kernel.setdefault(launch["kernel"], []).append(launch)
    summary = []
    for kernel, launches in by_kernel.items():
        medians = {}
        for key in NCU_METRICS.values():
            values = sorted(launch[key] for launch in launches if key in launch)
            medians[key] = values[len(values) // 2] if values else None
        summary.append({"kernel": kernel, "launches": len(launches), **medians})
    return sorted(summary, key=lambda s: -(s.get("duration_ns") or 0) * s["launches"])


@app.function(image=image, gpu="H100", volumes={"/mnt/halo": volume}, timeout=7200)
def profile() -> dict:
    python = _image_python()
    script = Path("/tmp/profile_decode.py")
    script.write_text(PROFILE)
    report: dict = {"model": MODEL, "gpu": "H100"}
    for mode in ("eager", "graphs"):
        done = subprocess.run([python, str(script), MODEL, mode, "1,4,16,32"], capture_output=True, text=True)
        lines = [line for line in done.stdout.splitlines() if line.startswith("REPORT ")]
        report[mode] = json.loads(lines[-1][7:]) if lines else {"error": done.stderr[-3000:]}
    names = []
    for b in ("1", "32"):
        for row in (report["eager"].get(b) or {}).get("top", [])[:6]:
            names.append(row["kernel"].split("(")[0].split("<")[0].strip()[:60])
    regex = "|".join(sorted({re.escape(n) for n in names if n})) or "."
    report["ncu_regex"] = regex
    target = Path("/mnt/halo/kernels") / f"vllm-decode-profile-{time.strftime('%Y%m%d-%H%M%S')}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n")  # phase 1 is kept even if ncu fails
    volume.commit()
    report["ncu"] = {}
    for b in (1, 32):
        try:
            report["ncu"][str(b)] = _ncu(python, b, regex)
        except Exception as error:  # noqa: BLE001  (the roofline column is best effort)
            report["ncu"][str(b)] = [{"ncu_error": f"{type(error).__name__}: {error}"}]
    target.write_text(json.dumps(report, indent=2) + "\n")
    volume.commit()
    return report


@app.local_entrypoint()
def main() -> None:
    sys.stdout.write(json.dumps(profile.remote(), indent=2) + "\n")
