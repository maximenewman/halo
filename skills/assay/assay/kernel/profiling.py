"""The grader's `profile` op, in two tiers, on the task's first visible shape:
- **Tier 1, no counters:** per-kernel GPU time of the candidate and the baseline (torch.profiler), the candidate's own
  kernels' share of its time, and achieved DRAM bandwidth against H100's peak.
- **Tier 2, Nsight Compute:** a short named metric set for the kernels of one call, plus a one-line bottleneck label.

Run as `python -m assay.kernel.profiling run` (JSON job on stdin) by the grader. Never feeds the reward: ncu runs at
unlocked clocks (`--clock-control none`, the only mode Modal's sandbox allows)."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile

from assay.kernel.execute import as_tuple, build_kernel, load_source
from assay.kernel.hardware import dram_peak_bytes_per_s
from assay.kernel.languages import custom_kernel_names
from assay.kernel.ncu import METRICS, STALL_METRIC, STALLS, bottleneck, parse_ncu

NVTX_RANGE = "assay_profile"
PROFILED_CALLS = 5
NCU_TIMEOUT_S = 240
TOP_KERNELS = 5


def _kernel_times(fn, args) -> list[dict]:
    """GPU time per kernel name over `PROFILED_CALLS` calls, after one warm call, largest first."""
    fn(*args)
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _ in range(PROFILED_CALLS):
            fn(*args)
        torch.cuda.synchronize()
    rows = [
        {
            "name": e.key[:120],
            "calls_per_call": e.count // PROFILED_CALLS,
            "ms": round(e.device_time_total / 1e3 / PROFILED_CALLS, 5),
        }
        for e in prof.key_averages()
        if e.device_time_total > 0
    ]
    return sorted(rows, key=lambda r: -r["ms"])


def _bytes(values) -> int:
    return sum(v.numel() * v.element_size() for v in values if isinstance(v, torch.Tensor))


def _tier1(job: dict, kernel) -> dict:
    make_inputs = load_source(job["inputs_src"], "make_inputs")
    args = make_inputs(job["shapes"][0], job["dtype"], job["seed"])
    baseline = load_source(job["baseline_src"], "baseline") if job.get("baseline_src") else None
    baseline = baseline or load_source(job["reference_src"], "reference")
    cand, base = _kernel_times(kernel, args), _kernel_times(baseline, args)
    cand_ms, base_ms = sum(r["ms"] for r in cand), sum(r["ms"] for r in base)
    own = custom_kernel_names(job.get("language", "helion"), job["kernel_src"], job["entry"])
    own_ms = sum(r["ms"] for r in cand if any(n in r["name"] for n in own))
    moved = _bytes(args) + _bytes(as_tuple(kernel(*args)))
    achieved = moved / (cand_ms / 1e3) if cand_ms else 0.0
    peak = dram_peak_bytes_per_s(torch.cuda.get_device_name())
    return {
        "shape": job["shapes"][0],
        "kernel_gpu_ms": round(cand_ms, 5),
        "baseline_gpu_ms": round(base_ms, 5),
        "kernels": cand[:TOP_KERNELS],
        "baseline_kernels": base[:TOP_KERNELS],
        "own_kernel_share": round(own_ms / cand_ms, 4) if cand_ms else 0.0,
        "min_bytes_moved": moved,
        "achieved_gbps": round(achieved / 1e9, 1),
        "pct_of_peak_dram_bandwidth": round(100 * achieved / peak, 1) if peak else None,
    }


def _libcuda_dir() -> str:
    """Where libcuda.so.1 lives, found outside ncu: under ncu, Triton's own `ldconfig -p` probe can abort."""
    listing = subprocess.run(["/sbin/ldconfig", "-p"], capture_output=True, text=True).stdout
    for line in listing.splitlines():
        if "libcuda.so.1" in line and "=>" in line:
            return os.path.dirname(line.split("=>")[-1].strip())
    return ""


def _tier2(job: dict) -> dict:
    with tempfile.TemporaryDirectory(prefix="assay-ncu-") as tmp:
        Path(tmp, "job.json").write_text(json.dumps(job))
        metrics = ",".join([*METRICS, *(STALL_METRIC.format(s) for s in STALLS)])
        command = [
            "ncu",
            "--clock-control",
            "none",
            "--csv",
            "--nvtx",
            "--nvtx-include",
            f"{NVTX_RANGE}/",
            "--metrics",
            metrics,
            "-c",
            "8",
            sys.executable,
            "-m",
            "assay.kernel.profiling",
            "target",
            f"{tmp}/job.json",
        ]
        env = {**os.environ, "TRITON_LIBCUDA_PATH": _libcuda_dir()}
        done = subprocess.run(command, capture_output=True, text=True, timeout=NCU_TIMEOUT_S, env=env)
    launches = parse_ncu(done.stdout)
    if not launches:
        return {"ncu_error": (done.stderr or done.stdout)[-1500:]}
    for launch in launches:
        launch["stalls"] = dict(sorted(launch["stalls"].items(), key=lambda kv: -kv[1])[:3])
        launch["bottleneck"] = bottleneck(launch)
    return {"ncu": sorted(launches, key=lambda m: -m.get("duration_ns", 0))[:3]}


def run_profile(job: dict) -> dict:
    try:
        kernel = build_kernel(job)
        result = {"status": "pass", **_tier1(job, kernel)}
    except Exception as error:  # noqa: BLE001  (a kernel that cannot run is reported, as by `test`)
        return {"status": "runtime_error", "error": f"{type(error).__name__}: {error}"}
    result.update(_tier2(job))
    return result


def run_target(job_path: str) -> None:
    """The process ncu wraps: warm the kernel, then one call inside the NVTX range ncu filters on."""
    job = json.loads(Path(job_path).read_text())
    kernel = build_kernel(job)
    args = load_source(job["inputs_src"], "make_inputs")(job["shapes"][0], job["dtype"], job["seed"])
    for _ in range(3):
        kernel(*args)
    torch.cuda.synchronize()
    with torch.cuda.nvtx.range(NVTX_RANGE):
        kernel(*args)
    torch.cuda.synchronize()


if __name__ == "__main__":
    if sys.argv[1] == "target":
        run_target(sys.argv[2])
    else:
        sys.stdout.write("\n" + json.dumps(run_profile(json.loads(sys.stdin.read()))) + "\n")
