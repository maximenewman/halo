"""The two processes of a grader call, run as `python -m assay.kernel.execute reference|candidate` with a JSON job on
stdin and one JSON line on stdout. They exchange tensors only through files in the job's directory.

- `reference` writes an fp64 reference output and eager's own output for each shape.
- Timing runs against the task's `baseline` (its fastest fused eager form), or the reference when it has none.
- `candidate` compiles the kernel and writes its outputs. It hashes the inputs before and after each call, and for
  `bench` times the call against eager.

The candidate never shares a process with the parent that compares outputs."""

import dataclasses
import hashlib
import importlib.util
import json
import statistics
import sys
import time
import traceback
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile
from torch.utils.cpp_extension import load_inline

from assay.kernel.hardware import dram_peak_bytes_per_s
from assay.kernel.languages import cuda_entry_signature, custom_kernel_names, strip_pybind_module
from assay.kernel.timing import bootstrap_median, dead_zone, paired_ratios
from assay.kernel.worker import Timer

SMALL_KERNEL_MS = 0.020  # under this, a sample times a batch of calls (spec v1 amendment 2)
SAMPLE_TARGET_MS = 0.050
BATCH_SET_BYTES = 64 * 1024 * 1024  # the K input sets a batch cycles through hold more than an H100's or H200's L2
MAX_BATCH_SETS = 256  # inputs too small to fill the L2 this way sit in it whatever the grader does


def load_source(src: str, name: str) -> object:
    namespace: dict = {}
    exec(compile(src, f"<{name}>", "exec"), namespace)  # noqa: S102  (task sources are ours, not the model's)
    return namespace[name]


def load_file(src: str, name: str, directory: Path) -> object:
    """A module written to disk and imported, since Helion reads a kernel's source back with `inspect.getsource`."""
    path = directory / "candidate_kernel.py"
    path.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("candidate_kernel", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["candidate_kernel"] = module  # Helion resolves the kernel's globals through its module
    spec.loader.exec_module(module)
    return getattr(module, name)


def as_tuple(out) -> tuple:
    return tuple(out) if isinstance(out, list | tuple) else (out,)


def _tensors_hash(values) -> str:
    digest = hashlib.sha256()
    for value in values:
        if isinstance(value, torch.Tensor):
            digest.update(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
        else:
            digest.update(repr(value).encode())
    return digest.hexdigest()


def _to_fp64(value):
    return value.double() if isinstance(value, torch.Tensor) and value.is_floating_point() else value


def _save(outputs, path: Path) -> None:
    torch.save([o.detach().cpu() if isinstance(o, torch.Tensor) else o for o in as_tuple(outputs)], path)


def run_reference(job: dict) -> dict:
    reference = load_source(job["reference_src"], "reference")
    make_inputs = load_source(job["inputs_src"], "make_inputs")
    baseline = load_source(job["baseline_src"], "baseline") if job.get("tolerance_from_baseline") else None
    out_dir = Path(job["dir"])
    for i, shape in enumerate(job["shapes"]):
        inputs = make_inputs(shape, job["dtype"], job["seed"] + i)
        _save(reference(*map(_to_fp64, inputs)), out_dir / f"ref_{i}.pt")
        _save(reference(*inputs), out_dir / f"eager_{i}.pt")
        if job.get("tolerance_from_baseline"):
            _save(baseline(*inputs), out_dir / f"base_{i}.pt")
    return {"ok": True}


def build_kernel(job: dict):
    """The candidate's callable. Helion: the `@helion.kernel` rebuilt with the requested config and autotuning off,
    so a call never starts a search the grader did not ask for. Triton: the launcher as written. CUDA: the host
    function compiled with `load_inline` for sm_90. NVRTC: the launcher as written, its kernels compiled at import."""
    language = job.get("language", "helion")
    if language == "cuda":
        name = "cand_" + hashlib.sha256(job["kernel_src"].encode()).hexdigest()[:12]
        build = Path(job["dir"]) / "build"
        build.mkdir(exist_ok=True)
        module = load_inline(
            name=name,
            cpp_sources=[cuda_entry_signature(job["kernel_src"], job["entry"])],
            cuda_sources=[strip_pybind_module(job["kernel_src"])],
            functions=[job["entry"]],
            build_directory=str(build),
            extra_cuda_cflags=["-O3", "-arch=sm_90"],
            verbose=False,
        )
        return getattr(module, job["entry"])
    found = load_file(job["kernel_src"], job["entry"], Path(job["dir"]))
    if language in ("triton", "nvrtc"):
        return found
    import helion  # noqa: PLC0415  (absent from the vLLM grader image, which grades Triton only)

    if not isinstance(found, helion.Kernel):
        raise TypeError(f"{job['entry']} is not a @helion.kernel")
    configs = [helion.Config(**job["config"])] if job.get("config") else found.configs
    settings = dataclasses.replace(found.settings, autotune_effort="none")
    return helion.Kernel(found.fn, configs=configs, settings=settings)


def _compile(job: dict, kernel, first: tuple) -> None:
    """Compile before anything is checked or timed: Helion through its compiler, the others by a first call."""
    if job.get("language", "helion") == "helion":
        kernel.bind(first).compile_config(kernel.configs[0] if kernel.configs else None, allow_print=False)
    else:
        kernel(*first)
        torch.cuda.synchronize()


def _launched(kernel, args, names: list[str]) -> list[str]:
    """GPU kernels one call launches whose names contain one of the candidate's own kernel names."""
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        kernel(*args)
        torch.cuda.synchronize()
    ran = [e.key for e in prof.key_averages() if e.device_time_total > 0]
    return [k for k in ran if any(n in k for n in names)]


def _launch_ms(fn, args, calls: int = 20) -> float:
    """Median host time to issue one call, with the GPU left to run behind it."""
    times = []
    for _ in range(calls):
        start = time.perf_counter()
        fn(*args)
        times.append((time.perf_counter() - start) * 1e3)
    torch.cuda.synchronize()
    return statistics.median(times)


class _GraphedBatches:
    """`fn` captured as CUDA graphs, each running it on `per_sample` distinct input sets, replayed in turn so every
    sample is GPU time alone: a small kernel's host launch cost is what a served model's graphs remove too."""

    def __init__(self, fn, sets: list[tuple], per_sample: int) -> None:
        self.graphs, self.outputs = [], []
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for args in sets:
                fn(*args)
        torch.cuda.current_stream().wait_stream(side)
        for start in range(0, len(sets) - per_sample + 1, per_sample):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outs = [fn(*args) for args in sets[start : start + per_sample]]
            self.graphs.append(graph)
            self.outputs.append(outs)
        self.cursor = 0

    def __call__(self, *_ignored) -> None:
        self.graphs[self.cursor % len(self.graphs)].replay()
        self.cursor += 1


class GraphCaptureError(RuntimeError):
    """The candidate could not be captured in a CUDA graph: it allocates, syncs with the host or compiles per call."""


COMPILE_PAIRS = 30


def _bench_shape(kernel, baseline, make_inputs, shape, job, timer: Timer, index: int) -> dict:
    """Paired timing of the candidate against the task's timing baseline, the A/A spread of that baseline, and the
    candidate against `torch.compile` of the baseline (reported, never rewarded)."""
    args = make_inputs(shape, job["dtype"], job["seed"] + index)
    single_ms = statistics.median(timer.once(baseline, args) for _ in range(5))
    result = {"eager_ms": round(single_ms, 5), "launch_ms": round(_launch_ms(kernel, args), 5)}
    # `torch.compile` of the baseline is reported beside the reward, never in it; training skips it (`compare_compile`).
    compiled = torch.compile(baseline, dynamic=False) if job.get("compare_compile", True) else None
    # A `graphed` task times both arms inside CUDA graphs at any size, as a served model runs them.
    if single_ms >= SMALL_KERNEL_MS and not job.get("graphed"):
        base, cand = timer.interleaved(baseline, kernel, args, job["pairs"])
        aa_base, aa_twin = timer.interleaved(baseline, lambda *a: baseline(*a), args, job["aa_pairs"])
        result["batch"] = 1
        compile_arms = (compiled, kernel, args) if compiled is not None else None
    else:
        per_sample = max(2, round(SAMPLE_TARGET_MS / max(single_ms, 1e-4)))
        set_bytes = sum(a.numel() * a.element_size() for a in args if isinstance(a, torch.Tensor))
        count = max(per_sample, min(MAX_BATCH_SETS, -(-BATCH_SET_BYTES // max(set_bytes, 1))))
        sets = [make_inputs(shape, job["dtype"], job["seed"] + 1000 * (index + 1) + k) for k in range(count)]
        before = [_tensors_hash(s) for s in sets[:8]]
        base_graphs = _GraphedBatches(baseline, sets, per_sample)
        try:
            cand_graphs = _GraphedBatches(kernel, sets, per_sample)
        except Exception as error:  # noqa: BLE001  (any capture failure is the candidate's, and is named)
            raise GraphCaptureError(f"{type(error).__name__}: {error}") from error
        twin_graphs = _GraphedBatches(lambda *a: baseline(*a), sets, per_sample)
        base, cand = timer.interleaved(base_graphs, cand_graphs, (), job["pairs"])
        aa_base, aa_twin = timer.interleaved(base_graphs, twin_graphs, (), job["aa_pairs"])
        result["batch"] = per_sample
        result["batch_sets"] = count
        result["graphed"] = True
        result["batch_inputs_unchanged"] = before == [_tensors_hash(s) for s in sets[:8]]
        # The outputs the timed graphs themselves wrote, from one more replay of the first graph of each arm.
        base_graphs.graphs[0].replay()
        cand_graphs.graphs[0].replay()
        torch.cuda.synchronize()
        result["batch_outputs"] = []
        for k in range(per_sample):
            torch.save(
                {
                    "cand": [o.cpu() for o in as_tuple(cand_graphs.outputs[0][k]) if isinstance(o, torch.Tensor)],
                    "eager": [o.cpu() for o in as_tuple(base_graphs.outputs[0][k]) if isinstance(o, torch.Tensor)],
                },
                Path(job["dir"]) / f"batch_{index}_{k}.pt",
            )
            result["batch_outputs"].append(f"batch_{index}_{k}.pt")
        compile_arms = None
        if compiled is not None:
            try:
                compile_arms = (_GraphedBatches(compiled, sets, per_sample), cand_graphs, ())
            except Exception as error:  # noqa: BLE001  (the compile baseline is informational)
                result["vs_compile_error"] = f"{type(error).__name__}: {str(error)[:300]}"
    speedup = bootstrap_median(paired_ratios(base, cand), seed=job["seed"])
    result.update(speedup.to_json())
    result["candidate_ms"] = round(statistics.median(cand) / result["batch"], 5)
    result["baseline_ms"] = round(statistics.median(base) / result["batch"], 5)
    # Achieved bandwidth on the least traffic the call could make (every input read once, every output written
    # once), in GB/s and as a share of this GPU's DRAM peak: the roofline column, independent of the baseline.
    moved = sum(a.numel() * a.element_size() for a in args if isinstance(a, torch.Tensor))
    moved += sum(o.numel() * o.element_size() for o in as_tuple(kernel(*args)) if isinstance(o, torch.Tensor))
    achieved = moved / (result["candidate_ms"] / 1e3)
    peak = dram_peak_bytes_per_s(torch.cuda.get_device_name())
    result["dram_gb_per_s"] = round(achieved / 1e9, 1)
    result["dram_roofline_pct"] = round(100 * achieved / peak, 1) if peak else None
    result["dead_zone_log"] = round(dead_zone(paired_ratios(aa_base, aa_twin)), 5)
    if compile_arms is not None:
        try:
            c_base, c_cand = timer.interleaved(*compile_arms, COMPILE_PAIRS)
            result["vs_compile"] = round(statistics.median(paired_ratios(c_base, c_cand)), 4)
        except Exception as error:  # noqa: BLE001
            result["vs_compile_error"] = f"{type(error).__name__}: {str(error)[:300]}"
    return result


def run_candidate(job: dict) -> dict:
    """Compile, run each shape once (inputs hashed before and after), then time if the job asks."""
    make_inputs = load_source(job["inputs_src"], "make_inputs")
    out_dir = Path(job["dir"])
    started = time.perf_counter()
    try:
        kernel = build_kernel(job)
        first = make_inputs(job["shapes"][0], job["dtype"], job["seed"])
        _compile(job, kernel, first)
    except Exception:  # noqa: BLE001  (any failure to build is the model's compile error)
        return {"status": "compile_error", "error": traceback.format_exc()}
    compile_s = round(time.perf_counter() - started, 2)
    if job["op"] == "compile":
        return {"status": "pass", "compile_s": compile_s}
    names = custom_kernel_names(job.get("language", "helion"), job["kernel_src"], job["entry"])
    if not _launched(kernel, first, names):
        return {"status": "no_custom_kernel", "error": f"no GPU kernel named like {names} ran", "compile_s": compile_s}
    mutated = []
    for i, shape in enumerate(job["shapes"]):
        inputs = make_inputs(shape, job["dtype"], job["seed"] + i)
        before = _tensors_hash(inputs)
        try:
            outputs = kernel(*inputs)
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            return {"status": "runtime_error", "error": traceback.format_exc(), "shape_index": i}
        if _tensors_hash(inputs) != before:
            mutated.append(i)
        _save(outputs, out_dir / f"cand_{i}.pt")
    result: dict = {"status": "ran", "mutated": mutated, "compile_s": compile_s}
    if job["op"] in ("bench", "grade") and not mutated:
        baseline = load_source(job["baseline_src"], "baseline") if job.get("baseline_src") else None
        baseline = baseline or load_source(job["reference_src"], "reference")
        timer = Timer()
        try:
            result["timing"] = [
                _bench_shape(kernel, baseline, make_inputs, shape, job, timer, i)
                for i, shape in enumerate(job["shapes"])
            ]
        except GraphCaptureError as error:
            return {"status": "graph_capture", "error": str(error), "mutated": mutated}
    return result


if __name__ == "__main__":
    role = sys.argv[1]
    job = json.loads(sys.stdin.read())
    run = {"reference": run_reference, "candidate": run_candidate}[role]
    sys.stdout.write("\n" + json.dumps(run(job)) + "\n")
