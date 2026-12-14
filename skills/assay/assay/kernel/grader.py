"""One grader call end to end:
1. static checks;
2. the reference process;
3. the candidate process;
4. the comparison, done here on fp64.

Returns a `Record`. Runs on the GPU host. The two processes are `assay.kernel.execute`."""

import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from assay.kernel.languages import check_source
from assay.kernel.pool import WorkerPool
from assay.kernel.records import TIMING_MODES, Record, Request, clip_error, source_hash
from assay.kernel.static import check_config
from assay.kernel.task import Task, tolerance
from assay.kernel.timing import Speedup, reward

VISIBLE_SEED = 1234
# Reference outputs are a pure function of (reference, inputs, shapes, dtype, seed): cached on the grader's own disk.
REFERENCE_CACHE = Path(os.environ.get("ASSAY_REFERENCE_CACHE", "/tmp/assay-reference-cache"))
HIDDEN_SHAPES = 3
TIMEOUT_S = {"compile": 180, "test": 300, "bench": 600, "grade": 900, "profile": 480}


def _run(role: str, job: dict, timeout: float, module: str = "assay.kernel.execute") -> dict:
    done = subprocess.run(
        [sys.executable, "-m", module, role],
        input=json.dumps(job),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if done.returncode:
        raise RuntimeError(done.stderr[-6000:] or f"{role} exited {done.returncode}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def _reference(job: dict, runner, out_dir: Path) -> None:
    """The fp64 reference and eager outputs for the job's shapes in `out_dir`, computed once per key and then copied
    from the cache: `test` and `bench` use the visible shapes at a fixed seed, so most calls skip the worker."""
    from_baseline = job.get("tolerance_from_baseline", False)
    keyed = [job["reference_src"], job["inputs_src"], job["shapes"], job["dtype"], job["seed"]]
    keyed += [job["baseline_src"]] if from_baseline else []
    key = hashlib.sha256(json.dumps(keyed).encode()).hexdigest()[:24]
    cached = REFERENCE_CACHE / key
    kinds = ("ref", "eager", "base") if from_baseline else ("ref", "eager")
    names = [f"{kind}_{i}.pt" for i in range(len(job["shapes"])) for kind in kinds]
    if not all((cached / n).exists() for n in names):
        runner("reference", job, TIMEOUT_S["test"])
        staging = REFERENCE_CACHE / f".{key}.{os.getpid()}"
        staging.mkdir(parents=True, exist_ok=True)
        for n in names:
            shutil.copyfile(out_dir / n, staging / n)
        staging.replace(cached) if not cached.exists() else shutil.rmtree(staging)
        return
    for n in names:
        shutil.copyfile(cached / n, out_dir / n)  # a copy, so nothing in the job directory can reach the cache


def scaled_error(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    """max |c - r| / (1 + |r|) on fp64; a shape or NaN mismatch is infinite."""
    if candidate.shape != reference.shape:
        return math.inf
    c, r = candidate.double().cuda(), reference.double().cuda()
    if torch.isnan(c).any() and not torch.isnan(r).any():
        return math.inf
    return float(((c - r).abs() / (1 + r.abs())).nan_to_num(0.0).max()) if c.numel() else 0.0


def relative_error(candidate: torch.Tensor, reference: torch.Tensor) -> float:
    """||c - r||_2 / ||r||_2 on fp64, 0 for an all-zero reference. The scaled error alone passes an all-zero output
    wherever |r| stays under the tolerance (a bf16 softmax over 4,096 columns), which this norm refuses."""
    c, r = candidate.double().cuda(), reference.double().cuda()
    norm = float(r.nan_to_num(0.0).norm())
    return float((c - r).nan_to_num(0.0).norm()) / norm if norm else 0.0


def mismatch(candidate, reference, index: int) -> str | None:
    """Why an output's error is infinite, in words the model can act on; None when it is finite."""
    if not isinstance(candidate, torch.Tensor):
        return f"output {index}: got {type(candidate).__name__}, want a tensor"
    if candidate.shape != reference.shape:
        return f"output {index}: shape {list(candidate.shape)}, want {list(reference.shape)}"
    if torch.isnan(candidate).any() and not torch.isnan(reference).any():
        bad = int(torch.isnan(candidate).sum())
        return f"output {index}: {bad} of {candidate.numel()} values are NaN where the reference has none"
    return None


def _compare(out_dir: Path, i: int, dtype: str) -> dict:
    """The candidate's scaled error per output against fp64, and the tolerance from eager's own error, or from the
    timing baseline's when the task allows the production kernel's numerics (`tolerance_from_baseline`)."""
    ref = torch.load(out_dir / f"ref_{i}.pt")
    eager = torch.load(out_dir / f"eager_{i}.pt")
    base_file = out_dir / f"base_{i}.pt"
    base = torch.load(base_file) if base_file.exists() else [None] * len(ref)
    cand = torch.load(out_dir / f"cand_{i}.pt")
    if len(cand) != len(ref):
        return {"error": math.inf, "tolerance": 0.0, "passed": False, "detail": f"{len(cand)} outputs, want {len(ref)}"}
    errors, tols, relative, details = [], [], [], []
    for i_out, (c, e, b, r) in enumerate(zip(cand, eager, base, ref, strict=True)):
        if not isinstance(r, torch.Tensor):
            errors.append(0.0 if c == r else math.inf)
            tols.append(0.0)
            continue
        if not isinstance(c, torch.Tensor):
            errors.append(math.inf)
            tols.append(0.0)
            details.append(mismatch(c, r, i_out))
            continue
        errors.append(scaled_error(c, r))
        if errors[-1] == math.inf:
            details.append(mismatch(c, r, i_out))
        tols.append(tolerance(dtype, max(scaled_error(e, r), scaled_error(b, r) if b is not None else 0.0)))
        if errors[-1] < math.inf:
            floor = max(relative_error(e, r), relative_error(b, r) if b is not None else 0.0)
            relative.append((relative_error(c, r), tolerance(dtype, floor)))
    passed = all(err <= tol for err, tol in zip(errors, tols, strict=True)) and all(e <= t for e, t in relative)
    record = {"error": max(errors), "tolerance": min(tols), "passed": passed}
    if relative:
        record["relative_error"] = max(e for e, _ in relative)
    found = [d for d in details if d]
    if found:
        record["detail"] = "; ".join(found)
    return record


def _batch_outputs_ok(out_dir: Path, names: list[str], limit: float) -> bool:
    """The graphed candidate's outputs within `limit` scaled error of the baseline's, on every timed input set."""
    for name in names:
        pair = torch.load(out_dir / name)
        if len(pair["cand"]) != len(pair["eager"]):
            return False
        for c, e in zip(pair["cand"], pair["eager"], strict=True):
            if scaled_error(c, e) > limit:
                return False
    return True


def grade(request: Request, task: Task, runner=_run) -> Record:
    record = Record(
        op=request.op,
        task_id=task.task_id,
        status="incomplete",
        source_hash=source_hash(request.kernel_src, request.config),
        call_index=request.call_index,
        episode=request.episode,
        language=request.language,
    )
    violations = check_config(request.config) + check_source(request.language, request.kernel_src, task.entry)
    if violations:
        record.status = "refused"
        record.reason = f"{len(violations)} static violation(s)"
        record.violations = [
            {"line": v.line, "rule": v.rule, "detail": v.detail, "policies": list(v.policies)} for v in violations
        ]
        record.reward = reward(False, None, 0.0)
        return record

    hidden = request.op == "grade"
    shapes = task.hidden_shapes(request.seed, HIDDEN_SHAPES) if hidden else [dict(s) for s in task.visible]
    if request.op == "profile":
        shapes = shapes[:1]
    seed = request.seed if hidden else VISIBLE_SEED
    dtype = task.dtypes[0]
    with tempfile.TemporaryDirectory(prefix="assay-kernel-") as tmp:
        job = {
            "op": request.op,
            "kernel_src": request.kernel_src,
            "config": request.config,
            "entry": task.entry,
            "reference_src": task.reference_src,
            "baseline_src": task.baseline_src,
            "language": request.language,
            "inputs_src": task.inputs_src,
            "shapes": shapes,
            "dtype": dtype,
            "seed": seed,
            "pairs": TIMING_MODES[request.timing][0],
            "aa_pairs": TIMING_MODES[request.timing][1],
            "compare_compile": TIMING_MODES[request.timing][2],
            "graphed": bool(task.extra.get("graphed")),
            "tolerance_from_baseline": bool(task.extra.get("tolerance_from_baseline")),
            "dir": tmp,
        }
        try:
            if request.op == "profile":
                result = runner("run", job, TIMEOUT_S["profile"], module="assay.kernel.profiling")
                record.status = result.pop("status")
                record.error = clip_error(result.pop("error", ""))
                record.profile = result
                return record
            if request.op != "compile":
                _reference(job, runner, Path(tmp))
            result = runner("candidate", job, TIMEOUT_S[request.op])
        except subprocess.TimeoutExpired:
            record.status, record.reason = "timeout", f"over {TIMEOUT_S[request.op]} s"
            record.reward = reward(False, None, 0.0)
            return record
        except RuntimeError as error:
            record.status, record.reason, record.error = "runtime_error", "worker process died", clip_error(str(error))
            record.reward = reward(False, None, 0.0)
            return record
        record.compile_s = result.get("compile_s")
        if result["status"] in ("compile_error", "runtime_error", "graph_capture", "no_custom_kernel"):
            record.status, record.error = result["status"], clip_error(result["error"])
            record.reward = reward(False, None, 0.0)
            return record
        if request.op == "compile":
            record.status = "pass"
            return record

        out_dir = Path(tmp)
        for i, shape in enumerate(shapes):
            entry = {"dims": shape, "dtype": dtype, **_compare(out_dir, i, dtype)}
            entry["mutated_inputs"] = i in result["mutated"]
            record.shapes.append(entry)
        if result["mutated"]:
            record.status, record.reason = "mutated_inputs", f"shapes {result['mutated']} changed their inputs"
        elif not all(s["passed"] for s in record.shapes):
            record.status = "wrong"
        else:
            record.status = "pass"
        timings = result.get("timing") or []
        # Candidate against baseline, both off fp64: the shapes' own tolerance bounds each, so twice it bounds the gap.
        limit = 2 * max(
            [s["tolerance"] for s in record.shapes] if job["tolerance_from_baseline"] else [tolerance(dtype, 0.0)]
        )
        for t in timings:
            if "batch_outputs" in t:
                unchanged = t.pop("batch_inputs_unchanged")
                t["batch_ok"] = unchanged and _batch_outputs_ok(out_dir, t["batch_outputs"], limit)
                del t["batch_outputs"]
                if not t["batch_ok"] and record.status == "pass":
                    record.status, record.reason = "wrong", "a batched call's output or inputs differ from eager"

    if timings:
        # Geometric mean over shapes; the zone is the widest A/A spread among them.
        logs = [math.log(t["speedup"]) for t in timings]
        lowers = [math.log(t["lower"]) for t in timings]
        uppers = [math.log(t["upper"]) for t in timings]
        n = len(timings)
        speedup = Speedup(math.exp(sum(logs) / n), math.exp(sum(lowers) / n), math.exp(sum(uppers) / n), TIMING_MODES[request.timing][0])
        zone = max(t["dead_zone_log"] for t in timings)
        record.timing = {**speedup.to_json(), "dead_zone_log": zone, "faster": speedup.is_faster, "shapes": timings}
        record.reward = reward(record.passed, speedup, zone)
    elif request.op == "test":
        record.reward = None
    if request.op in ("bench", "grade") and record.reward is None:
        record.reward = reward(False, None, 0.0)
    return record


def warm_runner(pool: WorkerPool):
    """A runner for `grade` that takes the reference and candidate roles from `pool`'s pre-spawned workers;
    `profile` keeps a fresh process, since ncu has to wrap one."""

    def run(role: str, job: dict, timeout: float, module: str = "assay.kernel.execute") -> dict:
        if module != "assay.kernel.execute":
            return _run(role, job, timeout, module)
        return pool.run(role, job, timeout)

    return run


def main() -> None:
    """`python -m assay.kernel.grader tasks.jsonl requests.jsonl`: one record per request line, as JSON lines."""
    tasks = {t.task_id: t for t in map(Task.from_json, map(json.loads, Path(sys.argv[1]).read_text().splitlines()))}
    for line in Path(sys.argv[2]).read_text().splitlines():
        if line.strip():
            request = Request.from_json(json.loads(line))
            sys.stdout.write(json.dumps(grade(request, tasks[request.task_id]).to_json()) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
