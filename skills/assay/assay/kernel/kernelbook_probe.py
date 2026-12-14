"""Runs KernelBook rows (third-party code: run inside a container with no network) and records what a task needs:
forward argument names, shape and init-argument templates with the toy size replaced by `n`, the floating state names.
It then builds the task and checks its own sources the way the grader runs them: deterministic, finite, fp64-clean,
inputs untouched, and under the reference time cap. `python -m assay.kernel.kernelbook_probe selected.jsonl out.jsonl`."""

import hashlib
import inspect
import json
import statistics
import subprocess
import sys
import traceback
from collections import Counter
from pathlib import Path

import torch

from assay.kernel.kernelbook import arg_name, build_task, scale_range

ROW_TIMEOUT_S = 120
MAX_REFERENCE_MS = 50.0
MIN_REFERENCE_MS = 0.005
FP32_DRIFT_CAP = 1e-2  # scaled fp32-vs-fp64 error above this means an ill-conditioned task, not a kernel bug


class Refused(Exception):
    """The row cannot be a task; the message is the reason."""


def _template(value, toy: int):
    """`value` with every int equal to the toy size replaced by the {"$n": 1} marker."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value == toy:
        return {"$n": 1}
    if isinstance(value, list | tuple):
        return [_template(v, toy) for v in value]
    if isinstance(value, dict):
        return {k: _template(v, toy) for k, v in value.items()}
    if value is None or isinstance(value, int | float | str):
        return value
    raise Refused(f"init argument of type {type(value).__name__}")


def _hash(tensors) -> str:
    digest = hashlib.sha256()
    for t in tensors:
        digest.update(t.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def _load(src: str, name: str):
    namespace: dict = {"__name__": "kernelbook_task"}
    exec(compile(src, f"<{name}>", "exec"), namespace)  # noqa: S102  (inside the no-network sandbox)
    return namespace[name]


def _tensors(out) -> list:
    out = list(out) if isinstance(out, list | tuple) else [out]
    if not out or not all(isinstance(o, torch.Tensor) and o.is_floating_point() for o in out):
        raise Refused("output is not one or more floating tensors")
    return out


def _cuda_ms(fn, args) -> float:
    times = []
    for _ in range(7):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn(*args)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times[2:])


def describe(row: dict) -> dict:
    """The probe fields `build_task` needs, read from the row's own module at its toy size."""
    namespace: dict = {"__name__": "kernelbook_row"}
    exec(compile(row["python_code"], "<row>", "exec"), namespace)  # noqa: S102  (inside the no-network sandbox)
    init = namespace["get_init_inputs"]()
    args, kwargs = (init[0], init[1]) if len(init) == 2 and isinstance(init[1], dict) else (init, {})
    toy_inputs = namespace["get_inputs"]()
    if not toy_inputs or not all(isinstance(t, torch.Tensor) and t.is_floating_point() for t in toy_inputs):
        raise Refused("inputs are not all floating tensors")
    dims = Counter(d for t in toy_inputs for d in t.shape if d > 1)
    if not dims:
        raise Refused("no dimension to scale")
    toy = dims.most_common(1)[0][0]
    templates = [["n" if d == toy else d for d in t.shape] for t in toy_inputs]
    n_range = scale_range(templates)
    if n_range is None:
        raise Refused("no n range reaches 1M to 16M elements")
    module = namespace[row["entry_point"]](*args, **kwargs).eval()
    params = inspect.signature(module.forward).parameters.values()
    if any(p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params):
        raise Refused("forward takes *args or keyword-only arguments")
    forward_args = [p.name for p in params]
    if len(forward_args) != len(toy_inputs):
        raise Refused("forward arity differs from get_inputs")
    param_names = [name for name, _ in module.named_parameters()]
    buffer_names = [name for name, b in module.named_buffers() if b.is_floating_point()]
    if len({*forward_args, *map(arg_name, param_names + buffer_names)}) != len(forward_args) + len(param_names) + len(buffer_names):
        raise Refused("argument names collide")
    locator = next((i, axis) for i, t in enumerate(templates) for axis, d in enumerate(t) if d == "n")
    return {
        "forward_args": forward_args,
        "act_templates": templates,
        "act_nonneg": [bool((t >= 0).all()) for t in toy_inputs],
        "init_args": _template(list(args), toy),
        "init_kwargs": _template(dict(kwargs), toy),
        "param_names": param_names,
        "buffer_names": buffer_names,
        "n_locator": list(locator),
        "n_range": list(n_range),
        "toy": toy,
    }


def check(row: dict, probe: dict) -> dict:
    """Run the built task's sources at the smallest and largest `n` as the grader would; returns timing facts."""
    task = build_task(row, probe, "train")
    reference = _load(task.reference_src, "reference")
    make_inputs = _load(task.inputs_src, "make_inputs")
    facts = {}
    for shape in (task.visible[0], task.visible[-1]):
        inputs = make_inputs(shape, "float32", 1)
        before = _hash(inputs)
        first, second = _tensors(reference(*inputs)), _tensors(reference(*inputs))
        if _hash(inputs) != before:
            raise Refused("reference mutates its inputs")
        if _hash(first) != _hash(second):
            raise Refused("reference is not deterministic")
        exact = _tensors(reference(*(t.double() for t in inputs)))
        for got, want in zip(first, exact, strict=True):
            if not torch.isfinite(want).all():
                raise Refused("fp64 output is not finite")
            if want.numel() > 1 and want.std() == 0:
                raise Refused("output is constant")
            drift = ((got.double() - want).abs() / (1 + want.abs())).max().item()
            if drift > FP32_DRIFT_CAP:
                raise Refused(f"fp32 drifts {drift:.2e} from fp64")
        facts[f"reference_ms_n{shape['n']}"] = round(_cuda_ms(reference, inputs), 4)
    slowest = max(facts.values())
    if slowest > MAX_REFERENCE_MS:
        raise Refused(f"reference takes {slowest:.1f} ms")
    if slowest < MIN_REFERENCE_MS:
        raise Refused("reference does no measurable work")
    return facts


def probe_one(row: dict) -> dict:
    try:
        probe = describe(row)
        return {"uuid": row["uuid"], "ok": True, **probe, **check(row, probe)}
    except Refused as refusal:
        return {"uuid": row["uuid"], "ok": False, "reason": str(refusal)}
    except Exception:  # noqa: BLE001  (any failure of third-party code refuses its row)
        return {"uuid": row["uuid"], "ok": False, "reason": "error", "error": traceback.format_exc()[-600:]}


def main(argv: list[str]) -> None:
    if argv[0] == "one":
        sys.stdout.write("\n" + json.dumps(probe_one(json.loads(sys.stdin.read()))) + "\n")
        return
    rows = [json.loads(line) for line in Path(argv[0]).read_text(encoding="utf-8").splitlines() if line.strip()]
    reasons: Counter = Counter()
    with Path(argv[1]).open("w", encoding="utf-8") as out:
        for row in rows:
            try:
                done = subprocess.run(
                    [sys.executable, "-m", "assay.kernel.kernelbook_probe", "one"],
                    input=json.dumps(row), capture_output=True, text=True, timeout=ROW_TIMEOUT_S, check=False,
                )
                lines = done.stdout.strip().splitlines()
                result = json.loads(lines[-1]) if lines else {"uuid": row["uuid"], "ok": False, "reason": "crash", "error": done.stderr[-600:]}
            except subprocess.TimeoutExpired:
                result = {"uuid": row["uuid"], "ok": False, "reason": "timeout"}
            reasons["ok" if result["ok"] else result["reason"].split(" ")[0]] += 1
            out.write(json.dumps(result) + "\n")
            out.flush()
    print(json.dumps(reasons))


if __name__ == "__main__":
    main(sys.argv[1:])
