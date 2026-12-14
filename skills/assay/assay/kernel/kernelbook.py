"""KernelBook (GPUMODE/KernelBook) rows as grader tasks. A row is an `nn.Module` with `get_inputs()` and
`get_init_inputs()`; its parameters and floating buffers become explicit kernel inputs, and its toy size (usually 4)
becomes the shape dimension `n`, scaled so every input holds 1M to 16M elements. Stages: `select` (static, no torch:
license, source and op filters, op-signature dedupe), `kernelbook_probe` (runs each row in a sandbox), `build`."""

import ast
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

from assay.kernel.task import ShapeFamily, Task

PERMISSIVE_LICENSES = frozenset(
    {"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "BSD-3-Clause-Clear", "ECL-2.0", "X11", "zlib-acknowledgement"}
)
ALLOWED_IMPORTS = frozenset(
    {"torch", "math", "typing", "collections", "functools", "itertools", "numbers", "abc", "warnings", "numpy", "__future__"}
)
# Calls a forward cannot make: randomness (initializers may use it, since weights arrive as inputs), host round trips,
# I/O and escape hatches. Functional dropout is left to the probe, which finds it nondeterministic unless it is gated
# on `self.training`.
RANDOM_CALLS = frozenset(
    {
        "rand", "randn", "randint", "rand_like", "randn_like", "randint_like", "randperm", "bernoulli", "multinomial",
        "normal", "normal_", "uniform_", "exponential_", "rrelu", "manual_seed",
    }
)
HOST_CALLS = frozenset(
    {
        "item", "cpu", "numpy", "tolist", "cuda", "print", "open", "exec", "eval", "compile", "__import__", "input",
        "register_hook", "nonzero", "unique", "masked_select",
    }
)
INIT_FUNCTIONS = frozenset({"__init__", "reset_parameters", "init_weights", "_init_weights", "_reset_parameters"})
HARNESS_FUNCTIONS = frozenset({"get_inputs", "get_init_inputs"})
# Calls that carry no arithmetic of their own and so do not distinguish one task from another.
NEUTRAL_CALLS = frozenset(
    {
        "super", "__init__", "size", "dim", "view", "reshape", "contiguous", "unsqueeze", "squeeze", "permute",
        "transpose", "expand", "expand_as", "flatten", "float", "type_as", "to", "len", "range", "isinstance", "int",
        "Parameter", "ones", "zeros", "tensor", "Sequential", "ModuleList", "append", "list", "tuple", "eps",
        "register_buffer", "zeros_like", "ones_like", "empty", "empty_like", "numel", "chunk", "split",
    }
)
TOY_ELEMENTS = (1 << 20, 1 << 24)  # each scaled input holds 1M to 16M elements
MULTIPLE_OF = 8
MAX_OPS = {"L1": 2, "L2": 8}
OPERATORS = frozenset({"Add", "Sub", "Mult", "Div", "FloorDiv", "Mod", "Pow", "MatMult", "USub"})


def _call_name(node: ast.Call) -> str:
    func = node.func
    return func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""


def _layer_names(tree: ast.Module) -> set[str]:
    """`nn.<Layer>` constructors and base classes, which are ops of their own (`nn.Conv2d`, `nn.LayerNorm`)."""
    nodes = [n.func for n in ast.walk(tree) if isinstance(n, ast.Call)]
    nodes += [base for n in ast.walk(tree) if isinstance(n, ast.ClassDef) for base in n.bases]
    return {
        n.attr
        for n in nodes
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == "nn" and n.attr != "Module"
    }


def _calls_outside_harness(tree: ast.Module) -> list[tuple[str, str]]:
    """(call name, enclosing function name) for every call outside `get_inputs` and `get_init_inputs`; arithmetic
    operators count as calls named after the operator (`Mult`, `Pow`)."""
    found = []

    def visit(node: ast.AST, function: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                if child.name not in HARNESS_FUNCTIONS:
                    visit(child, child.name)
                continue
            if isinstance(child, ast.Call):
                found.append((_call_name(child), function))
            elif isinstance(child, ast.BinOp | ast.UnaryOp | ast.AugAssign):
                found.append((child.op.__class__.__name__, function))
            visit(child, function)

    visit(tree, "")
    return found


def op_signature(source: str) -> tuple[str, ...]:
    """The sorted multiset of arithmetic calls, layers and operators a source applies outside its input harness,
    lower-cased, without layout and bookkeeping calls: two near-copies of one softmax share it whatever their names."""
    tree = ast.parse(source)
    layers = _layer_names(tree)
    names = [name for name, _ in _calls_outside_harness(tree)]
    names += sorted(layers - set(names))  # a layer used only as a base class
    skip = NEUTRAL_CALLS | {"forward", "reference", "make_inputs"}
    kept = [n for n in names if n and n not in skip and (n in layers or n in OPERATORS or not n[0].isupper())]
    return tuple(sorted(n.lower() for n in kept))


def reject_reason(row: dict) -> str | None:
    """Why a row cannot become a task before anything runs, or None."""
    licenses = row.get("licenses") or []
    if not licenses or not set(licenses) <= PERMISSIVE_LICENSES:
        return "license"
    try:
        tree = ast.parse(row["python_code"])
    except SyntaxError:
        return "syntax"
    defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef | ast.ClassDef)}
    if not {"get_inputs", "get_init_inputs", row["entry_point"]} <= defined:
        return "missing-entry"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import | ast.ImportFrom):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if any(m.split(".")[0] not in ALLOWED_IMPORTS for m in modules):
                return "import"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__") and node.attr != "__init__":
            return "dunder"
    for name, call in _calls_outside_harness(tree):
        if name in HOST_CALLS or (name in RANDOM_CALLS and call not in INIT_FUNCTIONS):
            return f"call:{name}"
    entry = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == row["entry_point"])
    forward = next((n for n in entry.body if isinstance(n, ast.FunctionDef) and n.name == "forward"), None)
    if forward is None:
        return "no-forward"
    for node in ast.walk(forward):  # forward must not keep state between calls
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AugAssign) else []
        if any(isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self" for t in targets):
            return "forward-mutates-self"
    return None


def level(signature: tuple[str, ...]) -> str | None:
    """L1 for one or two distinct ops, L2 up to eight, None above (fusion-heavy rows go to a later pass)."""
    distinct = len(set(signature))
    return next((lvl for lvl, cap in MAX_OPS.items() if 1 <= distinct <= cap), None)


def select(rows: list[dict], existing_sources: list[str]) -> tuple[list[dict], Counter]:
    """Rows that pass the static filters, one per op signature and none sharing a signature with an existing task,
    each tagged with its `signature` and `level`. Also returns the count of rejections by reason."""
    taken = {op_signature(src) for src in existing_sources}
    kept, reasons = [], Counter()
    for row in rows:
        reason = reject_reason(row)
        if reason is None:
            sig = op_signature(row["python_code"])
            lvl = level(sig)
            reason = "level" if lvl is None else "duplicate" if sig in taken else None
        if reason:
            reasons[reason.split(":")[0]] += 1
            continue
        taken.add(sig)
        kept.append({**row, "signature": list(sig), "level": lvl})
    return kept, reasons


def scale_range(templates: list[list]) -> tuple[int, int] | None:
    """The range of `n`, a multiple of 8, over which the largest input (shape templates with "n" for the scaled
    dimension) holds 1M to 16M elements; None when no input scales or the range is empty."""
    best = None
    for shape in templates:
        k = sum(1 for d in shape if d == "n")
        if k == 0:
            continue
        fixed = math.prod(d for d in shape if d != "n")
        lo = math.ceil((TOY_ELEMENTS[0] / fixed) ** (1 / k) / MULTIPLE_OF) * MULTIPLE_OF
        hi = math.floor((TOY_ELEMENTS[1] / fixed) ** (1 / k) / MULTIPLE_OF) * MULTIPLE_OF
        if best is None or k > best[0]:
            best = (k, max(lo, MULTIPLE_OF), hi)
    if best is None or best[2] < best[1]:
        return None
    return best[1], best[2]


def _strip_harness(source: str) -> str:
    """The row's source without `get_inputs` and `get_init_inputs`, which the task replaces."""
    tree = ast.parse(source)
    lines = source.splitlines()
    for node in sorted(tree.body, key=lambda n: -n.lineno):
        if isinstance(node, ast.FunctionDef) and node.name in ("get_inputs", "get_init_inputs"):
            start = node.lineno - 1 - len(node.decorator_list)
            del lines[start : node.end_lineno]
    return re.sub(r"\n{3,}", "\n\n\n", "\n".join(lines)).strip() + "\n"


def _substitute(template, n_expr: str) -> str:
    """Python source for an init-argument template, with every {"$n": 1} marker replaced by `n_expr`."""
    if isinstance(template, dict) and template.keys() == {"$n"}:
        return n_expr
    if isinstance(template, dict):
        return "{" + ", ".join(f"{k!r}: {_substitute(v, n_expr)}" for k, v in template.items()) + "}"
    if isinstance(template, list):
        return "[" + ", ".join(_substitute(v, n_expr) for v in template) + "]"
    return repr(template)


REFERENCE_TAIL = """

_MODULES = {{}}


def _module(n, like):
    key = (n, like.device, like.dtype)
    if key not in _MODULES:
        args, kwargs = {init_args}, {init_kwargs}
        _MODULES[key] = {cls}(*args, **kwargs).to(like.device, like.dtype).eval()
    return _MODULES[key]


def reference({params}):
    n = {act0}.shape[{n_axis}]
    state = {{{state}}}
    return torch.func.functional_call(_module(n, {act0}), state, ({acts},))
"""

INPUTS_TAIL = """

_STATE = {{}}


def _state(n, dt):
    if (n, dt) not in _STATE:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            args, kwargs = {init_args}, {init_kwargs}
            module = {cls}(*args, **kwargs).to("cuda", dt).eval()
        params = [module.get_parameter(name).detach() for name in {param_names!r}]
        buffers = [module.get_buffer(name).detach() for name in {buffer_names!r}]
        _STATE[(n, dt)] = (params, buffers)
    return _STATE[(n, dt)]


def make_inputs(shape, dtype, seed):
    n = shape["n"]
    dt = getattr(torch, dtype)
    g = torch.Generator(device="cuda").manual_seed(seed)
    acts = tuple(
        (torch.rand if nonneg else torch.randn)(*[n if d == "n" else d for d in dims], device="cuda", dtype=dt, generator=g)
        for dims, nonneg in {acts!r}
    )
    params, buffers = _state(n, dt)
    # Seeded perturbations, so a kernel that ignores a weight (a LayerNorm gamma of ones) does not pass by accident.
    params = tuple(p + 0.1 * (p.abs().mean() + 1e-3) * torch.randn(p.shape, device="cuda", dtype=dt, generator=g) for p in params)
    return acts + params + tuple(b.clone() for b in buffers)
"""


def arg_name(name: str) -> str:
    return re.sub(r"\W", "_", name)


def build_task(row: dict, probe: dict, split: str) -> Task:
    """The grader task for a row its probe passed. `probe` holds the forward's argument names, the activation shape
    templates and sign, the init-argument templates, the floating parameter and buffer names, and the `n` range."""
    body = _strip_harness(row["python_code"])
    act_names = probe["forward_args"]
    state_names = probe["param_names"] + probe["buffer_names"]
    arg_names = act_names + [arg_name(s) for s in state_names]
    n_input, n_axis = probe["n_locator"]
    init = {"init_args": _substitute(probe["init_args"], "n"), "init_kwargs": _substitute(probe["init_kwargs"], "n")}
    reference_src = body + REFERENCE_TAIL.format(
        cls=row["entry_point"],
        params=", ".join(arg_names),
        act0=act_names[n_input],
        n_axis=n_axis,
        state=", ".join(f"{s!r}: {arg_name(s)}" for s in state_names),
        acts=", ".join(act_names),
        **init,
    )
    inputs_src = body + INPUTS_TAIL.format(
        cls=row["entry_point"],
        param_names=probe["param_names"],
        buffer_names=probe["buffer_names"],
        acts=[(dims, nonneg) for dims, nonneg in zip(probe["act_templates"], probe["act_nonneg"], strict=True)],
        **init,
    )
    lo, hi = probe["n_range"]
    entry = re.sub(r"(?<!^)(?=[A-Z])", "_", row["entry_point"]).lower()
    mid = max(lo, min(hi, round(math.sqrt(lo * hi) / MULTIPLE_OF) * MULTIPLE_OF))
    return Task(
        task_id=f"kb-{row['uuid']}-{entry}",
        family=f"kernelbook-{row['level'].lower()}",
        entry=entry,
        signature="(" + ", ".join(f"{a}: torch.Tensor" for a in arg_names) + ")",
        reference_src=reference_src,
        inputs_src=inputs_src,
        shapes=ShapeFamily({"n": (lo, hi)}, MULTIPLE_OF),
        visible=tuple({"n": v} for v in sorted({lo, mid, hi})),
        dtypes=("float32",),
        split=split,
        notes=f"KernelBook {row['repo_name']} ({', '.join(row['licenses'])}); module parameters are passed as inputs",
        extra={"source": "GPUMODE/KernelBook", "uuid": row["uuid"], "level": row["level"], "signature": row["signature"]},
    )


def _read_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str]) -> None:
    """`select rows.jsonl existing_tasks.jsonl out.jsonl` | `build selected.jsonl probes.jsonl out.jsonl`.
    rows.jsonl is the dataset exported with pyarrow: `pq.read_table(path).to_pylist()`, one row per line."""
    command, *paths = argv
    if command == "select":
        existing = [json.loads(line)["reference_src"] for line in Path(paths[1]).read_text().splitlines() if line.strip()]
        kept, reasons = select(_read_jsonl(paths[0]), existing)
        Path(paths[2]).write_text("".join(json.dumps(r) + "\n" for r in kept), encoding="utf-8")
        print(json.dumps({"kept": len(kept), "levels": Counter(r["level"] for r in kept), "rejected": reasons}))
    elif command == "build":
        rows = {r["uuid"]: r for r in _read_jsonl(paths[0])}
        tasks = []
        for probe in _read_jsonl(paths[1]):
            if probe["ok"]:
                row = rows[probe["uuid"]]
                tasks.append(build_task(row, probe, "val" if row["uuid"] % 10 == 0 else "train"))
        Path(paths[2]).write_text("".join(json.dumps(t.to_json()) + "\n" for t in tasks), encoding="utf-8")
        print(json.dumps({"tasks": len(tasks), "splits": Counter(t.split for t in tasks)}))
    else:
        raise SystemExit(f"unknown command {command!r}: select or build")


if __name__ == "__main__":
    main(sys.argv[1:])
