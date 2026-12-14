"""KernelBench (ScalingIntelligence/KernelBench, MIT) levels 1 and 2 as the held-out set: the 200 problem sources
pinned at `KERNELBENCH_COMMIT`, and `canonical_ops`, the op set a training task may not share with any of them. The
canonical form drops layout calls, `self.<module>` invocations and init-time draws, and folds the spellings of one op
(`nn.LayerNorm`, `F.layer_norm`; `x * y`, `torch.mul`; `conv2d`, `Conv3d`) into one name, so the gate compares
KernelBench's modules with generated and KernelBook references; a reviewed list adds the repeats another spelling
hides. `python -m assay.kernel.kernelbench gate tasks.jsonl [kept.jsonl]`."""

import ast
import json
import re
import sys
from pathlib import Path

from assay.kernel.kernelbook import HARNESS_FUNCTIONS, INIT_FUNCTIONS, NEUTRAL_CALLS, RANDOM_CALLS

KERNELBENCH_COMMIT = "423217d9fda91e0c2d67e4a43bf62f96f6d104f1"
PROBLEMS = Path(__file__).resolve().parent / "data/kernelbench/problems.jsonl"
# Calls that move, copy or cast a tensor and carry no arithmetic, beyond the ones KernelBook's dedupe already skips.
LAYOUT_CALLS = frozenset(
    {
        "detach",
        "clone",
        "half",
        "bfloat16",
        "double",
        "view_as",
        "reshape_as",
        "narrow",
        "select",
        "cat",
        "stack",
        "functional_call",
        "eval",
        "Dropout",
        "dropout",
        "Identity",
        "Module",
        "functional",
        "init",
        "parameter",
        "utils",
        "modules",
        "Parameter",
        "Sequential",
        "ModuleList",
        "ModuleDict",
        "forward",
    }
)
OPERATOR_NAMES = {
    "Add": "add",
    "Sub": "sub",
    "Mult": "mul",
    "Div": "div",
    "FloorDiv": "floordiv",
    "Mod": "mod",
    "Pow": "pow",
    "MatMult": "matmul",
    "USub": "neg",
}
# Spellings of one op, after lower-casing, dropping underscores and a trailing 1d/2d/3d.
ALIASES = {
    "multiply": "mul",
    "subtract": "sub",
    "divide": "div",
    "truediv": "div",
    "negative": "neg",
    "mm": "matmul",
    "bmm": "matmul",
    "square": "pow",
    "amax": "max",
    "amin": "min",
    "vectornorm": "norm",
    "crossentropyloss": "crossentropy",
    "kldivloss": "kldiv",
    "mseloss": "mse",
    "smoothl1loss": "smoothl1",
    "huberloss": "smoothl1",
    "tripletmarginloss": "tripletmargin",
}
# One-call ops that KernelBench writes out by hand: `x * torch.sigmoid(x)` is SiLU, `x / torch.norm(...)` normalize.
EXPANSIONS = {
    "silu": ("mul", "sigmoid"),
    "swish": ("mul", "sigmoid"),
    "softsign": ("abs", "add", "div"),
    "normalize": ("div", "norm"),
}
# Training tasks a review found to repeat a KernelBench problem in a spelling their op sets do not share: the task
# id and the problem it repeats.
REVIEWED_NEAR_DUPLICATES = {
    "gen-rms-norm-plain": "L1-36_RMSNorm",  # r * rsqrt(mean(r^2) + eps) against x / sqrt(mean(x^2) + eps)
    "gen-cumprod-floa": "L1-90_cumprod",  # its clamp only bounds the inputs
    "gen-cumprod-bflo": "L1-90_cumprod",
    "kb-405-normalize": "L1-39_L2Norm",  # x / x.pow(2).sum(1).pow(1/2)
    "kb-7885-hard_sigmoid": "L1-28_HardSigmoid",  # clamp((x + 1) / 2, 0, 1)
    "kb-17997-k_l_div_loss": "L1-98_KLDivLoss",  # kl_div of log_softmax against softmax
}


def _canonical(name: str) -> tuple[str, ...]:
    folded = re.sub(r"[123]d$", "", name.lower().replace("_", ""))
    folded = ALIASES.get(folded, folded)
    return EXPANSIONS.get(folded, (folded,))


def _call_name(node: ast.Call) -> str:
    func = node.func
    return func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""


def _is_self_call(node: ast.Call) -> bool:
    func = node.func
    return isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "self"


def _torch_nn_names(tree: ast.Module) -> tuple[set[str], set[str]]:
    """The names bound to `torch.nn` or `torch.nn.functional` (`nn`, `F`, `M` of `import torch.nn as M`), and the
    names imported from them (`from torch.nn import MaxPool2d`)."""
    modules, imported = {"nn", "F"}, set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules |= {a.asname for a in node.names if a.asname and a.name in ("torch.nn", "torch.nn.functional")}
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("torch"):
            for alias in node.names:
                if (node.module, alias.name) in (("torch", "nn"), ("torch.nn", "functional")):
                    modules.add(alias.asname or alias.name)
                elif node.module.startswith("torch.nn"):
                    imported.add(alias.asname or alias.name)
    return modules, imported


def _layers(tree: ast.Module) -> set[str]:
    """Every `torch.nn` layer or functional op the source names, called or not, and every name imported from
    `torch.nn` that it calls or subclasses: a module invoked as `self.conv(x)`, a layer held in a variable
    (`conv = nn.Conv2d`) and a subclass calling `super().forward(x)` all count as the layer."""
    modules, imported = _torch_nn_names(tree)
    found = {
        n.attr
        for n in ast.walk(tree)
        if isinstance(n, ast.Attribute)
        and (
            (isinstance(n.value, ast.Name) and n.value.id in modules)
            or (isinstance(n.value, ast.Attribute) and n.value.attr in ("nn", "functional"))
        )
    }
    callees = [n.func for n in ast.walk(tree) if isinstance(n, ast.Call)]
    callees += [base for n in ast.walk(tree) if isinstance(n, ast.ClassDef) for base in n.bases]
    return found | {c.id for c in callees if isinstance(c, ast.Name) and c.id in imported}


def _forward_ops(tree: ast.Module, local_names: set[str]) -> list[str]:
    """Calls and arithmetic operators inside the functions a forward can reach: every function but the initializers
    and the input harness, so module-level sizes (`N = 2048 * 2`) do not count. Skips `self.<x>(...)` invocations,
    bare-name calls to the module's own functions and classes, and the unary minus of a literal (`dim=-1`)."""
    found = []

    def visit(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                continue
            if isinstance(child, ast.Call) and not _is_self_call(child):
                name = _call_name(child)
                if name and not (isinstance(child.func, ast.Name) and name in local_names):
                    found.append(name)
            elif isinstance(child, ast.BinOp | ast.AugAssign) or (
                isinstance(child, ast.UnaryOp) and not isinstance(child.operand, ast.Constant)
            ):
                found.append(child.op.__class__.__name__)
            visit(child)

    for function in ast.walk(tree):
        if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef) and function.name not in (
            HARNESS_FUNCTIONS | INIT_FUNCTIONS
        ):
            visit(function)
    return found


def canonical_ops(source: str) -> frozenset[str]:
    """The distinct ops a module or reference applies, each under one canonical name (see the module docstring)."""
    tree = ast.parse(source)
    local_names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef | ast.ClassDef)}
    skip = NEUTRAL_CALLS | LAYOUT_CALLS | RANDOM_CALLS
    names = [OPERATOR_NAMES.get(n, n) for n in _forward_ops(tree, local_names)] + sorted(_layers(tree))
    return frozenset(op for n in names if n not in skip and not n.startswith("_") for op in _canonical(n))


def load_problems(path: Path = PROBLEMS) -> list[dict]:
    """KernelBench's level 1 and 2 problems: level, problem_id, name, file and source."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def held_out_op_sets(path: Path = PROBLEMS) -> dict[frozenset[str], list[str]]:
    """Each KernelBench op set, with the problems (`L1-19_ReLU`) that carry it."""
    sets: dict[frozenset[str], list[str]] = {}
    for p in load_problems(path):
        sets.setdefault(canonical_ops(p["source"]), []).append(f"L{p['level']}-{p['problem_id']}_{p['name']}")
    return sets


def gate(tasks: list[dict], path: Path = PROBLEMS) -> tuple[list[dict], dict[str, list[str]]]:
    """The tasks whose canonical op set no KernelBench problem shares and that no review found to repeat one, and
    the dropped ids with the problems each matched."""
    held = held_out_op_sets(path)
    kept, dropped = [], {}
    for task in tasks:
        reviewed = REVIEWED_NEAR_DUPLICATES.get(task["task_id"])
        match = [reviewed] if reviewed else held.get(canonical_ops(task["reference_src"]))
        if match:
            dropped[task["task_id"]] = match
        else:
            kept.append(task)
    return kept, dropped


def main(argv: list[str]) -> None:
    """`gate tasks.jsonl [kept.jsonl]`: the KernelBench matches of a task file, and the tasks left after them."""
    command, *paths = argv
    if command != "gate":
        raise SystemExit(f"unknown command {command!r}: gate")
    tasks = [json.loads(line) for line in Path(paths[0]).read_text(encoding="utf-8").splitlines() if line.strip()]
    kept, dropped = gate(tasks)
    for task_id, problems in dropped.items():
        print(f"{task_id}\t{', '.join(problems)}")
    print(json.dumps({"tasks": len(tasks), "kept": len(kept), "dropped": len(dropped)}))
    if len(paths) > 1:
        Path(paths[1]).write_text("".join(json.dumps(t) + "\n" for t in kept), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:])
