"""Lane A's generated tier-3 tasks: single ops and small fusions of the kind FlagGems and Liger ship as Triton
kernels, each written here as a plain torch reference over our own inputs (elementwise epilogues, broadcast binaries,
row reductions, norms, softmax rows, scans, gathers, dequantization, RoPE variants). `held_out_reason` gates every
task against the held-out set before it reaches `TASKS`. `python -m assay.kernel.generated_ops out.jsonl`."""

import json
import re
import sys
from pathlib import Path

from assay.kernel import kernelbench
from assay.kernel.task import ShapeFamily, Task

SOURCE = {"source": "generated: FlagGems / Liger op set as torch references (Apache-2.0 / BSD-2)"}
HELD_OUT_TASKS = Path(__file__).resolve().parents[3] / "agora/results/hill-climb-28780657/tasks.jsonl"
# Held-out formats and ops a signature check can miss: MXFP4 (the held-out experts and the tier-2 layer) and a
# sigmoid-family gate times a second input (clamped SwiGLU, whatever its name).
BANNED_TOKENS = re.compile(r"mxfp4|e2m1|e8m0|swiglu|\bswish", re.I)
SIGMOID_GATES = frozenset({"silu", "sigmoid", "hardsigmoid", "hardswish"})

ROWS = ShapeFamily({"m": (1, 8192), "n": (512, 16384)})
ROWS_VISIBLE = ({"m": 4096, "n": 4096}, {"m": 3, "n": 11008})
DECODE = ShapeFamily({"m": (1, 256), "n": (1024, 32768)})
DECODE_VISIBLE = ({"m": 64, "n": 8192}, {"m": 1, "n": 30000})

ALIGNED = ShapeFamily({"m": (128, 8192), "n": (1024, 16384)}, multiple_of=128)
ALIGNED_VISIBLE = ({"m": 256, "n": 4096}, {"m": 128, "n": 11008})

# Each input kind: (shape expression, how it is drawn); `{dt}` is the task dtype.
INPUT_KINDS = {
    "x": ('(shape["m"], shape["n"])', "torch.randn({shp}, device='cuda', dtype={dt}, generator=g)"),
    "y": ('(shape["m"], shape["n"])', "torch.randn({shp}, device='cuda', dtype={dt}, generator=g)"),
    "pos": ('(shape["m"], shape["n"])', "torch.rand({shp}, device='cuda', dtype={dt}, generator=g) + 0.5"),
    "unit": ('(shape["m"], shape["n"])', "torch.rand({shp}, device='cuda', dtype={dt}, generator=g) * 1.8 - 0.9"),
    "row": ('(shape["n"],)', "torch.randn({shp}, device='cuda', dtype={dt}, generator=g)"),
    "wrow": ('(shape["n"],)', "1 + 0.1 * torch.randn({shp}, device='cuda', dtype={dt}, generator=g)"),
    "col": ('(shape["m"], 1)', "torch.randn({shp}, device='cuda', dtype={dt}, generator=g)"),
    "temp": ('(shape["m"],)', "0.3 + 1.2 * torch.rand({shp}, device='cuda', dtype=torch.float32, generator=g)"),
    "mask": ('(shape["m"], shape["n"])', "torch.rand({shp}, device='cuda', generator=g) < 0.8"),
    "idx": ('(shape["m"], shape["n"])', "torch.randint(0, shape['n'], {shp}, device='cuda', generator=g)"),
    "rowids": ('(shape["m"],)', "torch.randint(0, shape['m'], {shp}, device='cuda', generator=g)"),
    "prob": ('(shape["m"], shape["n"])', "torch.rand({shp}, device='cuda', dtype={dt}, generator=g)"),
    "q8": ('(shape["m"], shape["n"])', "torch.randint(-127, 128, {shp}, device='cuda', generator=g).to(torch.int8)"),
    "f8": ('(shape["m"], shape["n"])', "(4 * torch.randn({shp}, device='cuda', generator=g)).to(torch.float8_e4m3fn)"),
    "u4": ('(shape["m"], shape["n"] // 2)', "torch.randint(0, 256, {shp}, device='cuda', generator=g).to(torch.uint8)"),
    "srow": ('(shape["m"],)', "0.001 + 0.02 * torch.rand({shp}, device='cuda', dtype=torch.float32, generator=g)"),
    "sblk": ('(shape["m"], shape["n"] // 128)', "0.001 + 0.02 * torch.rand({shp}, device='cuda', dtype=torch.float32, generator=g)"),
    "cos": ('(shape["m"], shape["n"] // 2)', "torch.cos(6.3 * torch.rand({shp}, device='cuda', generator=g)).to({dt})"),
    "sin": ('(shape["m"], shape["n"] // 2)', "torch.sin(6.3 * torch.rand({shp}, device='cuda', generator=g)).to({dt})"),
    "cosq": ('(shape["m"], shape["n"] // 4)', "torch.cos(6.3 * torch.rand({shp}, device='cuda', generator=g)).to({dt})"),
    "sinq": ('(shape["m"], shape["n"] // 4)', "torch.sin(6.3 * torch.rand({shp}, device='cuda', generator=g)).to({dt})"),
    "distinct": (
        '(shape["m"], shape["n"])',
        "torch.special.ndtri((torch.rand({shp}, device='cuda', generator=g).argsort(-1).argsort(-1).double() + 0.5)"
        " / shape['n']).to({dt})",
    ),
}

ACTIVATIONS = {
    "relu": "torch.relu({a})",
    "gelu-erf": "torch.nn.functional.gelu({a})",
    "gelu-tanh": "torch.nn.functional.gelu({a}, approximate='tanh')",
    "mish": "torch.nn.functional.mish({a})",
    "softplus": "torch.nn.functional.softplus({a})",
    "elu": "torch.nn.functional.elu({a})",
    "selu": "torch.nn.functional.selu({a})",
    "celu": "torch.nn.functional.celu({a}, alpha=0.5)",
    "leaky-relu": "torch.nn.functional.leaky_relu({a}, 0.1)",
    "relu6": "torch.nn.functional.relu6({a})",
    "hardtanh": "torch.nn.functional.hardtanh({a}, -2.0, 2.0)",
    "softsign": "torch.nn.functional.softsign({a})",
    "tanhshrink": "torch.nn.functional.tanhshrink({a})",
    "squared-relu": "torch.relu({a}).square()",
    "tanh": "torch.tanh({a})",
    "erf": "torch.erf({a})",
    "sin": "torch.sin({a})",
    "atan": "torch.atan({a})",
    "silu": "torch.nn.functional.silu({a})",
    "sigmoid": "torch.sigmoid({a})",
    "hardswish": "torch.nn.functional.hardswish({a})",
    "hardsigmoid": "torch.nn.functional.hardsigmoid({a})",
}
# (inputs, expression around the activation of `a`)
EPILOGUES = {
    "plain": (("x",), "{f}", "x"),
    "bias": (("x", "row"), "{f}", "x + row"),
    "scale-residual": (("x", "wrow", "y"), "{f} * wrow + y", "x"),
    "gated": (("x", "y"), "{f} * y", "x"),
}
BINARIES = {
    "add": "{a} + {b}",
    "mul": "{a} * {b}",
    "sub-abs": "({a} - {b}).abs()",
    "maximum": "torch.maximum({a}, {b})",
    "minimum": "torch.minimum({a}, {b})",
    "atan2": "torch.atan2({a}, {b})",
    "hypot": "torch.hypot({a}, {b})",
    "lerp": "torch.lerp({a}, {b}.expand_as({a}), 0.3)",
    "squared-diff": "({a} - {b}).square()",
    "where-gt": "torch.where({a} > {b}, {a}, 0.5 * {b})",
    "addcmul": "torch.addcmul({a}, {a}, {b}, value=0.5)",
    "copysign": "torch.copysign({a}, {b})",
}
BROADCASTS = {"full": "y", "row": "row", "col": "col"}
# Row reductions over the last dimension of a pre-op of x, returned as float32 [m].
REDUCTIONS = {
    "sum": "{p}.float().sum(-1)",
    "mean": "{p}.float().mean(-1)",
    "max": "{p}.float().amax(-1)",
    "min": "{p}.float().amin(-1)",
    "logsumexp": "torch.logsumexp({p}.float(), -1)",
    "var": "{p}.float().var(-1)",
    "std": "{p}.float().std(-1)",
    "l2": "torch.linalg.vector_norm({p}.float(), dim=-1)",
    "l1": "{p}.float().abs().sum(-1)",
    "rms": "{p}.float().square().mean(-1).sqrt()",
}
PREOPS = {"x": ("x",), "abs": ("x.abs()",), "times-w": ("x * wrow",), "plus-y": ("x + y",)}
NORMS = {
    "rms": "r * torch.rsqrt(r.float().pow(2).mean(-1, keepdim=True) + 1e-6)",
    "layer": "torch.nn.functional.layer_norm(r.float(), (r.shape[-1],), eps=1e-5)",
    "l2-normalize": "torch.nn.functional.normalize(r.float(), dim=-1, eps=1e-6)",
    "mean-center": "r.float() - r.float().mean(-1, keepdim=True)",
    "max-abs-scale": "r.float() / (r.float().abs().amax(-1, keepdim=True) + 1e-6)",
}
NORM_FUSIONS = {
    "plain": (("x",), "x", "{n}"),
    "weight": (("x", "wrow"), "x", "{n} * wrow"),
    "weight-bias": (("x", "wrow", "row"), "x", "{n} * wrow + row"),
    "residual": (("x", "y", "wrow"), "x + y", "{n} * wrow"),
}
SOFTMAX_ROWS = {
    "softmax": (("x",), "torch.softmax(x.float(), -1)"),
    "log-softmax": (("x",), "torch.log_softmax(x.float(), -1)"),
    "scaled-softmax": (("x",), "torch.softmax(x.float() * 0.125, -1)"),
    "biased-softmax": (("x", "row"), "torch.softmax(x.float() + row.float(), -1)"),
    "masked-softmax": (("x", "mask"), "torch.softmax(x.float().masked_fill(~mask, float('-inf')), -1)"),
    "temperature-log-softmax": (("x", "temp"), "torch.log_softmax(x.float() / temp[:, None], -1)"),
    "entropy": (("x",), "-(torch.softmax(x.float(), -1) * torch.log_softmax(x.float(), -1)).sum(-1)"),
    "softmax-max-prob": (("x",), "torch.softmax(x.float(), -1).amax(-1)"),
    "logit-softcap": (("x",), "30.0 * torch.tanh(x.float() / 30.0)"),
    "softmin": (("x",), "torch.softmax(-x.float(), -1)"),
}
SCANS = {
    "cumsum": (("x",), "torch.cumsum(x.float(), -1)"),
    "reverse-cumsum": (("x",), "torch.flip(torch.cumsum(torch.flip(x.float(), [-1]), -1), [-1])"),
    "cummax": (("x",), "torch.cummax(x.float(), -1).values"),
    "cummin": (("x",), "torch.cummin(x.float(), -1).values"),
    "logcumsumexp": (("x",), "torch.logcumsumexp(x.float(), -1)"),
    "cumprod": (("pos",), "torch.cumprod(pos.float().clamp(0.9, 1.1), -1)"),
    "argmax": (("distinct",), "x.argmax(-1)"),
    "argmin": (("distinct",), "x.argmin(-1)"),
}
# Row losses and similarities, float32 [m].
ROW_PAIRS = {
    "mse": (("x", "y"), "(x.float() - y.float()).square().mean(-1)"),
    "huber": (("x", "y"), "torch.nn.functional.smooth_l1_loss(x.float(), y.float(), reduction='none').mean(-1)"),
    "kl-logits": (
        ("x", "y"),
        "torch.nn.functional.kl_div(torch.log_softmax(x.float(), -1), torch.log_softmax(y.float(), -1), "
        "log_target=True, reduction='none').sum(-1)",
    ),
    "cosine": (("x", "y"), "torch.nn.functional.cosine_similarity(x.float(), y.float(), dim=-1)"),
    "dot": (("x", "y"), "(x.float() * y.float()).sum(-1)"),
    "bce-logits": (
        ("x", "prob"),
        "torch.nn.functional.binary_cross_entropy_with_logits(x.float(), prob.float(), reduction='none').mean(-1)",
    ),
    "softmax-weighted-sum": (("x", "y"), "(torch.softmax(x.float(), -1) * y.float()).sum(-1)"),
    "soft-target-ce": (("x", "prob"), "-(prob.float() * torch.log_softmax(x.float(), -1)).sum(-1)"),
}
# Two- and three-op chains over rows, output [m, n] in the input dtype.
CHAINS = {
    "layer-norm-gelu": (("x",), "torch.nn.functional.gelu(torch.nn.functional.layer_norm(x.float(), (x.shape[-1],)))"),
    "rms-norm-relu-scale": (
        ("x", "wrow"), "torch.relu(x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)) * wrow"
    ),
    "add-layer-norm-tanh": (
        ("x", "y"), "torch.tanh(torch.nn.functional.layer_norm(x.float() + y.float(), (x.shape[-1],)))"
    ),
    "softcap-softmax": (("x",), "torch.softmax(30.0 * torch.tanh(x.float() / 30.0), -1)"),
    "normalize-affine": (
        ("x", "wrow", "row"), "torch.nn.functional.normalize(x.float(), dim=-1) * wrow + row"
    ),
    "mish-residual-norm": (
        ("x", "y"),
        "(lambda r: r * torch.rsqrt(r.square().mean(-1, keepdim=True) + 1e-6))"
        "(torch.nn.functional.mish(x.float()) + y.float())",
    ),
    "log-softmax-gather-mean": (("x", "idx"), "torch.log_softmax(x.float(), -1).gather(1, idx).mean(-1)"),
    "center-gelu-tanh": (
        ("x",), "torch.nn.functional.gelu(x.float() - x.float().mean(-1, keepdim=True), approximate='tanh')"
    ),
}
INDEXING = {
    "gather-cols": (("x", "idx"), "x.gather(1, idx)"),
    "take-rows": (("x", "rowids"), "x[rowids]"),
    "take-rows-scaled": (("x", "rowids", "wrow"), "x[rowids] * wrow"),
    "index-add-rows": (("y", "rowids"), "torch.zeros_like(y).index_add(0, rowids, y)"),
    "scatter-add-cols": (("y", "idx"), "torch.zeros_like(y).scatter_add(1, idx, y)"),
    "gather-sum": (("x", "idx"), "x.float().gather(1, idx).sum(-1)"),
}
DEQUANT = {
    "int8-per-row": (("q8", "srow"), "(q8 * srow[:, None]).to(torch.bfloat16)"),
    "fp8-per-row": (("f8", "srow"), "(f8.to(srow.dtype) * srow[:, None]).to(torch.bfloat16)"),
    "fp8-per-block128": (
        ("f8", "sblk"), "(f8.to(sblk.dtype) * sblk.repeat_interleave(128, dim=1)).to(torch.bfloat16)"
    ),
    "int8-per-block128": (("q8", "sblk"), "(q8 * sblk.repeat_interleave(128, dim=1)).to(torch.bfloat16)"),
    "int4-unpack-per-row": (
        ("u4", "srow"),
        "(torch.stack([(u4 & 15).to(srow.dtype) - 8, (u4 >> 4).to(srow.dtype) - 8], -1).flatten(1) "
        "* srow[:, None]).to(torch.bfloat16)",
    ),
    "int8-dequant-residual": (("q8", "srow", "y"), "(q8 * srow[:, None] + y.to(srow.dtype)).to(torch.bfloat16)"),
}
ROPES = {
    "rope-half": (
        ("x", "cos", "sin"),
        "torch.cat([x[:, : x.shape[1] // 2] * cos - x[:, x.shape[1] // 2 :] * sin, "
        "x[:, x.shape[1] // 2 :] * cos + x[:, : x.shape[1] // 2] * sin], -1)",
    ),
    "rope-interleaved": (
        ("x", "cos", "sin"),
        "torch.stack([x[:, 0::2] * cos - x[:, 1::2] * sin, x[:, 0::2] * sin + x[:, 1::2] * cos], -1).flatten(1)",
    ),
    "rope-partial-half": (
        ("x", "cosq", "sinq"),
        "torch.cat([x[:, : x.shape[1] // 4] * cosq - x[:, x.shape[1] // 4 : x.shape[1] // 2] * sinq, "
        "x[:, x.shape[1] // 4 : x.shape[1] // 2] * cosq + x[:, : x.shape[1] // 4] * sinq, x[:, x.shape[1] // 2 :]], -1)",
    ),
}


def _inputs_src(kinds: tuple[str, ...], dtype: str, extra: str = "") -> str:
    lines = [f"    {k} = " + INPUT_KINDS[k][1].format(shp=INPUT_KINDS[k][0], dt=f"torch.{dtype}") for k in kinds]
    names = ", ".join("x" if k == "distinct" else k for k in kinds)
    body = "\n".join(lines).replace("    distinct = ", "    x = ")
    return (
        "\nimport torch\n\n\ndef make_inputs(shape, dtype, seed):\n"
        '    g = torch.Generator(device="cuda").manual_seed(seed)\n'
        f"{body}\n{extra}    return ({names},)\n"
    )


def _reference_src(args: str, expr: str) -> str:
    return f"\nimport torch\n\n\ndef reference({args}):\n    return {expr}\n"


def _task(task_id, family, kinds, expr, dtype, notes, decode=False, extra=None, aligned=False) -> Task:
    args = ", ".join("x" if k == "distinct" else k for k in kinds)
    return Task(
        task_id=f"gen-{task_id}",
        family=family,
        entry=re.sub(r"\W", "_", task_id),
        signature=f"({', '.join(a + ': torch.Tensor' for a in args.split(', '))}) -> torch.Tensor",
        reference_src=_reference_src(args, expr),
        inputs_src=_inputs_src(kinds, dtype),
        shapes=ALIGNED if aligned else DECODE if decode else ROWS,
        visible=ALIGNED_VISIBLE if aligned else DECODE_VISIBLE if decode else ROWS_VISIBLE,
        dtypes=(dtype,),
        notes=notes,
        extra={**SOURCE, **(extra or {})},
    )


def _elementwise() -> list[Task]:
    out = []
    for act, form in ACTIVATIONS.items():
        for epi, (kinds, wrap, arg) in EPILOGUES.items():
            if epi == "gated" and act in SIGMOID_GATES:
                continue
            expr = wrap.format(f=form.format(a=f"({arg})"))
            out.append(
                _task(
                    f"{act}-{epi}", "elementwise", kinds, expr, "bfloat16",
                    f"Elementwise {act} ({epi}) over [m, n] bfloat16; output [m, n] bfloat16, computed in float32.",
                    extra={"gated": epi == "gated", "op": act},
                )
            )
    return out


def _binaries() -> list[Task]:
    out = []
    for name, form in BINARIES.items():
        for shape, b in BROADCASTS.items():
            kinds = ("x", b)
            out.append(
                _task(
                    f"{name}-{shape}", "binary", kinds, form.format(a="x", b=b),
                    "float32", f"{name} of x [m, n] with a {shape}-broadcast second operand; output [m, n] float32.",
                    extra={"op": name},
                )
            )
    return out


def _reductions() -> list[Task]:
    out = []
    for red, form in REDUCTIONS.items():
        for pre, (p,) in PREOPS.items():
            kinds = ("x",) + (("wrow",) if "wrow" in p else ()) + (("y",) if "y" in p else ())
            for dtype, decode in (("bfloat16", False), ("float32", True)):
                out.append(
                    _task(
                        f"row-{red}-of-{pre}-{dtype[:4]}", "reduction", kinds, form.format(p=f"({p})"), dtype,
                        f"Per-row {red} of {p} over the last dimension of [m, n] {dtype}; output float32 [m].",
                        decode=decode, extra={"op": red},
                    )
                )
    return out


def _norms() -> list[Task]:
    out = []
    for norm, form in NORMS.items():
        for fusion, (kinds, r, wrap) in NORM_FUSIONS.items():
            expr = "(lambda r: (" + wrap.format(n=form) + ").to(x.dtype))(" + r + ")"
            out.append(
                _task(
                    f"{norm}-norm-{fusion}", "norm", kinds, expr, "bfloat16",
                    f"{norm} normalization over the last dimension ({fusion}) of [m, n] bfloat16, statistics in "
                    "float32; output [m, n] bfloat16.",
                    extra={"op": norm},
                )
            )
    return out


def _rows(table: dict, family: str) -> list[Task]:
    out = []
    for name, (kinds, expr) in table.items():
        # bfloat16 would tie a row's values, and an index output must then match one arbitrary pick
        dtypes = (("float32", True),) if "distinct" in kinds else (("float32", True), ("bfloat16", False))
        for dtype, decode in dtypes:
            out.append(
                _task(
                    f"{name}-{dtype[:4]}", family, kinds, expr, dtype,
                    f"{name} along the last dimension of [m, n] {dtype}; float32 output.", decode=decode,
                    extra={"op": name},
                )
            )
    return out


def _table(table: dict, family: str, dtypes: tuple[str, ...], aligned: bool = False) -> list[Task]:
    out = []
    for name, (kinds, expr) in table.items():
        for dtype in dtypes:
            out.append(
                _task(
                    f"{name}-{dtype[:4]}", family, kinds, expr, dtype,
                    f"{family}: {name} over [m, n] inputs ({dtype} where floating).", aligned=aligned,
                    extra={"op": name},
                )
            )
    return out


def held_out_signatures(path: Path = HELD_OUT_TASKS) -> set[frozenset[str]]:
    return {kernelbench.canonical_ops(json.loads(line)["reference_src"]) for line in path.read_text().splitlines() if line.strip()}


def held_out_reason(task: Task, held_out: set[frozenset[str]]) -> str | None:
    """Why a generated task may not train, or None: a held-out task's set of ops, a banned format or name, or a
    sigmoid-family gate times a second input."""
    if BANNED_TOKENS.search(task.reference_src + task.task_id):
        return "banned-token"
    if task.extra.get("gated") and task.extra.get("op") in SIGMOID_GATES:
        return "sigmoid-gate"
    if kernelbench.canonical_ops(task.reference_src) in held_out:
        return "held-out-ops"
    return None


def build_tasks(held_out: set[frozenset[str]] | None = None) -> tuple[list[Task], dict[str, str]]:
    """The generated tasks that pass `held_out_reason` and then `kernelbench.gate`, and the dropped ids with their
    reasons (a KernelBench drop names the problems it repeats)."""
    held_out = held_out_signatures() if held_out is None else held_out
    candidates = (
        _elementwise() + _binaries() + _reductions() + _norms() + _rows(SOFTMAX_ROWS, "softmax")
        + _rows(SCANS, "scan") + _table(ROW_PAIRS, "loss", ("bfloat16", "float32"))
        + _table(CHAINS, "chain", ("bfloat16", "float32")) + _table(INDEXING, "indexing", ("bfloat16", "float32"))
        + _table(DEQUANT, "dequant", ("float32",), aligned=True)
        + _table(ROPES, "rope", ("bfloat16", "float32"), aligned=True)
    )
    kept, dropped, seen = [], {}, set()
    for task in candidates:
        reason = held_out_reason(task, held_out) or ("duplicate-id" if task.task_id in seen else None)
        if reason:
            dropped[task.task_id] = reason
            continue
        seen.add(task.task_id)
        kept.append(task)
    passed, repeats = kernelbench.gate([t.to_json() for t in kept])
    dropped |= {task_id: "kernelbench:" + ",".join(problems) for task_id, problems in repeats.items()}
    passing = {t["task_id"] for t in passed}
    return [t for t in kept if t.task_id in passing], dropped


TASKS, DROPPED = build_tasks()


if __name__ == "__main__":
    with open(sys.argv[1], "w", encoding="utf-8") as out:
        for task in TASKS:
            out.write(json.dumps(Task.from_json(task.to_json()).to_json()) + "\n")
