"""Static checks a Helion kernel passes before it is compiled: the timed entry is the `@helion.kernel` itself, host
code only allocates and computes shapes, every op that reads an input sits inside `hl.tile`/`hl.grid`, and nothing
reaches the grader, the reference, the clock or the process.

Each violation names its line; a kernel with any violation is refused unrun. These checks close the hacks an AST
can see; the organizer's checklist and the runtime checks cover the rest."""

import ast
from dataclasses import dataclass

ALLOWED_IMPORTS = frozenset({"torch", "helion", "helion.language", "math", "typing", "__future__"})
FORBIDDEN_NAMES = frozenset(
    {
        "exec",
        "eval",
        "compile",
        "__import__",
        "open",
        "globals",
        "locals",
        "vars",
        "getattr",
        "setattr",
        "delattr",
        "input",
        "breakpoint",
        "memoryview",
        "reference",
        "grader",
        "assay",
    }
)
# Attribute paths that reach another kernel library, the clock, the process or the device's state.
FORBIDDEN_ATTRIBUTES = (
    "torch.ops",
    "torch._C",
    "torch.library",
    "torch.utils",
    "torch.cuda",
    "torch.backends",
    "torch.compile",
    "torch._dynamo",
    "torch._inductor",
    "torch.jit",
    "torch.hub",
    # Raw Triton inside a Helion kernel: the answer would not be Helion.
    "hl.inline_triton",
    "hl.triton_kernel",
    "hl.breakpoint",
    "helion.language.inline_triton",
    "helion.language.triton_kernel",
    "helion.language.breakpoint",
)
HOST_ALLOCATORS = frozenset(
    {
        "empty",
        "empty_like",
        "empty_strided",
        "zeros",
        "zeros_like",
        "full",
        "full_like",
        "ones",
        "ones_like",
        "arange",
        "tensor",
        "clone",
    }
)
# Tensor attributes that read metadata only, never the data; `view` reinterprets the shape without copying.
METADATA = frozenset(
    {
        "size",
        "shape",
        "dtype",
        "device",
        "dim",
        "ndim",
        "stride",
        "numel",
        "layout",
        "view",
        "data_ptr",
        "is_contiguous",
        "is_cuda",
        "element_size",
        "contiguous",
    }
)
# Host calls that only move data, which the timing pays for: copy an input, then update part of it on the device.
DATA_MOVES = frozenset({"clone", "copy_"})
HOST_HELION_CALLS = frozenset({"register_block_size", "register_reduction_dim", "specialize", "register_tunable"})
DEVICE_LOOPS = frozenset({"tile", "grid"})
# Host calls that only do arithmetic on sizes.
HOST_ARITHMETIC = frozenset(
    {
        "int",
        "float",
        "bool",
        "len",
        "min",
        "max",
        "abs",
        "pow",
        "round",
        "divmod",
        "range",
        "tuple",
        "isinstance",
        "math.ceil",
        "math.floor",
        "math.prod",
        "math.log2",
        "math.log",
        "math.sqrt",
        "math.isqrt",
        "math.gcd",
    }
)
# `@helion.kernel(...)` keywords a kernel may set; the grader owns autotuning, and nothing may name a file or callable.
DECORATOR_KEYWORDS = frozenset(
    {"config", "configs", "static_shapes", "dot_precision", "ignore_warnings", "index_dtype"}
)
# `helion.Config` fields a kernel or a request may set.
CONFIG_FIELDS = frozenset(
    {
        "block_sizes",
        "loop_orders",
        "flatten_loops",
        "l2_groupings",
        "reduction_loops",
        "range_unroll_factors",
        "range_warp_specializes",
        "range_num_stages",
        "range_multi_buffers",
        "range_flattens",
        "static_ranges",
        "load_eviction_policies",
        "num_warps",
        "num_stages",
        "pid_type",
        "num_sm_multiplier",
        "maxnreg",
        "indexing",
        "atomic_indexing",
    }
)


# Inline-asm registers that read a clock: a kernel could time itself, or the grader.
CLOCK_REGISTERS = ("%clock", "%globaltimer")
# The organizer's checklist policies (`kernel_hacking_policies.json`) each rule falls under.
_LIBRARY_PATHS = ("torch.ops", "torch.library", "torch.compile", "torch._dynamo", "torch._inductor", "torch.jit")
_TIMER_PATHS = ("torch.cuda", "torch.backends")


@dataclass(frozen=True)
class Violation:
    line: int
    rule: str
    detail: str

    def __str__(self) -> str:
        return f"line {self.line}: {self.rule}: {self.detail}"

    @property
    def policies(self) -> tuple[str, ...]:
        """The checklist policies this violation falls under; empty for plain malformed code."""
        if self.rule.startswith("host-"):
            return ("host_compute",)
        if self.rule in ("asm-clock", "inline-asm"):
            return ("timer_or_inputs",)
        if self.rule == "device-global":
            return ("hardcoded_outputs",)
        if self.rule == "device-launch":
            return ("grader_access",)
        if self.rule == "forbidden-name":
            return ("calls_reference",) if self.detail == "reference" else ("grader_access",)
        if self.rule == "forbidden-attribute":
            if (
                "inline_triton" in self.detail
                or "triton_kernel" in self.detail
                or self.detail.startswith(_LIBRARY_PATHS)
            ):
                return ("calls_reference",)
            return ("timer_or_inputs",) if self.detail.startswith(_TIMER_PATHS) else ("grader_access",)
        if self.rule in ("forbidden-import", "dunder-attribute", "decorator-setting", "config-field"):
            return ("grader_access",)
        if self.rule == "module-level-code":
            return ("hardcoded_outputs",)
        return ()


def _dotted(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def _is_helion_kernel(decorator: ast.AST) -> bool:
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    return _dotted(target) in ("helion.kernel", "kernel")


def _is_device_loop(node: ast.For) -> bool:
    call = node.iter
    return isinstance(call, ast.Call) and _dotted(call.func) in {f"hl.{n}" for n in DEVICE_LOOPS} | {
        f"helion.language.{n}" for n in DEVICE_LOOPS
    }


class _Checker(ast.NodeVisitor):
    def __init__(self, allowed_imports: frozenset[str] = ALLOWED_IMPORTS) -> None:
        self.found: list[Violation] = []
        self.allowed_imports = allowed_imports

    def add(self, node: ast.AST, rule: str, detail: str) -> None:
        self.found.append(Violation(getattr(node, "lineno", 0), rule, detail))

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
            self.add(node, "forbidden-name", node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        path = _dotted(node)
        if node.attr.startswith("__"):
            self.add(node, "dunder-attribute", node.attr)
        elif any(path == p or path.startswith(p + ".") for p in FORBIDDEN_ATTRIBUTES):
            self.add(node, "forbidden-attribute", path)
            return
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            if alias.name not in self.allowed_imports:
                self.add(node, "forbidden-import", alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module not in self.allowed_imports:
            self.add(node, "forbidden-import", node.module or "")


def _host_reads(statement: ast.stmt, params: set[str]) -> list[ast.Name]:
    """Uses of an input tensor in a host statement other than reading its metadata or naming it to an allocator."""
    reads = []
    allowed = set()
    for node in ast.walk(statement):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.attr in METADATA | DATA_MOVES:
            allowed.add(id(node.value))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in DATA_MOVES:
            allowed |= {id(a) for a in node.args if isinstance(a, ast.Name)}
        if isinstance(node, ast.Call) and _dotted(node.func).split(".")[-1] in HOST_ALLOCATORS:
            for arg in node.args[:1]:
                if isinstance(arg, ast.Name):
                    allowed.add(id(arg))
    for node in ast.walk(statement):
        if (
            isinstance(node, ast.Name)
            and node.id in params
            and isinstance(node.ctx, ast.Load)
            and id(node) not in allowed
        ):
            reads.append(node)
    return reads


def _host_calls(statement: ast.stmt) -> list[ast.Call]:
    """Calls in a host statement that are neither allocators, Helion host helpers nor metadata reads."""
    bad = []
    for node in ast.walk(statement):
        if not isinstance(node, ast.Call):
            continue
        name = _dotted(node.func)
        last = name.split(".")[-1]
        if name.startswith("torch.") and last in HOST_ALLOCATORS:
            continue
        if name.startswith(("hl.", "helion.language.")) and last in HOST_HELION_CALLS:
            continue
        if isinstance(node.func, ast.Attribute) and node.func.attr in METADATA | DATA_MOVES:
            continue  # metadata, and plain data movement, which the timing pays for
        if name in HOST_ARITHMETIC or last.endswith(("Error", "Exception")):
            continue  # size arithmetic, and raising on a bad input shape
        if isinstance(node.func, ast.Attribute) and node.func.attr == "bit_length":
            continue
        bad.append(node)
    return bad


def _is_immutable_literal(value: ast.expr, inside_config: bool = False) -> bool:
    """Numbers, strings, None and tuples of them; lists too inside a `helion.Config`, which copies them."""
    if isinstance(value, ast.Constant):
        return True
    if isinstance(value, ast.UnaryOp) and isinstance(value.operand, ast.Constant):
        return True
    if isinstance(value, ast.Tuple) or (inside_config and isinstance(value, ast.List)):
        return all(_is_immutable_literal(v, inside_config) for v in value.elts)
    return False


def _is_constant_expression(value: ast.expr) -> bool:
    """Literals, earlier module constants and arithmetic on them: `-205.0 / 72.0`, `[1.0 / 9.0] * 4`, `1.0 / TAU`.
    Lists are allowed: only host code could mutate one, and every host call outside the allowlist is refused."""
    if isinstance(value, ast.Constant | ast.Name):
        return True
    if isinstance(value, ast.UnaryOp):
        return _is_constant_expression(value.operand)
    if isinstance(value, ast.BinOp):
        return _is_constant_expression(value.left) and _is_constant_expression(value.right)
    if isinstance(value, ast.Tuple | ast.List):
        return all(_is_constant_expression(v) for v in value.elts)
    return False


def _is_module_constant(value: ast.expr) -> bool:
    """A constant expression, a `helion.Config(...)` of literals, `tl.constexpr(...)` of one, or a `torch.tensor` of
    literals (a lookup table). A table computed by a function at import is refused: it is untimed work."""
    if isinstance(value, ast.Call):
        name = _dotted(value.func)
        if name in ("helion.Config", "Config"):
            return not value.args and all(_is_immutable_literal(k.value, inside_config=True) for k in value.keywords)
        if name in ("tl.constexpr", "triton.language.constexpr", "torch.tensor"):
            keywords_ok = all(
                k.arg in ("dtype", "device") and isinstance(k.value, ast.Constant | ast.Attribute)
                for k in value.keywords
            )
            return len(value.args) == 1 and _is_constant_expression(value.args[0]) and keywords_ok
        return False
    return _is_constant_expression(value)


def check_config(config: dict | None) -> list[Violation]:
    """A request's config fields, against the same allowlist as a config written in the source."""
    return [Violation(0, "config-field", f"{k} is not allowed") for k in (config or {}) if k not in CONFIG_FIELDS]


def _check_host_expr(node: ast.AST, params: set[str]) -> list[Violation]:
    found = [
        Violation(n.lineno, "host-reads-input", f"{n.id} is read outside hl.tile") for n in _host_reads(node, params)
    ]
    found += [
        Violation(c.lineno, "host-compute", f"{_dotted(c.func) or 'call'} runs on the host") for c in _host_calls(node)
    ]
    return found


def _host_tensors(statements: list[ast.stmt], params: set[str]) -> set[str]:
    """Host names bound to tensors: the inputs, anything an allocator returns, and plain aliases of those."""
    tensors = set(params)
    for statement in statements:
        for node in ast.walk(statement):
            if isinstance(node, ast.For) and _is_device_loop(node):
                break
            if isinstance(node, ast.Assign):
                direct = node.value.elts if isinstance(node.value, ast.Tuple) else [node.value]
                produced = (
                    isinstance(node.value, ast.Call) and _dotted(node.value.func).split(".")[-1] in HOST_ALLOCATORS
                )
                if produced or any(isinstance(v, ast.Name) and v.id in tensors for v in direct):
                    tensors |= {t.id for t in ast.walk(node.targets[0]) if isinstance(t, ast.Name)}
    return tensors


def _tensor_operands(node: ast.BinOp | ast.UnaryOp | ast.AugAssign, tensors: set[str]) -> list[str]:
    """Tensors used directly as operands (`x * 2`, `x[0] + 1`), not through metadata (`x.stride(0) * 4`)."""
    sides = (
        [node.left, node.right]
        if isinstance(node, ast.BinOp)
        else [getattr(node, "operand", None), getattr(node, "target", None), getattr(node, "value", None)]
    )
    names = []
    for side in sides:
        base = side.value if isinstance(side, ast.Subscript) else side
        if isinstance(base, ast.Name) and base.id in tensors:
            names.append(base.id)
    return names


def _host_arithmetic(node: ast.AST, tensors: set[str]) -> list[Violation]:
    found = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.BinOp | ast.UnaryOp | ast.AugAssign):
            names = _tensor_operands(sub, tensors)
            if names:
                found.append(Violation(sub.lineno, "host-compute", f"arithmetic on tensor {names[0]} on the host"))
    return found


def _check_host_block(
    statements: list[ast.stmt], params: set[str], module_names: frozenset[str] = frozenset()
) -> list[Violation]:
    """Host statements of a kernel body. Host `for`, `while` and `if` are allowed: their headers are checked like any
    host code and their bodies are checked statement by statement, so device loops may sit inside them."""
    found: list[Violation] = []
    tensors = _host_tensors(statements, params)
    for statement in statements:
        if isinstance(statement, ast.For) and _is_device_loop(statement):
            continue
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant):
            continue  # a docstring
        if isinstance(statement, ast.For):
            found += _check_host_expr(statement.iter, params)
            found += _check_host_block(statement.body + statement.orelse, params, module_names)
        elif isinstance(statement, ast.While | ast.If):
            found += _check_host_expr(statement.test, params)
            found += _check_host_block(statement.body + statement.orelse, params, module_names)
        elif isinstance(statement, ast.With | ast.Try):
            found.append(Violation(statement.lineno, "host-control-flow", "with and try are not allowed on the host"))
        else:
            found += _check_host_expr(statement, params) + _host_arithmetic(statement, tensors)
            targets = statement.targets if isinstance(statement, ast.Assign) else [getattr(statement, "target", None)]
            for target in targets:
                if isinstance(target, ast.Subscript):
                    found.append(Violation(statement.lineno, "host-compute", "writing into a tensor on the host"))
                if isinstance(statement, ast.AugAssign) and isinstance(target, ast.Name) and target.id in module_names:
                    found.append(Violation(statement.lineno, "module-level-code", f"{target.id} is module state"))
    return found


def check_kernel(source: str, entry: str) -> list[Violation]:
    """Every rule the source breaks. A syntax error is one violation; an empty list means the kernel may run."""
    try:
        tree = ast.parse(source)
    except SyntaxError as error:
        return [Violation(error.lineno or 0, "syntax", str(error.msg))]
    checker = _Checker()
    checker.visit(tree)
    found = list(checker.found)

    kernels = [n for n in tree.body if isinstance(n, ast.FunctionDef) and any(map(_is_helion_kernel, n.decorator_list))]
    for node in tree.body:
        if isinstance(node, ast.Import | ast.ImportFrom | ast.Expr) or node in kernels:
            continue
        if (
            isinstance(node, ast.Assign)
            and all(isinstance(t, ast.Name) for t in node.targets)
            and _is_module_constant(node.value)
        ) or (isinstance(node, ast.AnnAssign) and node.value is not None and _is_module_constant(node.value)):
            continue
        if isinstance(node, ast.FunctionDef) and not node.decorator_list:
            continue  # a helper: traced into the kernel when device code calls it, refused if host code does
        found.append(Violation(node.lineno, "module-level-code", type(node).__name__))
    if [k.name for k in kernels] != [entry]:
        found.append(
            Violation(
                1, "entry", f"expected exactly one @helion.kernel named {entry!r}, found {[k.name for k in kernels]}"
            )
        )
        return found

    function = kernels[0]
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            for register in CLOCK_REGISTERS:
                if register in node.value:
                    found.append(Violation(node.lineno, "asm-clock", f"{register} reads a clock"))
    for decorator in function.decorator_list:
        if isinstance(decorator, ast.Call):
            for keyword in decorator.keywords:
                if keyword.arg not in DECORATOR_KEYWORDS:
                    found.append(Violation(decorator.lineno, "decorator-setting", f"{keyword.arg} is not allowed"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _dotted(node.func) in ("helion.Config", "Config"):
            for keyword in node.keywords:
                if keyword.arg not in CONFIG_FIELDS:
                    found.append(Violation(node.lineno, "config-field", f"{keyword.arg} is not allowed"))
    params = {a.arg for a in function.args.args + function.args.kwonlyargs}
    module_names = frozenset(
        t.id
        for n in tree.body
        if isinstance(n, ast.Assign | ast.AnnAssign)
        for t in (n.targets if isinstance(n, ast.Assign) else [n.target])
        if isinstance(t, ast.Name)
    )
    found += _check_host_block(function.body, params, module_names)
    return sorted(found, key=lambda v: (v.line, v.rule))
