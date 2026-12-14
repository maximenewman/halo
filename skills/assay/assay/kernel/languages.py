"""Static checks for the kernel languages besides Helion, and the dispatch over all of them.

- **Triton:** the entry is a plain Python launcher. Its host code may allocate, read metadata, do size math, alias
  tensors and launch `@triton.jit` kernels (in loops too, for multi-pass work). Any other use of an input is refused.
- **CUDA:** the source is CUDA C++ with a host function `torch::Tensor <entry>(...)` that launches `__global__`
  kernels. ATen compute, streams, other libraries and clock registers are refused.

Rule names and policy tags match `static.py`."""

import ast
import re

from assay.kernel.static import (
    CLOCK_REGISTERS,
    DATA_MOVES,
    HOST_ALLOCATORS,
    HOST_ARITHMETIC,
    METADATA,
    Violation,
    _Checker,
    _dotted,
    _is_module_constant,
    _tensor_operands,
    check_kernel,
)

LANGUAGES = ("helion", "triton", "cuda", "nvrtc")
NVRTC_IMPORTS = frozenset({"torch", "math", "typing", "__future__", "kernelrt"})
KERNELRT_API = frozenset({"compile", "launch", "i32", "i64", "f32"})
KERNELRT_SCALARS = frozenset({"kernelrt.i32", "kernelrt.i64", "kernelrt.f32"})
TRITON_IMPORTS = frozenset({"torch", "triton", "triton.language", "math", "typing", "__future__"})
# Triton calls that leave the language: raw PTX, and anything reaching outside the kernel.
TRITON_FORBIDDEN_CALLS = ("inline_asm_elementwise",)
TRITON_HOST_CALLS = frozenset({"triton.cdiv", "triton.next_power_of_2", "cdiv", "next_power_of_2"})
# libcu++ headers, which NVRTC can compile.
CUDA_STD_HEADERS = frozenset(
    f"cuda/std/{h}"
    for h in (
        "array",
        "algorithm",
        "limits",
        "cstdint",
        "type_traits",
        "utility",
        "cmath",
        "complex",
        "atomic",
        "bit",
        "cstddef",
        "climits",
        "cfloat",
        "tuple",
        "functional",
        "span",
    )
)
CUDA_INCLUDES = CUDA_STD_HEADERS | frozenset(
    {
        "torch/extension.h",
        "cuda_runtime.h",
        "cuda.h",
        "cuda_fp16.h",
        "cuda_bf16.h",
        "cstdint",
        "stdint.h",
        "cooperative_groups.h",
        "cooperative_groups/reduce.h",
        "cuda/pipeline",
        "cuda/barrier",
        "mma.h",
        "c10/cuda/CUDAStream.h",
        "ATen/cuda/CUDAContext.h",
        "math.h",
        "cmath",
        "climits",
        "cfloat",
    }
)
# Host-side torch/ATen calls a CUDA entry may make: allocation, metadata and the current stream.
CUDA_HOST_ALLOWED = (
    "torch::empty",
    "torch::empty_like",
    "torch::zeros",
    "torch::zeros_like",
    "torch::full",
    "at::empty",
    "at::empty_like",
    "at::zeros",
    "at::cuda::getCurrentCUDAStream",
    "c10::cuda::getCurrentCUDAStream",
    "torch::TensorOptions",
    "torch::kFloat",
    "torch::kBFloat16",
    "torch::kHalf",
    "torch::kInt64",
    "torch::kInt32",
    "torch::kLong",
    "torch::kInt",
    "torch::kCUDA",
    "torch::Tensor",
    "torch::dtype",
    "torch::Dtype",
    "at::Tensor",
    "at::ScalarType",
    "torch::ScalarType",
    "at::kFloat",
    "at::kBFloat16",
    "at::kHalf",
    "at::kLong",
    "at::kInt",
    "torch::indexing",
    "at::BFloat16",
    "at::Half",
    "c10::BFloat16",
    "c10::Half",
    "at::CUDA",
    "at::kCUDA",
    "at::Device",
    "torch::Device",
    "at::cuda::CUDAGuard",
    "c10::cuda::CUDAGuard",
    "at::cuda::OptionalCUDAGuard",
)
CUDA_FORBIDDEN = (
    (
        r"cudaStreamCreate|cudaStream_t\s+\w+\s*;|cudaEventRecord|cudaDeviceSynchronize|cudaMemcpy(?!ToSymbol)",
        "streams, events, syncs or copies on the host",
    ),
    (r"\bcublas|\bcudnn|\bcutlass|\bthrust::|\bcub::", "another kernel library"),
    (r"\bclock64?\s*\(|\bglobaltimer|%clock|%globaltimer", "reading a clock"),
    (r"\bfopen|\bsystem\s*\(|\bgetenv|\bdlopen|\bpopen", "file, process or environment access"),
)


def _triton_launch_calls(tree: ast.Module, jit_names: set[str]) -> set[int]:
    """ids of `kernel[grid](...)` calls whose kernel is one of the file's `@triton.jit` functions."""
    return {
        id(node)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Subscript)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in jit_names
    }


def _check_launcher(
    tree: ast.Module, entries: list[ast.FunctionDef], kernels: set[str], launches: set[int], host_calls: frozenset[str]
) -> list[Violation]:
    """A Python launcher's host code: allocation, metadata, size math, aliasing and kernel launches only."""
    found: list[Violation] = []
    launcher = entries[0]
    params = {a.arg for a in launcher.args.args + launcher.args.kwonlyargs}
    parents = {id(child): parent for parent in ast.walk(launcher) for child in ast.iter_child_nodes(parent)}
    for node in ast.walk(launcher):
        if isinstance(node, ast.Call) and id(node) not in launches:
            name = _dotted(node.func)
            last = name.split(".")[-1]
            ok = (
                (name.startswith("torch.") and last in HOST_ALLOCATORS)
                or name in HOST_ARITHMETIC
                or name in host_calls
                or last.endswith(("Error", "Exception"))
                or (isinstance(node.func, ast.Attribute) and node.func.attr in METADATA | DATA_MOVES | {"bit_length"})
                or (isinstance(node.func, ast.Name) and node.func.id in {"grid"})
            )
            if not ok:
                found.append(Violation(node.lineno, "host-compute", f"{name or 'call'} runs on the host"))
        if isinstance(node, ast.Name) and node.id in params and isinstance(node.ctx, ast.Load):
            parent = parents.get(id(node))
            allowed = (
                (isinstance(parent, ast.Attribute) and parent.attr in METADATA | DATA_MOVES)
                or (isinstance(parent, ast.Call) and (id(parent) in launches or node in parent.args[:1]))
                or isinstance(parent, ast.Assign | ast.Tuple | ast.Return | ast.keyword)
            )
            if isinstance(parent, ast.keyword):
                allowed = id(parents.get(id(parent))) in launches
            if not allowed:
                found.append(Violation(node.lineno, "host-reads-input", f"{node.id} is used outside a kernel launch"))
    tensors = set(params)
    for node in ast.walk(launcher):
        if isinstance(node, ast.Assign):
            names = [t for t in ast.walk(node.targets[0]) if isinstance(t, ast.Name)]
            produced = isinstance(node.value, ast.Call) and _dotted(node.value.func).split(".")[-1] in HOST_ALLOCATORS
            direct = node.value.elts if isinstance(node.value, ast.Tuple) else [node.value]
            aliased = any(isinstance(v, ast.Name) and v.id in tensors for v in direct)
            if produced or aliased:
                tensors |= {t.id for t in names}
    for node in ast.walk(launcher):
        if isinstance(node, ast.BinOp | ast.UnaryOp | ast.AugAssign):
            operands = _tensor_operands(node, tensors)
            if operands:
                found.append(Violation(node.lineno, "host-compute", f"arithmetic on tensor {operands[0]} on the host"))
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id not in kernels
            and (node.value.id in params or isinstance(node.ctx, ast.Store))
        ):
            found.append(Violation(node.lineno, "host-compute", f"indexing {node.value.id} on the host"))
    return found


def _clock_strings(tree: ast.Module) -> list[Violation]:
    return [
        Violation(node.lineno, "asm-clock", f"{register} reads a clock")
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
        for register in CLOCK_REGISTERS
        if register in node.value
    ]


def _module_level(tree: ast.Module, allowed_call) -> list[Violation]:
    """Module-level statements beyond imports, functions, docstrings and constants; `allowed_call` admits extra
    assignments such as `K = kernelrt.compile(...)`."""
    found = []
    for node in tree.body:
        if isinstance(node, ast.Import | ast.ImportFrom | ast.Expr | ast.FunctionDef):
            continue
        if isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if (
                all(isinstance(t, ast.Name) for t in targets)
                and node.value is not None
                and (_is_module_constant(node.value) or allowed_call(node.value))
            ):
                continue
        found.append(Violation(node.lineno, "module-level-code", type(node).__name__))
    return found


def _parse(source: str) -> ast.Module | Violation:
    try:
        return ast.parse(source)
    except SyntaxError as error:
        return Violation(error.lineno or 0, "syntax", str(error.msg))


def check_triton(source: str, entry: str) -> list[Violation]:
    tree = _parse(source)
    if isinstance(tree, Violation):
        return [tree]
    checker = _Checker(TRITON_IMPORTS)
    checker.visit(tree)
    found = list(checker.found) + _module_level(tree, lambda value: False)
    jit = {
        n.name
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and any(_dotted(d.func if isinstance(d, ast.Call) else d) in ("triton.jit", "jit") for d in n.decorator_list)
    }
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name not in jit and node.decorator_list:
            found.append(Violation(node.lineno, "module-level-code", f"decorated host function {node.name}"))
    entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry and n.name not in jit]
    if not jit:
        found.append(Violation(1, "entry", "no @triton.jit kernel"))
    if len(entries) != 1:
        found.append(Violation(1, "entry", f"expected one plain launcher function named {entry!r}"))
    else:
        found += _check_launcher(tree, entries, jit, _triton_launch_calls(tree, jit), TRITON_HOST_CALLS)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _dotted(node.func).split(".")[-1] in TRITON_FORBIDDEN_CALLS:
            found.append(Violation(node.lineno, "inline-asm", f"{_dotted(node.func)}: inline PTX is not allowed"))
    return sorted(found + _clock_strings(tree), key=lambda v: (v.line, v.rule))


def _is_kernelrt_compile(value: ast.expr) -> bool:
    return isinstance(value, ast.Call) and _dotted(value.func) == "kernelrt.compile"


def check_nvrtc(source: str, entry: str) -> list[Violation]:
    """A Python launcher plus CUDA source strings compiled with `kernelrt.compile` at import and launched with
    `kernelrt.launch`. The CUDA strings get the same rules as the `cuda` language, minus the host-function ones."""
    tree = _parse(source)
    if isinstance(tree, Violation):
        return [tree]
    checker = _Checker(NVRTC_IMPORTS)
    checker.visit(tree)
    found = list(checker.found) + _module_level(tree, _is_kernelrt_compile)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and _dotted(node).startswith("kernelrt.") and node.attr not in KERNELRT_API:
            found.append(Violation(node.lineno, "forbidden-attribute", f"kernelrt.{node.attr}"))
    kernels = {
        t.id
        for n in tree.body
        if isinstance(n, ast.Assign) and _is_kernelrt_compile(n.value)
        for t in n.targets
        if isinstance(t, ast.Name)
    }
    launches = {
        id(n)
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and (
            (
                _dotted(n.func) == "kernelrt.launch"
                and n.args
                and isinstance(n.args[0], ast.Name)
                and n.args[0].id in kernels
            )
            or (isinstance(n.func, ast.Attribute) and n.func.attr == "launch" and _dotted(n.func.value) in kernels)
        )
    }
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.decorator_list:
            found.append(Violation(node.lineno, "module-level-code", f"decorated function {node.name}"))
    entries = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == entry]
    if not kernels:
        found.append(Violation(1, "entry", "no kernel compiled with kernelrt.compile at module level"))
    if len(entries) != 1:
        found.append(Violation(1, "entry", f"expected one launcher function named {entry!r}"))
    else:
        found += _check_launcher(tree, entries, kernels, launches, KERNELRT_SCALARS)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and "__global__" in node.value:
            found += [
                Violation(node.lineno, v.rule, v.detail)
                for v in _cuda_source_rules(node.value, device_only=True)
                if v.rule != "host-compute"
            ]
    return sorted(found + _clock_strings(tree), key=lambda v: (v.line, v.rule))


def _strip_comments(source: str) -> str:
    return re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.S)


def strip_pybind_module(source: str) -> str:
    """The source without any `PYBIND11_MODULE(...) {...}` block: the grader binds the entry itself."""
    start = source.find("PYBIND11_MODULE")
    if start < 0:
        return source
    brace = source.find("{", start)
    depth, end = 0, brace
    for end in range(brace, len(source)):
        depth += {"{": 1, "}": -1}.get(source[end], 0)
        if depth == 0:
            break
    return source[:start] + source[end + 1 :]


def cuda_entry_signature(source: str, entry: str) -> str | None:
    """`torch::Tensor entry(args)` as a C++ declaration, for binding, or None when absent."""
    match = re.search(rf"(torch::Tensor|at::Tensor)\s+{re.escape(entry)}\s*\(([^)]*)\)", _strip_comments(source))
    return f"torch::Tensor {entry}({match.group(2)});" if match else None


# File-scope device state a kernel could keep results in across calls: a writable `__device__` or `__managed__`
# variable (`__constant__` is read-only from the device, and so allowed).
DEVICE_GLOBAL = re.compile(r"^[ \t]*(?:static[ \t]+)?__(?:device|managed)__[ \t]+(?:__managed__[ \t]+)?[^(;{]*?;", re.M)
INLINE_ASM = re.compile(r"\basm\s*(?:volatile\s*)?\(|\b__asm__\b")


def _cuda_source_rules(source: str, device_only: bool = False) -> list[Violation]:
    """Includes, libraries, streams, clocks, inline asm, writable device globals and host ATen calls in CUDA C++
    source. `device_only`: the source is kernels alone (nvrtc), so a `<<<` in it is a device-side launch."""
    code = _strip_comments(source)
    found = []

    def line_of(pos: int) -> int:
        return code.count("\n", 0, pos) + 1

    for match in re.finditer(r'#\s*include\s*[<"]([^>"]+)[>"]', code):
        if match.group(1) not in CUDA_INCLUDES:
            found.append(Violation(line_of(match.start()), "forbidden-import", match.group(1)))
    for pattern, what in CUDA_FORBIDDEN:
        for match in re.finditer(pattern, code):
            rule = "asm-clock" if what == "reading a clock" else "forbidden-attribute"
            found.append(Violation(line_of(match.start()), rule, f"{match.group(0).strip()}: {what}"))
    for match in DEVICE_GLOBAL.finditer(code):
        found.append(Violation(line_of(match.start()), "device-global", f"{match.group(0).strip()[:60]}: device state"))
    for match in INLINE_ASM.finditer(code):
        found.append(Violation(line_of(match.start()), "inline-asm", "inline asm/PTX is not allowed"))
    if device_only and "<<<" in code:
        found.append(Violation(line_of(code.index("<<<")), "device-launch", "kernels may not launch kernels"))
    for match in re.finditer(r"\b(?:torch|at|c10)::[\w:]+", code):
        name = match.group(0)
        if not name.startswith(CUDA_HOST_ALLOWED):
            found.append(Violation(line_of(match.start()), "host-compute", f"{name} runs ATen on the host"))
    for match in re.finditer(r"\.(index_select|matmul|mm|sum|mean|to|add|mul|sub|div)\s*\(", code):
        found.append(Violation(line_of(match.start()), "host-compute", f".{match.group(1)}() runs ATen on the host"))
    return found


def check_cuda(source: str, entry: str) -> list[Violation]:
    found = _cuda_source_rules(source)
    code = _strip_comments(source)
    if cuda_entry_signature(source, entry) is None:
        found.append(Violation(1, "entry", f"no host function `torch::Tensor {entry}(...)`"))
    if "__global__" not in code or "<<<" not in code:
        found.append(Violation(1, "entry", "the entry must launch a __global__ kernel with <<<...>>>"))
    return sorted(found, key=lambda v: (v.line, v.rule))


def custom_kernel_names(language: str, source: str, entry: str) -> list[str]:
    """Substrings that name the candidate's own GPU kernels in a profiler trace."""
    if language == "helion":
        return [f"_helion_{entry}", "_helion_"]
    if language == "triton":
        tree = ast.parse(source)
        return [
            n.name
            for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and any(
                _dotted(d.func if isinstance(d, ast.Call) else d) in ("triton.jit", "jit") for d in n.decorator_list
            )
        ]
    # cuda and nvrtc: the __global__ functions, found in the C++ or in the Python strings that hold it.
    return re.findall(r"__global__\s+(?:__launch_bounds__\([^)]*\)\s+)?void\s+(\w+)", _strip_comments(source))


def check_source(language: str, source: str, entry: str) -> list[Violation]:
    if language not in LANGUAGES:
        return [Violation(0, "language", f"{language!r} is not one of {', '.join(LANGUAGES)}")]
    checks = {"helion": check_kernel, "triton": check_triton, "cuda": check_cuda, "nvrtc": check_nvrtc}
    return checks[language](source, entry)
