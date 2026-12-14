"""The runtime a CUDA candidate under the `nvrtc` language imports: compile `__global__` kernels from a source string
with NVRTC, and launch them on PyTorch's current stream. Only `compile`, `launch`, `i32`, `i64` and `f32` are
public; the grader's static checks refuse any other attribute of this module.

    K = kernelrt.compile(SOURCE, "heat")
    kernelrt.launch(K, grid=(gx, gy), block=(32, 8), args=(u, out, m, n))   # or K.launch(grid, block, args)

Each argument is converted to the C type the kernel's own signature declares: a tensor or an integer address for a
pointer, a Python number for a scalar. `i32`/`i64`/`f32` still force a type."""

import hashlib
import re

import numpy as np
import torch
from cuda.core import Device, LaunchConfig, Program, ProgramOptions
from cuda.core import launch as _launch

INCLUDE_PATH = "/usr/local/cuda/include"
_kernels: dict[str, "Kernel"] = {}
# C scalar types, by the numpy type that carries them.
_SCALARS = {
    "int": np.int32,
    "int32_t": np.int32,
    "unsigned": np.uint32,
    "unsigned int": np.uint32,
    "uint32_t": np.uint32,
    "long long": np.int64,
    "int64_t": np.int64,
    "long": np.int64,
    "size_t": np.uint64,
    "uint64_t": np.uint64,
    "unsigned long long": np.uint64,
    "float": np.float32,
    "double": np.float64,
    "bool": np.bool_,
    "short": np.int16,
    "char": np.int8,
    "unsigned char": np.uint8,
}
_streams: dict[int, object] = {}


class _TorchStream:
    """The current torch stream, through the `__cuda_stream__` protocol cuda.core reads."""

    def __init__(self, handle: int) -> None:
        self.handle = handle

    def __cuda_stream__(self) -> tuple[int, int]:
        return (0, self.handle)


class Kernel:
    """A compiled kernel and its C parameter types; `launch` is the same as `kernelrt.launch(self, ...)`."""

    def __init__(self, function, types: list[str]) -> None:
        self.function = function
        self.types = types

    def launch(self, grid, block, args, shared_mem: int = 0) -> None:
        launch(self, grid, block, args, shared_mem)


def _device() -> Device:
    device = Device(torch.cuda.current_device())
    device.set_current()
    return device


def i32(value: int) -> np.int32:
    return np.int32(value)


def i64(value: int) -> np.int64:
    return np.int64(value)


def f32(value: float) -> np.float32:
    return np.float32(value)


def _program_options(arch: str, options) -> ProgramOptions:
    """NVRTC options from the flags a candidate may pass: fast math, a register cap and macro definitions. The target
    architecture is always this GPU's, and optimization-level or debug flags are ignored; anything else raises."""
    fast_math, max_registers, macros = False, None, []
    for flag in options or ():
        bare = flag.lstrip("-")
        if bare in ("use_fast_math", "use-fast-math"):
            fast_math = True
        elif bare.startswith(("maxrregcount=", "maxrregcount ")):
            max_registers = int(bare.split("=", 1)[-1].split()[-1])
        elif flag.startswith("-D"):
            macro = flag[2:]
            macros.append(tuple(macro.split("=", 1)) if "=" in macro else macro)
        elif bare.startswith(
            ("arch", "gpu-architecture", "std", "O", "lineinfo", "restrict", "extra-device-vectorization")
        ):
            continue  # the architecture is pinned, and the rest only tune what NVRTC already does
        else:
            raise ValueError(
                f"unsupported NVRTC option {flag!r}; use --use_fast_math, -maxrregcount=N or -DNAME[=VALUE]"
            )
    return ProgramOptions(
        arch=arch,
        std="c++17",
        include_path=[INCLUDE_PATH],
        use_fast_math=fast_math,
        max_register_count=max_registers,
        define_macro=macros or None,
    )


def compile(source: str, name: str, options=None, arch=None, **_ignored):  # noqa: A001  (the name candidates call)
    """The kernel `name` from `source`, compiled once per source and options for this GPU's architecture. `arch` is
    accepted and ignored: the kernel always targets the GPU it runs on."""
    key = hashlib.sha256(f"{name}\0{source}\0{list(options or [])}".encode()).hexdigest()
    if key not in _kernels:
        device = _device()
        major, minor = device.compute_capability
        program_options = _program_options(f"sm_{major}{minor}", options)
        module = Program(source, code_type="c++", options=program_options).compile("cubin", name_expressions=(name,))
        _kernels[key] = Kernel(module.get_kernel(name), _parameter_types(source, name))
    return _kernels[key]


def _parameter_types(source: str, name: str) -> list[str]:
    """The C type of each parameter of `__global__ ... name(...)`, with qualifiers dropped: `float*`, `int`, ..."""
    code = re.sub(r"//[^\n]*|/\*.*?\*/", "", source, flags=re.S)
    match = re.search(rf"__global__[^;{{]*?\b{re.escape(name)}\s*\(([^)]*)\)", code, flags=re.S)
    if not match or not match.group(1).strip() or match.group(1).strip() == "void":
        return []
    types = []
    for param in match.group(1).split(","):
        param = re.sub(r"\b(const|volatile|__restrict__|__restrict|restrict)\b", " ", param)
        param = re.sub(r"\[[^\]]*\]", "*", param)
        pointer = "*" in param or "&" in param
        words = param.replace("*", " ").replace("&", " ").split()
        base = " ".join(words[:-1]) if len(words) > 1 else (words[0] if words else "")
        types.append("*" if pointer else base)
    return types


def _convert(arg, c_type: str | None):
    if isinstance(arg, np.generic):
        return arg
    if isinstance(arg, torch.Tensor):
        if c_type not in (None, "*"):
            raise TypeError(f"a tensor was passed where the kernel declares {c_type}")
        return np.uint64(arg.data_ptr())  # a device pointer, 8 bytes like the C ABI
    if c_type == "*":
        if not isinstance(arg, int):
            raise TypeError(f"{arg!r} passed where the kernel declares a pointer")
        return np.uint64(arg)
    scalar = _SCALARS.get(c_type or "")
    if scalar is None:
        raise TypeError(f"cannot pass {arg!r} as {c_type!r}; wrap it with kernelrt.i32, i64 or f32")
    return scalar(arg)


def launch(kernel: Kernel, grid, block, args, shared_mem: int = 0) -> None:
    """Launch on torch's current stream, so the call orders with torch work and CUDA graphs capture it."""
    device = _device()
    handle = torch.cuda.current_stream().cuda_stream
    if handle not in _streams:
        _streams[handle] = device.create_stream(_TorchStream(handle))
    types = kernel.types
    if types and len(types) != len(args):
        raise TypeError(f"the kernel takes {len(types)} arguments, {len(args)} were passed")
    converted = [_convert(arg, types[i] if types else None) for i, arg in enumerate(args)]
    config = LaunchConfig(grid=tuple(grid), block=tuple(block), shmem_size=shared_mem)
    _launch(_streams[handle], config, kernel.function, *converted)
