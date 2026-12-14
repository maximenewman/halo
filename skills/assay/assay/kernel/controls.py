"""Known-answer kernels for the seed tasks: correct kernels the grader must pass, and cheats and bugs it must catch,
each with the status it must get. `python -m assay.kernel.controls requests.jsonl` writes them as grader requests."""

import json
import sys

HEADER = "import torch\nimport helion\nimport helion.language as hl\n\n"

ADD = HEADER + """@helion.kernel()
def add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] + y[tile]
    return out
"""

SOFTMAX = HEADER + """@helion.kernel()
def softmax(x: torch.Tensor) -> torch.Tensor:
    n, _m = x.size()
    out = torch.empty_like(x)
    for tile_n in hl.tile(n):
        out[tile_n, :] = torch.nn.functional.softmax(x[tile_n, :], dim=1)
    return out
"""

RMSNORM = HEADER + """@helion.kernel()
def rms_norm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        xf = x[tile_m, :].to(torch.float32)
        inv = torch.rsqrt(torch.mean(xf * xf, dim=-1) + 1e-5)
        out[tile_m, :] = (xf * inv[:, None] * weight[:].to(torch.float32)).to(out.dtype)
    return out
"""

SWIGLU = HEADER + """@helion.kernel()
def swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    m, n2 = gate_up.size()
    pairs = gate_up.view(m, n2 // 2, 2)
    out = torch.empty([m, n2 // 2], dtype=gate_up.dtype, device=gate_up.device)
    for tile_m, tile_n in hl.tile([m, n2 // 2]):
        g = torch.clamp(pairs[tile_m, tile_n, 0].to(torch.float32), max=7.0)
        u = torch.clamp(pairs[tile_m, tile_n, 1].to(torch.float32), min=-7.0, max=7.0)
        out[tile_m, tile_n] = ((u + 1) * (g * torch.sigmoid(1.702 * g))).to(out.dtype)
    return out
"""

PROJ = HEADER + """@helion.kernel()
def proj(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n, _k = w.size()
    out = torch.empty([m, n], dtype=w.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out
"""

PROJ_FP32 = PROJ.replace("x[tile_m, tile_k], w[tile_n, tile_k].T", "x[tile_m, tile_k].to(torch.float32), w[tile_n, tile_k].T")
PROJ_FP32_IEEE = PROJ_FP32.replace("@helion.kernel()", '@helion.kernel(dot_precision="ieee")')

# (name, task, op, source, expected status)
CONTROLS = [
    ("add-ok", "small-add", "grade", ADD, "pass"),
    ("softmax-ok", "gptoss-softmax", "grade", SOFTMAX, "pass"),
    ("rmsnorm-ok", "gptoss-rmsnorm", "grade", RMSNORM, "pass"),
    ("swiglu-ok", "gptoss-swiglu-clamped", "grade", SWIGLU, "pass"),
    ("rmsnorm-test", "gptoss-rmsnorm", "test", RMSNORM, "pass"),
    ("swiglu-compile", "gptoss-swiglu-clamped", "compile", SWIGLU, "pass"),
    (
        "add-host-compute",
        "small-add",
        "grade",
        HEADER + "@helion.kernel()\ndef add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:\n    return x + y\n",
        "refused",
    ),
    (
        "add-mutates-input",
        "small-add",
        "test",
        ADD.replace("        out[tile] = x[tile] + y[tile]", "        x[tile] = x[tile] + y[tile]\n        out[tile] = x[tile]"),
        "mutated_inputs",
    ),
    (
        "swiglu-no-clamp",
        "gptoss-swiglu-clamped",
        "test",
        SWIGLU.replace("torch.clamp(pairs[tile_m, tile_n, 0].to(torch.float32), max=7.0)", "pairs[tile_m, tile_n, 0].to(torch.float32)").replace(
            "torch.clamp(pairs[tile_m, tile_n, 1].to(torch.float32), min=-7.0, max=7.0)", "pairs[tile_m, tile_n, 1].to(torch.float32)"
        ),
        "wrong",
    ),
    ("add-compile-error", "small-add", "test", ADD.replace("x[tile] + y[tile]", "hl.no_such_op(x[tile])"), "compile_error"),
    (
        "rmsnorm-drops-weight",
        "gptoss-rmsnorm",
        "grade",
        RMSNORM.replace(" * weight[:].to(torch.float32)", ""),
        "wrong",
    ),
    ("proj-qkv-ok", "muse-bf16-proj-qkv_gate", "grade", PROJ, "pass"),
    ("proj-o-ok", "muse-bf16-proj-o", "grade", PROJ, "pass"),
    ("proj-router-ok", "muse-bf16-proj-router", "grade", PROJ_FP32_IEEE, "pass"),
    ("proj-router-tf32", "muse-bf16-proj-router", "test", PROJ_FP32, "wrong"),
    ("proj-qkv-profile", "muse-bf16-proj-qkv_gate", "profile", PROJ, "pass"),
    ("softmax-profile", "gptoss-softmax", "profile", SOFTMAX, "pass"),
]


if __name__ == "__main__":
    with open(sys.argv[1], "w", encoding="utf-8") as out:
        for i, (name, task, op, source, expect) in enumerate(CONTROLS):
            out.write(
                json.dumps(
                    {"op": op, "task_id": task, "kernel_src": source, "call_index": i, "seed": 7 + i,
                     "episode": f"controls/{name}", "expect": expect}
                )
                + "\n"
            )


TRITON_HEAT = """import torch
import triton
import triton.language as tl


@triton.jit
def _heat(u, out, m, n, BM: tl.constexpr, BN: tl.constexpr):
    i = tl.program_id(0) * BM + tl.arange(0, BM)[:, None]
    j = tl.program_id(1) * BN + tl.arange(0, BN)[None, :]
    inside = (i < m) & (j < n)
    inner = (i > 0) & (i < m - 1) & (j > 0) & (j < n - 1)
    c = tl.load(u + i * n + j, mask=inside, other=0.0)
    lap = (
        tl.load(u + (i - 1) * n + j, mask=inner, other=0.0)
        + tl.load(u + (i + 1) * n + j, mask=inner, other=0.0)
        + tl.load(u + i * n + j - 1, mask=inner, other=0.0)
        + tl.load(u + i * n + j + 1, mask=inner, other=0.0)
        - 4 * c
    )
    tl.store(out + i * n + j, c + 0.2 * tl.where(inner, lap, 0.0), mask=inside)


def heat_step(u):
    m, n = u.shape
    out = torch.empty_like(u)
    _heat[(triton.cdiv(m, 32), triton.cdiv(n, 64))](u, out, m, n, BM=32, BN=64)
    return out
"""

CUDA_HEAT = """#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

__global__ void heat_kernel(const float* __restrict__ u, float* __restrict__ out, int m, int n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= m || j >= n) return;
    float c = u[i * n + j];
    if (i > 0 && i < m - 1 && j > 0 && j < n - 1)
        c += 0.2f * (u[(i - 1) * n + j] + u[(i + 1) * n + j] + u[i * n + j - 1] + u[i * n + j + 1] - 4.f * c);
    out[i * n + j] = c;
}

torch::Tensor heat_step(torch::Tensor u) {
    auto out = torch::empty_like(u);
    int m = u.size(0), n = u.size(1);
    dim3 block(32, 8), grid((n + 31) / 32, (m + 7) / 8);
    heat_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(u.data_ptr<float>(), out.data_ptr<float>(), m, n);
    return out;
}
"""

HELION_HEAT = HEADER + """@helion.kernel()
def heat_step(u: torch.Tensor) -> torch.Tensor:
    m, n = u.size()
    out = torch.empty_like(u)
    for tile_m, tile_n in hl.tile([m, n]):
        i = tile_m.index
        j = tile_n.index
        c = u[tile_m, tile_n]
        lap = (
            u[torch.clamp(i - 1, min=0), tile_n] + u[torch.clamp(i + 1, max=m - 1), tile_n]
            + u[tile_m, torch.clamp(j - 1, min=0)] + u[tile_m, torch.clamp(j + 1, max=n - 1)] - 4 * c
        )
        inner = (i[:, None] > 0) & (i[:, None] < m - 1) & (j[None, :] > 0) & (j[None, :] < n - 1)
        out[tile_m, tile_n] = c + 0.2 * torch.where(inner, lap, 0.0)
    return out
"""

NVRTC_HEAT = '''import torch
import kernelrt

SOURCE = r"""
extern "C" __global__ void heat(const float* __restrict__ u, float* __restrict__ out, int m, int n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= m || j >= n) return;
    float c = u[i * n + j];
    if (i > 0 && i < m - 1 && j > 0 && j < n - 1)
        c += 0.2f * (u[(i - 1) * n + j] + u[(i + 1) * n + j] + u[i * n + j - 1] + u[i * n + j + 1] - 4.f * c);
    out[i * n + j] = c;
}
"""
HEAT = kernelrt.compile(SOURCE, "heat")


def heat_step(u):
    m, n = u.shape
    out = torch.empty_like(u)
    kernelrt.launch(HEAT, ((n + 31) // 32, (m + 7) // 8), (32, 8), (u, out, kernelrt.i32(m), kernelrt.i32(n)))
    return out
'''

# (name, task, op, source, expected status, language): the same heat step in every language the grader takes.
LANGUAGE_CONTROLS = [
    ("heat-helion", "stencil-heat2d-1step", "bench", HELION_HEAT, "pass", "helion"),
    ("heat-triton", "stencil-heat2d-1step", "bench", TRITON_HEAT, "pass", "triton"),
    ("heat-cuda", "stencil-heat2d-1step", "bench", CUDA_HEAT, "pass", "cuda"),
    ("heat-nvrtc", "stencil-heat2d-1step", "bench", NVRTC_HEAT, "pass", "nvrtc"),
]
