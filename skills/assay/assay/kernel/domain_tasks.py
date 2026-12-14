"""Probe tasks from non-LLM domains (stencils, image and signal processing, finite-field arithmetic, classical ML),
two or so per domain, for measuring where gpt-oss-20b falters before the team picks a domain. Each times against the
fastest eager form a practitioner would write. `python -m assay.kernel.domain_tasks out.jsonl`."""

import json
import sys

from assay.kernel.task import ShapeFamily, Task

GRID_INPUTS = """
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(shape["m"], shape["n"], device="cuda", dtype=getattr(torch, dtype), generator=g),)
"""

HEAT_STEP = """
import torch

def _step(u):
    lap = torch.zeros_like(u)
    lap[1:-1, 1:-1] = u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:] - 4 * u[1:-1, 1:-1]
    return u + 0.2 * lap
"""

def _heat_steps(steps: int) -> Task:
    """`steps` explicit Euler steps of the 2D heat equation in one call: the multi-step tiers, where fusing steps
    (time tiling with halos) is the optimization a compiler does not make."""
    return Task(
        task_id=f"stencil-heat2d-{steps}step",
        family="stencil",
        entry="heat_steps",
        signature="(u: torch.Tensor) -> torch.Tensor",
        reference_src=HEAT_STEP + f"\n\ndef reference(u):\n    for _ in range({steps}):\n        u = _step(u)\n    return u\n",
        inputs_src=GRID_INPUTS,
        shapes=ShapeFamily({"m": (64, 8192), "n": (64, 8192)}),
        visible=({"m": 4096, "n": 4096}, {"m": 1000, "n": 3000}),
        dtypes=("float32",),
        notes=f"{steps} explicit Euler steps of the 2D heat equation (the step of stencil-heat2d-1step, applied "
        f"{steps} times). Fusing steps (time tiling with halos) is allowed and expected.",
    )


PRIME = 998244353  # NTT-friendly: 119 * 2^23 + 1, primitive root 3

NTT_REFERENCE = f"""
import torch

P = {PRIME}


def _bit_reverse(n, device):
    bits = n.bit_length() - 1
    idx = torch.arange(n, device=device)
    rev = torch.zeros_like(idx)
    for b in range(bits):
        rev |= ((idx >> b) & 1) << (bits - 1 - b)
    return rev


def reference(a):
    a = a.to(torch.int64)
    n = a.shape[-1]
    a = a[..., _bit_reverse(n, a.device)].clone()
    length = 2
    while length <= n:
        exps = torch.arange(length // 2, device=a.device)
        w = torch.ones(length // 2, dtype=torch.int64, device=a.device)
        base = pow(3, (P - 1) // length, P)
        for bit in range(max(1, (length // 2).bit_length())):
            w = torch.where((exps >> bit) & 1 == 1, w * base % P, w)
            base = base * base % P
        blocks = a.view(*a.shape[:-1], n // length, length)
        even, odd = blocks[..., : length // 2], blocks[..., length // 2 :] * w % P
        blocks.copy_(torch.cat([(even + odd) % P, (even - odd) % P], dim=-1))
        length *= 2
    return a
"""

TASKS = [
    Task(
        task_id="stencil-heat2d-1step",
        family="stencil",
        entry="heat_step",
        signature="(u: torch.Tensor) -> torch.Tensor",
        reference_src=HEAT_STEP + "\n\ndef reference(u):\n    return _step(u)\n",
        inputs_src=GRID_INPUTS,
        shapes=ShapeFamily({"m": (64, 8192), "n": (64, 8192)}),
        visible=({"m": 4096, "n": 4096}, {"m": 1000, "n": 3000}),
        dtypes=("float32",),
        notes="One explicit Euler step of the 2D heat equation: 5-point Laplacian, coefficient 0.2, boundary rows and "
        "columns get zero Laplacian (they stay unchanged).",
    ),
    Task(
        task_id="image-gaussian-blur-5x5",
        family="image",
        entry="blur",
        signature="(img: torch.Tensor) -> torch.Tensor",
        reference_src="""
import torch

K = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0]) / 16.0


def reference(img):
    k = K.to(img.device, img.dtype)
    x = torch.nn.functional.pad(img[:, None], (2, 2, 2, 2), mode="reflect")
    x = torch.nn.functional.conv2d(x, k.view(1, 1, 1, 5))
    x = torch.nn.functional.conv2d(x, k.view(1, 1, 5, 1))
    return x[:, 0]
""",
        inputs_src="""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.rand(shape["b"], shape["h"], shape["w"], device="cuda", dtype=getattr(torch, dtype), generator=g),)
""",
        shapes=ShapeFamily({"b": (1, 16), "h": (64, 4096), "w": (64, 4096)}),
        visible=({"b": 4, "h": 2160, "w": 3840}, {"b": 1, "h": 333, "w": 517}),
        dtypes=("float32",),
        notes="Separable 5x5 binomial blur [1,4,6,4,1]/16 per image with reflect padding (edge pixel not repeated), "
        "as cv2.GaussianBlur with BORDER_REFLECT_101.",
    ),
    Task(
        task_id="signal-fir-63tap",
        family="signal",
        entry="fir",
        signature="(x: torch.Tensor, taps: torch.Tensor) -> torch.Tensor",
        reference_src="""
import torch

def reference(x, taps):
    k = taps.numel()
    y = torch.nn.functional.conv1d(torch.nn.functional.pad(x[:, None], (k - 1, 0)), taps.flip(0).view(1, 1, k))
    return y[:, 0]
""",
        inputs_src="""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dt = getattr(torch, dtype)
    x = torch.randn(shape["b"], shape["t"], device="cuda", dtype=dt, generator=g)
    taps = torch.randn(63, device="cuda", dtype=dt, generator=g) / 8
    return (x, taps)
""",
        shapes=ShapeFamily({"b": (1, 64), "t": (1024, 1 << 20)}),
        visible=({"b": 16, "t": 262144}, {"b": 3, "t": 5000}),
        dtypes=("float32",),
        notes="Causal FIR filter per channel: y[b, t] = sum_k taps[k] * x[b, t - k], zero before t = 0 (as "
        "scipy.signal.lfilter(taps, 1, x)). 63 taps.",
    ),
    Task(
        task_id="field-ntt-1024",
        family="finite_field",
        entry="ntt",
        signature="(a: torch.Tensor) -> torch.Tensor",
        reference_src=NTT_REFERENCE,
        inputs_src=f"""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randint(0, {PRIME}, (shape["b"], shape["n"]), device="cuda", dtype=torch.int64, generator=g),)
""",
        shapes=ShapeFamily({"b": (1, 4096), "n": (1024, 1024)}),
        visible=({"b": 1024, "n": 1024}, {"b": 7, "n": 1024}),
        dtypes=("int64",),
        notes=f"Forward number-theoretic transform of each row, length 1024, modulo the prime {PRIME} with primitive "
        f"root 3: out[k] = sum_j a[j] * w^(j*k) mod p, w = 3^((p-1)/1024). Exact integer output.",
    ),
    Task(
        task_id="field-modmul",
        family="finite_field",
        entry="modmul",
        signature="(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor",
        reference_src=f"""
import torch

def reference(a, b):
    return (a.to(torch.int64) * b.to(torch.int64)) % {PRIME}
""",
        inputs_src=f"""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return tuple(torch.randint(0, {PRIME}, (shape["n"],), device="cuda", dtype=torch.int64, generator=g) for _ in range(2))
""",
        shapes=ShapeFamily({"n": (1 << 12, 1 << 26)}),
        visible=({"n": 1 << 24},),
        dtypes=("int64",),
        notes=f"Elementwise modular multiply (a * b) mod {PRIME} for int64 inputs in [0, p). Exact.",
    ),
    Task(
        task_id="ml-kmeans-assign",
        family="classical_ml",
        entry="assign",
        signature="(points: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor",
        reference_src="""
import torch

def reference(points, centroids):
    return torch.cdist(points, centroids).min(dim=1).values.pow(2)
""",
        inputs_src="""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    points = torch.randn(shape["n"], shape["d"], device="cuda", dtype=torch.float32, generator=g)
    centroids = torch.randn(shape["k"], shape["d"], device="cuda", dtype=torch.float32, generator=g)
    return (points, centroids)
""",
        shapes=ShapeFamily({"n": (1024, 1 << 21), "k": (8, 1024), "d": (2, 128)}),
        visible=({"n": 1 << 20, "k": 256, "d": 32}, {"n": 5000, "k": 10, "d": 3}),
        dtypes=("float32",),
        notes="k-means assignment cost: for each point, the squared Euclidean distance to its nearest centroid. "
        "Output float32 [n].",
    ),
]

LBM_SHARED = """
import torch

E = [(0, 0), (1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 1), (-1, -1), (1, -1)]
W = [4 / 9] + [1 / 9] * 4 + [1 / 36] * 4


def _feq(rho, ux, uy):
    usq = ux * ux + uy * uy
    out = []
    for (ex, ey), w in zip(E, W):
        eu = ex * ux + ey * uy
        out.append(w * rho * (1 + 3 * eu + 4.5 * eu * eu - 1.5 * usq))
    return torch.stack(out)
"""

STENCIL_TIERS = [
    _heat_steps(2),
    _heat_steps(4),
    _heat_steps(8),
    Task(
        task_id="stencil-heat3d-7pt",
        family="stencil",
        entry="heat_step3d",
        signature="(u: torch.Tensor) -> torch.Tensor",
        reference_src="""
import torch

def reference(u):
    lap = torch.zeros_like(u)
    c = u[1:-1, 1:-1, 1:-1]
    lap[1:-1, 1:-1, 1:-1] = (
        u[:-2, 1:-1, 1:-1] + u[2:, 1:-1, 1:-1] + u[1:-1, :-2, 1:-1] + u[1:-1, 2:, 1:-1]
        + u[1:-1, 1:-1, :-2] + u[1:-1, 1:-1, 2:] - 6 * c
    )
    return u + 0.1 * lap
""",
        inputs_src="""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(shape["d"], shape["m"], shape["n"], device="cuda", dtype=getattr(torch, dtype), generator=g),)
""",
        shapes=ShapeFamily({"d": (16, 512), "m": (16, 512), "n": (16, 512)}),
        visible=({"d": 256, "m": 256, "n": 256}, {"d": 37, "m": 100, "n": 203}),
        dtypes=("float32",),
        notes="One explicit step of the 3D heat equation: 7-point Laplacian, coefficient 0.1; boundary cells unchanged.",
    ),
    Task(
        task_id="stencil-acoustic2d-r4",
        family="stencil",
        entry="wave_step",
        signature="(u_prev: torch.Tensor, u: torch.Tensor) -> torch.Tensor",
        reference_src="""
import torch

C = [-205 / 72, 8 / 5, -1 / 5, 8 / 315, -1 / 560]


def reference(u_prev, u):
    m, n = u.shape
    lap = 2 * C[0] * u[4:-4, 4:-4]
    for r in range(1, 5):
        lap = lap + C[r] * (u[4 - r:m - 4 - r, 4:-4] + u[4 + r:m - 4 + r, 4:-4] + u[4:-4, 4 - r:n - 4 - r] + u[4:-4, 4 + r:n - 4 + r])
    out = u.clone()
    out[4:-4, 4:-4] = 2 * u[4:-4, 4:-4] - u_prev[4:-4, 4:-4] + 0.1 * lap
    return out
""",
        inputs_src="""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dt = getattr(torch, dtype)
    return tuple(torch.randn(shape["m"], shape["n"], device="cuda", dtype=dt, generator=g) for _ in range(2))
""",
        shapes=ShapeFamily({"m": (64, 8192), "n": (64, 8192)}),
        visible=({"m": 4096, "n": 4096}, {"m": 999, "n": 2001}),
        dtypes=("float32",),
        notes="One leapfrog step of the 2D acoustic wave equation, as in seismic modelling: 8th-order (radius-4) "
        "Laplacian with coefficients [-205/72, 8/5, -1/5, 8/315, -1/560] per axis, out = 2u - u_prev + 0.1 * lap on "
        "the interior; the 4-cell border keeps u.",
    ),
    Task(
        task_id="lbm-d2q9-step",
        family="lattice_boltzmann",
        entry="lbm_step",
        signature="(f: torch.Tensor) -> torch.Tensor",
        reference_src=LBM_SHARED + """

def reference(f):
    rho = f.sum(0)
    ux = sum(f[i] * E[i][0] for i in range(9)) / rho
    uy = sum(f[i] * E[i][1] for i in range(9)) / rho
    post = f - (f - _feq(rho, ux, uy)) / 0.6
    return torch.stack([torch.roll(post[i], shifts=(E[i][1], E[i][0]), dims=(0, 1)) for i in range(9)])
""",
        inputs_src=LBM_SHARED + """

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    m, n = shape["m"], shape["n"]
    rho = 1 + 0.1 * torch.rand(m, n, device="cuda", generator=g, dtype=torch.float64)
    ux, uy = (0.05 * torch.randn(m, n, device="cuda", generator=g, dtype=torch.float64) for _ in range(2))
    return (_feq(rho, ux, uy).to(getattr(torch, dtype)).contiguous(),)
""",
        shapes=ShapeFamily({"m": (32, 4096), "n": (32, 4096)}),
        visible=({"m": 2048, "n": 2048}, {"m": 300, "n": 517}),
        dtypes=("float32",),
        notes="One lattice-Boltzmann D2Q9 step on a periodic grid: f is [9, m, n] (rows are y, columns x). BGK "
        "collision with tau 0.6 against the standard D2Q9 equilibrium, then streaming: population i moves by its "
        "velocity E[i] = (ex, ey) with wrap-around. E = [(0,0),(1,0),(0,1),(-1,0),(0,-1),(1,1),(-1,1),(-1,-1),(1,-1)], "
        "weights [4/9, 1/9 x4, 1/36 x4].",
    ),
    Task(
        task_id="poisson-redblack-sweep",
        family="iterative_solver",
        entry="rb_sweep",
        signature="(u: torch.Tensor, f: torch.Tensor) -> torch.Tensor",
        reference_src="""
import torch

def reference(u, f):
    u = u.clone()
    m, n = u.shape
    ii = torch.arange(m, device=u.device)[:, None]
    jj = torch.arange(n, device=u.device)[None, :]
    inner = (ii > 0) & (ii < m - 1) & (jj > 0) & (jj < n - 1)
    for color in (0, 1):
        mask = inner & ((ii + jj) % 2 == color)
        nb = torch.zeros_like(u)
        nb[1:-1, 1:-1] = u[:-2, 1:-1] + u[2:, 1:-1] + u[1:-1, :-2] + u[1:-1, 2:]
        u = torch.where(mask, 0.25 * (nb - f), u)
    return u
""",
        inputs_src="""
import torch

def make_inputs(shape, dtype, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dt = getattr(torch, dtype)
    return tuple(torch.randn(shape["m"], shape["n"], device="cuda", dtype=dt, generator=g) for _ in range(2))
""",
        shapes=ShapeFamily({"m": (64, 8192), "n": (64, 8192)}),
        visible=({"m": 4096, "n": 4096}, {"m": 501, "n": 1000}),
        dtypes=("float32",),
        notes="One red-black Gauss-Seidel sweep for the 5-point Poisson problem lap(u) = f with h = 1: first update every "
        "interior red cell ((i + j) even) to 0.25 * (sum of 4 neighbours - f), then every interior black cell using the "
        "updated reds. The boundary is fixed.",
    ),
]


if __name__ == "__main__":
    with open(sys.argv[1], "w", encoding="utf-8") as out:
        for task in TASKS + STENCIL_TIERS:
            out.write(json.dumps(Task.from_json(task.to_json()).to_json()) + "\n")
