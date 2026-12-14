"""KernelBench's op sets fold every spelling of one op together, and the gate drops a training task that repeats a
KernelBench problem while keeping its fusions."""

from assay.kernel.generated_ops import build_tasks
from assay.kernel.kernelbench import (
    REVIEWED_NEAR_DUPLICATES,
    canonical_ops,
    gate,
    held_out_op_sets,
    load_problems,
)

MODULE = """
import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.bias = nn.Parameter(torch.randn(dim))

    def forward(self, x):
        {body}

batch_size = 16 * 2

def get_inputs():
    return [torch.rand(batch_size, 64) * 3]

def get_init_inputs():
    return [1]
"""


def _module(body: str) -> frozenset[str]:
    return canonical_ops(MODULE.format(body=body))


def _reference(expr: str, args: str = "x") -> frozenset[str]:
    return canonical_ops(
        f"import torch\nimport torch.nn.functional as F\n\ndef reference({args}):\n    return {expr}\n"
    )


def test_every_problem_is_pinned_and_parses_to_ops():
    problems = load_problems()
    for level in (1, 2):
        assert sorted(p["problem_id"] for p in problems if p["level"] == level) == list(range(1, 101))
    for p in problems:
        assert canonical_ops(p["source"]), p["file"]


def test_the_harness_sizes_init_draws_and_dim_literals_are_not_ops():
    assert _module("return torch.softmax(x, dim=-1)") == {"softmax"}


def test_spellings_of_one_op_share_a_set():
    assert _module("return x * torch.sigmoid(x)") == _reference("F.silu(x)")
    assert _module("return torch.max(x, dim=self.dim)[0]") == _reference("x.amax(-1)")
    assert _module("return x / torch.norm(x, p=2, dim=1, keepdim=True)") == _reference("F.normalize(x, dim=-1)")
    assert _module("return torch.mul(x, x)") == _reference("x * y", "x, y")
    assert _reference("F.layer_norm(x, x.shape[-1:])") == {"layernorm"}


def test_a_layer_counts_however_the_module_reaches_it():
    subclass = "import torch.nn as nn\n\nclass L(nn.LayerNorm):\n    def forward(self, x):\n        return super().forward(x)\n"
    held = "import torch.nn as nn\n\nclass C(nn.Module):\n    def __init__(self):\n        conv = nn.Conv3d\n        self.c = conv(1, 1, 3)\n\n    def forward(self, x):\n        return self.c(x)\n"
    aliased = "import torch.nn as M\n\nclass C(M.Module):\n    def __init__(self):\n        self.c = M.Conv2d(1, 1, 3)\n\n    def forward(self, x):\n        return self.c(x)\n"
    imported = "from torch.nn import MaxPool2d, Module\nfrom torch.nn import functional as F\n\nclass P(Module):\n    def __init__(self):\n        self.p = MaxPool2d(2)\n\n    def forward(self, x):\n        return F.relu(self.p(x))\n"
    imported_base = "from torch.nn import GroupNorm\n\nclass G(GroupNorm):\n    def forward(self, x):\n        return super().forward(x)\n"
    assert canonical_ops(subclass) == {"layernorm"}
    assert canonical_ops(held) == {"conv"}
    assert canonical_ops(aliased) == {"conv"}
    assert canonical_ops(imported) == {"maxpool", "relu"}
    assert canonical_ops(imported_base) == {"groupnorm"}


def test_initializers_are_not_ops():
    src = "import torch\nimport torch.nn as nn\n\nclass L(nn.Module):\n    def reset_parameters(self):\n        nn.init.xavier_uniform_(self.w)\n        self.w.data.mul_(0.5)\n\n    def forward(self, x):\n        return torch.relu(x)\n"
    assert canonical_ops(src) == {"relu"}


def test_a_class_named_like_an_op_still_counts_the_op():
    src = "import torch\nimport torch.nn as nn\n\nclass cumsum(nn.Module):\n    def forward(self, x):\n        return torch.cumsum(x, dim=1)\n"
    assert canonical_ops(src) == {"cumsum"}
    assert "L1-89_cumsum" in held_out_op_sets()[canonical_ops(src)]


def test_the_gate_drops_plain_repeats_and_keeps_fusions():
    tasks = {t.task_id: t.to_json() for t in build_tasks(set())[0]}
    kept, dropped = gate(list(tasks.values()))
    kept_ids = {t["task_id"] for t in kept}
    for task_id, problem in (
        ("gen-relu-plain", "L1-19_ReLU"),
        ("gen-softmax-floa", "L1-23_Softmax"),
        ("gen-silu-plain", "L1-25_Swish"),
        ("gen-row-max-of-x-floa", "L1-49_Max_reduction_over_a_dimension"),
        ("gen-rms-norm-plain", "L1-36_RMSNorm"),
    ):
        assert problem in dropped[task_id], task_id
    assert {"gen-relu-bias", "gen-rms-norm-weight", "gen-scaled-softmax-floa", "gen-row-rms-of-x-floa"} <= kept_ids
    assert kept_ids.isdisjoint(REVIEWED_NEAR_DUPLICATES)
