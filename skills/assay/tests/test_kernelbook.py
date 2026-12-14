import ast
import unittest

from assay.kernel.kernelbook import build_task, op_signature, reject_reason, scale_range, select

LAYERNORM = """
import torch
import torch.nn as nn


class LayerNorm(nn.Module):

    def __init__(self, weights, eps=1e-05):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(weights))
        self.beta = nn.Parameter(torch.zeros(weights))
        nn.init.normal_(self.gamma)
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.gamma * (x - mean) / (std + self.eps) + self.beta


def get_inputs():
    return [torch.rand([4, 4, 4, 4])]


def get_init_inputs():
    return [[], {'weights': 4}]
"""


def row(source=LAYERNORM, entry="LayerNorm", licenses=("MIT",), uuid=7):
    return {"python_code": source, "entry_point": entry, "licenses": list(licenses), "uuid": uuid, "repo_name": "r/r"}


class RejectTest(unittest.TestCase):
    def test_random_init_and_random_harness_are_allowed(self):
        self.assertIsNone(reject_reason(row()))

    def test_randomness_in_forward_is_refused(self):
        src = LAYERNORM.replace("mean = x.mean", "noise = torch.randn_like(x)\n        mean = x.mean")
        self.assertEqual(reject_reason(row(src)), "call:randn_like")

    def test_host_round_trip_is_refused(self):
        self.assertEqual(reject_reason(row(LAYERNORM.replace("self.eps)", "self.eps.item())"))), "call:item")

    def test_non_permissive_license_is_refused(self):
        self.assertEqual(reject_reason(row(licenses=("GPL-3.0",))), "license")
        self.assertEqual(reject_reason(row(licenses=())), "license")

    def test_forward_keeping_state_is_refused(self):
        src = LAYERNORM.replace("mean = x.mean", "self.last = x\n        mean = x.mean")
        self.assertEqual(reject_reason(row(src)), "forward-mutates-self")

    def test_unknown_import_is_refused(self):
        self.assertEqual(reject_reason(row("import scipy\n" + LAYERNORM)), "import")


class SignatureTest(unittest.TestCase):
    def test_renamed_copy_shares_the_signature(self):
        renamed = LAYERNORM.replace("LayerNorm", "MyNorm").replace("gamma", "g").replace("[4, 4, 4, 4]", "[2, 8]")
        self.assertEqual(op_signature(LAYERNORM), op_signature(renamed))

    def test_harness_calls_do_not_count(self):
        self.assertNotIn("rand", op_signature(LAYERNORM))
        self.assertIn("std", op_signature(LAYERNORM))

    def test_layer_used_as_base_class_counts(self):
        src = "import torch.nn as nn\nclass C(nn.Conv1d):\n    pass\n"
        self.assertEqual(op_signature(src), ("conv1d",))

    def test_select_keeps_one_per_signature_and_skips_existing(self):
        copy = row(LAYERNORM.replace("LayerNorm", "Norm2"), entry="Norm2", uuid=8)
        kept, reasons = select([row(), copy], [])
        self.assertEqual([r["uuid"] for r in kept], [7])
        self.assertEqual(reasons["duplicate"], 1)
        kept, reasons = select([row()], [LAYERNORM])
        self.assertEqual(kept, [])


class ScaleTest(unittest.TestCase):
    def test_range_bounds_the_largest_input(self):
        lo, hi = scale_range([["n", "n", "n", "n"], ["n"]])
        self.assertGreaterEqual(lo**4, 1 << 20)
        self.assertLessEqual(hi**4, 1 << 24)
        self.assertEqual((lo % 8, hi % 8), (0, 0))

    def test_no_scaled_dimension_has_no_range(self):
        self.assertIsNone(scale_range([[3, 5]]))


class BuildTest(unittest.TestCase):
    def test_parameters_become_named_inputs(self):
        probe = {
            "forward_args": ["x"],
            "act_templates": [["n", "n", "n", "n"]],
            "act_nonneg": [True],
            "init_args": [],
            "init_kwargs": {"weights": {"$n": 1}},
            "param_names": ["gamma", "beta"],
            "buffer_names": [],
            "n_locator": [0, 3],
            "n_range": [32, 64],
        }
        task = build_task({**row(), "level": "L2", "signature": list(op_signature(LAYERNORM))}, probe, "train")
        self.assertEqual(task.signature, "(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor)")
        self.assertIn("{'weights': n}", task.reference_src)
        self.assertNotIn("get_inputs", task.reference_src + task.inputs_src)
        self.assertTrue(all(task.shapes.contains(v) for v in task.visible))
        reference = ast.parse(task.reference_src)
        self.assertIn("reference", {n.name for n in reference.body if isinstance(n, ast.FunctionDef)})
        ast.parse(task.inputs_src)


if __name__ == "__main__":
    unittest.main()
