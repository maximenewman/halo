"""Tier-2 MoE decode tasks without a GPU: the embedded routing decodes to the recorded ids, the task builder rewires
the expert task's reference and inputs behind a router, and the model sees the timed baseline per call."""

import gzip
import json
import sys
import unittest
from pathlib import Path

from assay.kernel.moe_decode import build_moe_layer_task
from assay.kernel.records import model_view
from assay.kernel.routing import ROUTING_FILE, SOURCE_BATCH, routed_ids_source

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "agora" / "cluster"))

from moe_tasks import build_tasks  # noqa: E402


class RoutingTest(unittest.TestCase):
    def test_each_embedded_sample_decodes_to_the_recorded_top_k_ids(self):
        namespace: dict = {}
        exec(routed_ids_source(layer_stride=2), namespace)  # defines the constants; routed_ids needs torch only
        data = json.loads(gzip.decompress(ROUTING_FILE.read_bytes()))
        steps = data["batches"][SOURCE_BATCH]["topk_ids"]
        tokens, k, per_layer = namespace["ROUTE_TOKENS"], namespace["ROUTE_K"], namespace["ROUTE_STEPS"]
        width = tokens * k
        for sample in (0, 37, namespace["ROUTE_SAMPLES"] - 1):
            layer, step = divmod(sample, per_layer)
            chunk = namespace["ROUTES"][sample * width : (sample + 1) * width]
            decoded = [[int(c, 32) for c in chunk[j * k : (j + 1) * k]] for j in range(tokens)]
            self.assertEqual(decoded, steps[step][2 * layer])


class LayerTaskTest(unittest.TestCase):
    def setUp(self):
        expert = next(t for t in build_tasks() if t.task_id == "gptoss-moe-experts-mxfp4")
        self.task = build_moe_layer_task(expert)

    def test_the_router_sits_in_front_of_the_expert_reference_and_inputs(self):
        self.assertIn("def _expert_reference(", self.task.reference_src)
        self.assertEqual(self.task.reference_src.count("def reference("), 1)
        self.assertIn("def _expert_inputs(", self.task.inputs_src)
        self.assertEqual(self.task.inputs_src.count("def make_inputs("), 1)
        for source in (self.task.reference_src, self.task.inputs_src, self.task.baseline_src):
            compile(source, self.task.task_id, "exec")

    def test_the_task_asks_for_the_vllm_grader_graphed_timing_and_the_baselines_tolerance(self):
        self.assertEqual(self.task.extra["grader_image"], "vllm")
        self.assertTrue(self.task.extra["graphed"])
        self.assertTrue(self.task.extra["tolerance_from_baseline"])
        self.assertNotIn("topk_ids", self.task.notes)


class ModelViewTest(unittest.TestCase):
    def test_the_model_sees_the_timed_baseline_not_the_single_eager_call(self):
        shape = {"eager_ms": 1.34, "baseline_ms": 0.065, "candidate_ms": 0.94}
        record = {
            "status": "pass",
            "timing": {"speedup": 0.069, "lower": 0.068, "faster": False, "shapes": [shape]},
        }
        view = json.loads(model_view(record))
        self.assertEqual(view["timing"]["per_shape"][0]["baseline_ms"], 0.065)


if __name__ == "__main__":
    unittest.main()
