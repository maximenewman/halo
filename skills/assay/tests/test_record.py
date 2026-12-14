import tempfile
import unittest
from pathlib import Path

from assay.record import Metric, Record, load_record, save_record
from assay.verdict import Finding, Verdict, overall


def record(**overrides):
    fields = {
        "config_hash": "cfg-0123456789abcdef",
        "family_hash": "fam-0123456789abcdef",
        "seed": 1,
        "kind": "sft",
        "verdict": Verdict.CLEAN,
        "metrics": [Metric("f1", 0.8, n=100, split_id="eval", n_reached=100)],
        "config": {"base_model": "m"},
        "provenance": {"git_commit": "abc"},
    }
    fields.update(overrides)
    return Record(**fields)


class RecordTest(unittest.TestCase):
    def test_a_well_formed_record_holds_and_round_trips(self):
        original = record()
        self.assertEqual(original.problems(), [])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "r.json"
            save_record(original, path)
            self.assertEqual(load_record(path), original)

    def test_items_that_never_reached_the_model_forbid_clean(self):
        short = record(metrics=[Metric("f1", 0.6, n=63, split_id="eval", n_reached=49)])
        self.assertTrue(any("never reached the model" in p for p in short.problems()))
        self.assertEqual(record(metrics=short.metrics, verdict=Verdict.REVIEW).problems(), [])

    def test_rl_needs_a_shadow_metric_apart_from_the_primary(self):
        self.assertTrue(record(kind="rl").problems())
        shadow = Metric("f1", 0.7, n=100, split_id="eval")
        self.assertTrue(any("not also a primary" in p for p in record(kind="rl", shadow_metric=shadow).problems()))
        ok = record(kind="rl", shadow_metric=Metric("ifeval", 0.7, n=100, split_id="ifeval"))
        self.assertEqual(ok.problems(), [])

    def test_save_refuses_a_broken_record(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            save_record(record(metrics=[]), Path(directory) / "r.json")

    def test_incomplete_is_never_admissible(self):
        self.assertFalse(record(verdict=Verdict.INCOMPLETE).admissible)
        self.assertTrue(record(verdict=Verdict.REVIEW).admissible)

    def test_overall_is_the_most_severe(self):
        findings = [
            Finding("a", Verdict.REVIEW, ""),
            Finding("b", Verdict.INCOMPLETE, ""),
            Finding("c", Verdict.CLEAN, ""),
        ]
        self.assertEqual(overall(findings), Verdict.INCOMPLETE)
        self.assertEqual(overall([]), Verdict.CLEAN)


if __name__ == "__main__":
    unittest.main()
