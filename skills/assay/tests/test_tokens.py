import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from assay import checks  # noqa: F401  (registers the checks)
from assay.analyzer import Context, analyze
from assay.spec import load_spec

from tests.fakes import FakeGenerationConfig, FakeHubTokenizer, FakeModelConfig

MARKER = "<|start|> assistant <|message|>"


class HubCountsTest(unittest.TestCase):
    """The label share is counted on the row as the run renders it, under Halo's completion mask."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        patches = [
            mock.patch("assay.tokens.AutoTokenizer", FakeHubTokenizer, create=True),
            mock.patch("assay.tokens.AutoConfig", FakeModelConfig, create=True),
            mock.patch("assay.tokens.GenerationConfig", FakeGenerationConfig, create=True),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def finding(self, rows, config):
        (self.dir / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        (self.dir / "config.json").write_text(json.dumps({"model_name_or_path": "m", **config}))
        spec = {"kind": "sft", "train": "train.jsonl", "config": "config.json", "tokenizer": "m", "max_length": 100}
        (self.dir / "spec.json").write_text(json.dumps(spec))
        report = analyze(Context(load_spec(self.dir / "spec.json")), {"corpus.label_fraction"})
        return report.findings[0]

    def test_the_configs_template_and_the_rows_tools_render(self):
        row = {
            "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
            "tools": [{"type": "function", "function": {"name": "fetch"}}],
        }
        config = {
            "chat_template": "custom",
            "force_chat_template": True,
            "assistant_message_template": MARKER,
            "tools_field": "tools",
        }
        finding = self.finding([row], config)
        # <s> + custom header 6 + tools line 5 + user turn 5 + assistant turn 5; the assistant turn trains.
        self.assertEqual(finding.measured["tokens"], 22, finding.to_json())
        self.assertEqual(finding.measured["label_fraction"], round(5 / 22, 4))

    def test_labels_follow_the_mask_on_the_single_rendering(self):
        row = {
            "messages": [
                {"role": "user", "content": "q1 q1"},
                {"role": "assistant", "content": "a1", "thinking": "t t t"},
                {"role": "user", "content": "q2"},
                {"role": "assistant", "content": "a b c", "thinking": "think2 think2"},
            ]
        }
        finding = self.finding([row], {"assistant_message_template": MARKER})
        # The template drops the first turn's thinking and closes it with <|end|>, no terminator, so only the last
        # turn trains: 10 of 1 + 6 + 5 + 5 + 10 tokens.
        self.assertEqual(finding.measured["tokens"], 27, finding.to_json())
        self.assertEqual(finding.measured["label_fraction"], round(10 / 27, 4))

    def test_completion_masking_without_a_marker_is_incomplete(self):
        row = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
        finding = self.finding([row], {})
        self.assertEqual(finding.verdict.label, "incomplete")
        self.assertIn("assistant_message_template", finding.message)


if __name__ == "__main__":
    unittest.main()
