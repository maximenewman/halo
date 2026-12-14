import json
import tempfile
import unittest
from pathlib import Path

from assay import checks  # noqa: F401  (registers the checks)
from assay.analyzer import Context, analyze
from assay.analyzer import checks as registry
from assay.spec import load_spec
from assay.verdict import Verdict

from tests.fakes import WordCounter


def conversation(prompt, answer, **extra):
    return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}], **extra}


PAGE = " ".join(f"word{i}" for i in range(200))


class ChecksTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def spec(self, train, held, **fields):
        for name, rows in (("train.jsonl", train), ("eval.jsonl", held)):
            (self.dir / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
        data = {
            "kind": "sft",
            "train": "train.jsonl",
            "eval": "eval.jsonl",
            "entity_key": "url",
            "prediction": "0.85-0.95 f1",
            "expected_consequence": "label tokens trained",
            **fields,
        }
        (self.dir / "spec.json").write_text(json.dumps(data))
        return load_spec(self.dir / "spec.json")

    def run_check(self, spec, name):
        return analyze(Context(spec, token_counter=WordCounter()), {name}).findings

    def test_a_clean_corpus_passes_every_check(self):
        train = [conversation(f"page {i} about topic {i} " + "word " * 20, "{}", url=f"a/{i}") for i in range(5)]
        held = [{"prompt": " ".join(f"held{i}x{k}" for k in range(200)), "url": f"b/{i}"} for i in range(3)]
        report = analyze(Context(self.spec(train, held, max_length=100), token_counter=WordCounter()))
        self.assertEqual(report.verdict, Verdict.CLEAN, [f.to_json() for f in report.findings])

    def test_rows_that_end_without_an_answer_are_an_error(self):
        open_ended = {
            "messages": [
                {"role": "user", "content": "q"},
                {"role": "assistant", "content": "", "tool_calls": [{"name": "fetch"}]},
            ]
        }
        findings = self.run_check(self.spec([conversation("q", "a"), open_ended], []), "corpus.termination")
        self.assertEqual(findings[0].verdict, Verdict.ERROR)
        self.assertEqual(findings[0].locations, ["train row 1"])

    def test_rl_prompt_rows_do_not_block_on_termination(self):
        prompts = [{"prompt": [{"role": "user", "content": f"task {i}"}]} for i in range(3)]
        findings = self.run_check(self.spec(prompts, [], kind="rl", shadow_metric="f1"), "corpus.termination")
        self.assertFalse(any(f.verdict.blocks_launch for f in findings), [f.to_json() for f in findings])

    def test_a_multi_step_trajectory_ending_on_an_answer_is_clean(self):
        call = {"role": "assistant", "content": "", "tool_calls": [{"name": "fetch"}]}
        steps = [m for _ in range(8) for m in (call, {"role": "tool", "content": "page"})]
        row = {"messages": [{"role": "user", "content": "q"}, *steps, {"role": "assistant", "content": "done"}]}
        findings = self.run_check(self.spec([row] * 3, []), "corpus.termination")
        self.assertEqual([f.verdict for f in findings], [Verdict.CLEAN], [f.to_json() for f in findings])

    def test_label_fraction_is_exact_and_low_fractions_ask_for_review(self):
        # user: 98 words + 2 = 100 tokens; assistant: 3 words + 2 = 5 tokens -> 5/105
        row = conversation("w " * 98, "a b c")
        finding = self.run_check(self.spec([row], []), "corpus.label_fraction")[0]
        self.assertEqual(finding.measured["label_fraction"], round(5 / 105, 4))
        self.assertEqual(finding.verdict, Verdict.REVIEW)

    def test_a_slice_under_the_floor_is_named_even_when_the_aggregate_passes(self):
        rows = [conversation("w " * 8, "a b c d e f g h", site="short") for _ in range(3)]
        rows.append(conversation("w " * 200, "a", site="long"))
        findings = self.run_check(self.spec(rows, [], slice_key="site"), "corpus.label_fraction")
        self.assertEqual(findings[0].verdict, Verdict.CLEAN)
        self.assertEqual(findings[1].verdict, Verdict.REVIEW)
        self.assertEqual(findings[1].locations, ["slice long"])
        self.assertEqual(findings[1].measured["by_slice"]["long"], round(3 / 205, 4))

    def test_a_report_is_keyed_by_the_data_it_read(self):
        spec = self.spec([conversation("q", "a")], [{"prompt": "z"}])
        first = analyze(Context(spec, token_counter=WordCounter()), {"objective.prediction"})
        self.assertTrue(first.data_sha.startswith("data-"))
        changed = self.spec([conversation("q", "b")], [{"prompt": "z"}])
        second = analyze(Context(changed, token_counter=WordCounter()), {"objective.prediction"})
        self.assertNotEqual(first.data_sha, second.data_sha)

    def test_without_a_tokenizer_token_checks_are_incomplete_not_estimated(self):
        spec = self.spec([conversation("q", "a")], [], max_length=10)
        for name in ("corpus.label_fraction", "corpus.truncation"):
            finding = analyze(Context(spec), {name}).findings[0]
            self.assertEqual(finding.verdict, Verdict.INCOMPLETE, name)
            self.assertIn("names no tokenizer", finding.message)

    def test_a_cut_that_reaches_the_answer_is_an_error(self):
        rows = [conversation("w " * 8, "a"), conversation("w " * 30, "a b")]
        finding = self.run_check(self.spec(rows, [], max_length=20), "corpus.truncation")[0]
        self.assertEqual(finding.verdict, Verdict.ERROR)
        self.assertEqual(finding.measured["rows_over"], 1)
        self.assertEqual(finding.measured["answers_lost_whole"], 1)

    def test_a_shared_entity_is_an_error_and_a_missing_key_is_incomplete(self):
        train = [conversation("x", "y", url="a/1")]
        shared = self.run_check(self.spec(train, [{"prompt": "z", "url": "a/1"}]), "split.entity")[0]
        self.assertEqual(shared.verdict, Verdict.ERROR)
        missing = self.run_check(self.spec([conversation("x", "y")], [{"prompt": "z", "url": "b"}]), "split.entity")[0]
        self.assertEqual(missing.verdict, Verdict.INCOMPLETE)

    def test_an_eval_page_held_inside_a_training_page_is_caught(self):
        train = [conversation(PAGE + " and a long appendix of further unrelated material " * 4, "{}")]
        held = [{"prompt": PAGE}]
        finding = self.run_check(self.spec(train, held), "split.overlap")[0]
        self.assertEqual(finding.verdict, Verdict.ERROR)
        self.assertEqual(finding.measured["near"], 1)

    def test_rl_without_a_shadow_metric_blocks_the_launch(self):
        report = analyze(
            Context(self.spec([], [], kind="rl"), token_counter=WordCounter()), {"objective.shadow_metric"}
        )
        self.assertTrue(report.verdict.blocks_launch)

    def test_a_check_that_raises_becomes_an_error_finding(self):
        registry["test.broken"] = lambda context: 1 / 0
        try:
            report = analyze(Context(self.spec([], [])), {"test.broken"})
        finally:
            del registry["test.broken"]
        self.assertEqual(report.verdict, Verdict.ERROR)
        self.assertIn("ZeroDivisionError", report.findings[0].message)


if __name__ == "__main__":
    unittest.main()
