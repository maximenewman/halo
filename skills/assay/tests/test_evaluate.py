import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from assay.adapters.vllm import get_family
from assay.canonical import Experiment
from assay.evaluate import Response, evaluate, judge, load_task, parse_seeds, select_items
from assay.provenance import git_provenance
from assay.verdict import Verdict

TASK = """
NAME = "echo"
PRIMARY_METRIC = "accuracy"

def items():
    return [{"id": str(i), "messages": [], "slice": "a" if i < 6 else "b", "gold": str(i)} for i in range(8)]

def score(item, answer):
    return {"parsed": answer.isdigit(), "correct": answer == item["gold"]}

def summarize(scores):
    return {"accuracy": sum(s["correct"] for s in scores) / len(scores)}
"""


def experiment():
    return Experiment(base_model="m", data_sha="data-x", config={"kind": "eval"}, eval_split_id="echo")


class EvaluateTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        path = Path(self.tmp.name) / "echo.py"
        path.write_text(TASK)
        self.task = load_task(path)

    def tearDown(self):
        self.tmp.cleanup()

    def run_eval(self, responses):
        return evaluate(
            self.task,
            self.task.items(),
            responses,
            experiment=experiment(),
            seed=0,
            provenance={"git_commit": "abc"},
            cost={},
        )

    def test_a_small_sample_covers_every_slice(self):
        chosen = select_items(self.task.items(), 2, seed=0)
        self.assertEqual(Counter(item["slice"] for item in chosen), {"a": 1, "b": 1})
        self.assertEqual(select_items(self.task.items(), 2, seed=0), chosen)

    def test_clean_when_every_item_reaches_parses_and_finishes(self):
        responses = [Response(str(i), content=str(i), finish_reason="stop") for i in range(8)]
        record = self.run_eval(responses).record
        self.assertEqual(record.verdict, Verdict.CLEAN)
        self.assertEqual(record.metrics[0].name, "accuracy")
        self.assertEqual(record.metrics[0].value, 1.0)
        self.assertEqual(record.diagnostics["by_slice"]["b"]["n"], 2)
        self.assertEqual(record.problems(), [])

    def test_nothing_parsed_is_incomplete_not_a_zero_score(self):
        responses = [Response(str(i), content="analysis... final " + str(i), finish_reason="stop") for i in range(8)]
        self.assertEqual(self.run_eval(responses).record.verdict, Verdict.INCOMPLETE)

    def test_missing_answers_and_length_cuts_ask_for_review(self):
        responses = [Response(str(i), content=str(i), finish_reason="length" if i < 2 else "stop") for i in range(7)]
        record = self.run_eval(responses).record
        self.assertEqual(record.verdict, Verdict.REVIEW)
        self.assertEqual(record.metrics[0].n_reached, 7)
        self.assertEqual(len(record.diagnostics["reasons"]), 2)
        self.assertEqual(record.problems(), [])

    def test_items_that_never_reached_the_model_count_as_failures(self):
        responses = [Response(str(i), content=str(i), finish_reason="stop") for i in range(4)]
        responses += [Response(str(i), error="HTTPError: HTTP Error 400: prompt too long") for i in range(4, 8)]
        record = self.run_eval(responses).record
        self.assertEqual(record.metrics[0].value, 0.5)
        self.assertEqual((record.metrics[0].n, record.metrics[0].n_reached), (8, 4))
        self.assertEqual(record.diagnostics["by_slice"]["b"], {"n": 2, "n_reached": 0, "accuracy": 0.0})

    def test_a_run_from_a_dirty_checkout_is_never_clean(self):
        responses = [Response(str(i), content=str(i), finish_reason="stop") for i in range(8)]
        record = evaluate(
            self.task,
            self.task.items(),
            responses,
            experiment=experiment(),
            seed=0,
            provenance={"git_commit": "abc", "git_dirty": True},
            cost={},
        ).record
        self.assertEqual(record.verdict, Verdict.REVIEW)
        self.assertEqual(record.problems(), [])
        record.verdict = Verdict.CLEAN
        self.assertTrue(any("git_dirty" in p for p in record.problems()))

    def test_provenance_flags_changes_the_commit_does_not_hold(self):
        repo = Path(self.tmp.name) / "repo"
        own = repo / "skills" / "assay"
        own.mkdir(parents=True)
        for args in (["init", "-q"], ["config", "user.email", "t@example.invalid"], ["config", "user.name", "t"]):
            subprocess.run(["git", "-C", str(repo), *args], check=True)
        (own / "runner.py").write_text("x = 1\n")
        subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
        subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "c"], check=True)
        self.assertFalse(git_provenance(repo, own)["git_dirty"])
        (repo / "notes.txt").write_text("untracked outside the harness\n")
        self.assertFalse(git_provenance(repo, own)["git_dirty"])
        (own / "task.py").write_text("y = 2\n")
        self.assertEqual(git_provenance(repo, own)["dirty_paths"], ["skills/assay/task.py"])
        (own / "task.py").unlink()
        (own / "runner.py").write_text("x = 2\n")
        self.assertEqual(git_provenance(repo, own)["dirty_paths"], ["skills/assay/runner.py"])

    def test_no_item_reaching_the_model_is_an_error(self):
        self.assertEqual(judge(4, 0, 0, 0)[0], Verdict.ERROR)

    def test_gemma4_serves_with_halos_parser_and_effort_template(self):
        family = get_family("gemma4")
        self.assertIn("/jinja-templates/gemma4/gemma4-reasoning-effort.jinja", family.server_args)
        self.assertEqual(family.server_args[family.server_args.index("--reasoning-parser") + 1], "gemma4")
        self.assertEqual(family.template_kwargs("off"), {"enable_thinking": False})
        self.assertEqual(family.template_kwargs("low"), {"enable_thinking": True, "reasoning_effort": "low"})

    def test_several_seeds_under_greedy_decoding_are_refused(self):
        with self.assertRaises(ValueError):
            parse_seeds("0,1,2", 0.0)
        self.assertEqual(parse_seeds("0,1,2", 0.6), [0, 1, 2])
        self.assertEqual(parse_seeds("0", 0.0), [0])

    def test_family_reasoning_levels(self):
        self.assertEqual(get_family("nemotron-h").template_kwargs("off"), {"enable_thinking": False})
        self.assertEqual(get_family("gpt-oss").template_kwargs("low"), {"reasoning_effort": "low"})
        with self.assertRaises(ValueError):
            get_family("gpt-oss").template_kwargs("off")


if __name__ == "__main__":
    unittest.main()
