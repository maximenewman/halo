import json
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

from assay.adapters import get_adapter
from assay.record import Metric, Record, record_path
from assay.registry import lookup, problems, read_entries
from assay.verdict import Verdict

CONFIG = {"model_name_or_path": "m", "learning_rate": 1e-4, "use_peft": True}


def git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def experiment(config):
    return get_adapter("halo").experiment(config, data_sha="data-a", method="sft")


class RegistryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        git(self.repo, "init", "-q", "-b", "work")
        git(self.repo, "config", "user.email", "t@example.invalid")
        git(self.repo, "config", "user.name", "t")
        git(self.repo, "commit", "-q", "--allow-empty", "-m", "root")

    def tearDown(self):
        self.tmp.cleanup()

    def commit_result(self, config, seed, f1=0.8, record_hash=None, verdict=Verdict.CLEAN):
        exp = experiment(config)
        rec = Record(
            config_hash=record_hash or exp.config_hash,
            family_hash=exp.family_hash,
            seed=seed,
            kind="sft",
            verdict=verdict,
            metrics=[Metric("f1", f1, n=10, split_id="eval", n_reached=10)],
            config=exp.canonical(),
            provenance={"git_commit": "abc"},
        )
        path = self.repo / record_path(rec)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec.to_json()))
        git(self.repo, "add", "-A")
        message = (
            f"result seed {seed}\n\nContribution: result\nConfig-Hash: {exp.config_hash}\n"
            f"Recipe-Family: {exp.family_hash}\nSeed: {seed}\nAssay-Record: {record_path(rec)}\nAgent: t/claude-1"
        )
        git(self.repo, "commit", "-q", "-m", message)

    def claim(self, config, seed=None):
        exp = experiment(config)
        message = f"claim\n\nContribution: wip\nConfig-Hash: {exp.config_hash}\nRecipe-Family: {exp.family_hash}"
        if seed is not None:
            message += f"\nSeed: {seed}"
        git(self.repo, "commit", "-q", "--allow-empty", "-m", message)

    def test_status_follows_the_history(self):
        self.assertEqual(lookup(experiment(CONFIG), 1, read_entries(self.repo)).status, "new")
        self.claim(CONFIG)
        self.assertEqual(lookup(experiment(CONFIG), 1, read_entries(self.repo)).status, "in-flight")
        self.commit_result(CONFIG, seed=1)
        entries = read_entries(self.repo)
        self.assertEqual(lookup(experiment(CONFIG), 1, entries).status, "duplicate")
        self.assertEqual(lookup(experiment(CONFIG), 2, entries).status, "replication")

    def test_an_incomplete_result_vouches_for_nothing(self):
        self.commit_result(CONFIG, seed=1, verdict=Verdict.INCOMPLETE)
        self.assertEqual(lookup(experiment(CONFIG), 1, read_entries(self.repo)).status, "new")

    def test_a_claim_on_one_seed_leaves_other_seeds_free(self):
        self.claim(CONFIG, seed=1)
        entries = read_entries(self.repo)
        self.assertEqual(lookup(experiment(CONFIG), 1, entries).status, "in-flight")
        self.assertEqual(lookup(experiment(CONFIG), 2, entries).status, "new")

    def test_a_stale_claim_no_longer_blocks(self):
        self.claim(CONFIG)
        later = time.time() + 30 * 86400
        self.assertEqual(lookup(experiment(CONFIG), 1, read_entries(self.repo), now=later).status, "new")

    def test_neighbours_in_the_family_are_ranked_by_distance(self):
        self.commit_result({**CONFIG, "learning_rate": 2e-4}, seed=1)
        self.commit_result({**CONFIG, "learning_rate": 2e-4, "lora_r": 8, "warmup_steps": 3}, seed=1)
        found = lookup(experiment(CONFIG), 1, read_entries(self.repo))
        self.assertEqual(found.status, "new")
        self.assertEqual([n.distance for n in found.neighbours], [1.0, 3.0])
        self.assertEqual(found.neighbours[0].differences[0].path, "config.learning_rate")

    def test_check_flags_a_record_that_names_another_hash(self):
        self.commit_result(CONFIG, seed=1, record_hash="cfg-ffffffffffffffff")
        self.assertTrue(any("the trailer says" in p for p in problems(read_entries(self.repo))))


if __name__ == "__main__":
    unittest.main()
