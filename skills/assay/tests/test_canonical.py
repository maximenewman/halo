import unittest

from assay.adapter import Adapter
from assay.adapters import get_adapter
from assay.canonical import diff, distance, lower

BASE = {
    "model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507",
    "learning_rate": 1.0e-04,
    "lora_target_modules": ["q_proj", "v_proj"],
    "use_peft": True,
    "num_train_epochs": 3.0,
}


def experiment(config, **kwargs):
    return get_adapter("halo").experiment(config, data_sha=kwargs.pop("data_sha", "data-a"), method="sft", **kwargs)


class CanonicalTest(unittest.TestCase):
    def test_spelling_order_and_bookkeeping_do_not_change_the_hash(self):
        variant = {
            "num_train_epochs": 3,
            "use_peft": True,
            "lora_target_modules": ["v_proj", "q_proj"],
            "learning_rate": "1e-4",  # what a YAML 1.1 loader makes of 1e-4
            "model_name_or_path": "Qwen/Qwen3-4B-Instruct-2507",
            "output_dir": "/scratch/elsewhere",
            "seed": 7,
            "logging_steps": 5,
            "report_to": None,
        }
        self.assertEqual(experiment(BASE).config_hash, experiment(variant).config_hash)

    def test_what_changes_the_run_changes_the_hash(self):
        base = experiment(BASE).config_hash
        self.assertNotEqual(base, experiment({**BASE, "learning_rate": 2e-4}).config_hash)
        self.assertNotEqual(base, experiment(BASE, data_sha="data-b").config_hash)
        self.assertNotEqual(base, experiment(BASE, eval_split_id="eval-v2").config_hash)

    def test_family_ignores_objective_settings(self):
        self.assertEqual(experiment(BASE).family_hash, experiment({**BASE, "learning_rate": 5e-6}).family_hash)
        self.assertNotEqual(experiment(BASE).family_hash, experiment(BASE, data_sha="data-b").family_hash)

    def test_defaults_left_implicit_hash_as_explicit(self):
        adapter = Adapter(name="t", base_model_key="model_name_or_path", defaults={"sft": {"warmup_steps": 0}})
        implicit = adapter.experiment(BASE, data_sha="d", method="sft")
        explicit = adapter.experiment({**BASE, "warmup_steps": 0}, data_sha="d", method="sft")
        self.assertEqual(implicit.config_hash, explicit.config_hash)

    def test_missing_base_model_raises(self):
        with self.assertRaises(ValueError):
            experiment({"learning_rate": 1e-4})

    def test_diff_and_weighted_distance(self):
        differences = diff(lower({"a": 1, "b": {"c": 2}}), lower({"a": 1, "b": {"c": 3}, "d": 4}))
        self.assertEqual([d.path for d in differences], ["b.c", "d"])
        self.assertEqual(distance(differences, {"b": 2.5}), 3.5)


if __name__ == "__main__":
    unittest.main()
