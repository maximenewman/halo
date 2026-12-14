import unittest

from assay.stats import compare, mcnemar_exact, pool_seeds


class StatsTest(unittest.TestCase):
    def test_mcnemar_exact_matches_the_binomial_tail(self):
        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertAlmostEqual(mcnemar_exact(0, 5), 2 / 32)  # 0.0625: five-nil is not significant at 0.05
        self.assertAlmostEqual(mcnemar_exact(1, 9), 2 * 11 / 1024)
        self.assertEqual(mcnemar_exact(5, 5), 1.0)

    def test_concordant_items_carry_no_signal(self):
        # 293 items agree, 7 differ 5:2 -- the 300-row case: not separable however large n looks
        left = {f"a{i}": 1.0 for i in range(150)} | {f"b{i}": 0.0 for i in range(143)}
        right = dict(left)
        for i in range(5):
            left[f"d{i}"], right[f"d{i}"] = 1.0, 0.0
        for i in range(2):
            left[f"e{i}"], right[f"e{i}"] = 0.0, 1.0
        result = compare(left, right)
        self.assertEqual((result.n, result.left_only, result.right_only), (300, 5, 2))
        self.assertEqual(result.verdict, "indistinguishable")

    def test_a_lopsided_discordance_is_ranked(self):
        left = {str(i): 1.0 for i in range(20)}
        right = {str(i): 0.0 if i < 12 else 1.0 for i in range(20)}
        result = compare(left, right)
        self.assertEqual(result.verdict, "left better")
        self.assertEqual(result.left_only, 12)

    def test_seeds_pool_per_item_and_majority_decides(self):
        pooled = pool_seeds([{"x": True, "y": False}, {"x": True, "y": True}, {"x": False, "y": False}])
        self.assertAlmostEqual(pooled["x"], 2 / 3)
        self.assertAlmostEqual(pooled["y"], 1 / 3)

    def test_unpaired_arms_are_refused(self):
        with self.assertRaises(ValueError):
            compare({"a": 1.0}, {"b": 1.0})


if __name__ == "__main__":
    unittest.main()
