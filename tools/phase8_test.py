import unittest

from phase8 import summary


class Phase8Test(unittest.TestCase):
    def setUp(self):
        self.result = {"Plan": {"Tested": 2, "Choices": {"1": "panels"}},
                       "CalibrationNS": 1000, "Pairs": [
                           {"Seed": seed, "DefaultNS": base, "TunedNS": tuned}
                           for seed, base, tuned in [(50, 100, 80), (51, 1000, 950)]
                           for _ in range(10)]}

    def test_equal_seed_weight_and_slower_payback(self):
        row = summary("vision", "test", self.result)
        self.assertEqual(row[-3:], [-12.82, -12.82, 50])

    def test_no_payback_for_regression_or_empty_plan(self):
        self.result["Plan"]["Choices"] = {}
        self.assertEqual(summary("vision", "test", self.result)[-1], "")
        self.result["Plan"]["Choices"] = {"1": "panels"}
        for row in self.result["Pairs"][:10]:
            row["TunedNS"] = 101
        self.assertEqual(summary("vision", "test", self.result)[-1], "")

    def test_incomplete(self):
        self.result["Pairs"].pop()
        with self.assertRaises(ValueError):
            summary("vision", "test", self.result)
