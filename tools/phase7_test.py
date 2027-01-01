import unittest

import numpy as np

from phase7 import FAMILIES, summarize


class Phase7Checks(unittest.TestCase):
    def setUp(self):
        self.hashes = {m: m for family in FAMILIES.values() for m in family}
        self.rows = []
        for m in self.hashes:
            for i in range(6):
                order = ["baseline", "go"]
                item = dict(version="go", kernel="test", ns=[100]*12, check="reference")
                go = dict(item, ns=[25 if m == "mobile" else 100]*12, check="pass")
                self.rows.append(dict(model=m, sha256=m, reference="baseline", baseline=item,
                                      go=go, order=order[::-1] if i % 2 else order,
                                      round=i, cpus=[0], seed=42))

    def test_equal_model_weights(self):
        results = summarize(self.rows, self.hashes)
        np.testing.assert_allclose(results[0][1:], [0.5]*4)
        np.testing.assert_allclose(results[-1][1:], [1.0]*4)

    def test_model_breakdown(self):
        results = summarize(self.rows, self.hashes, by_model=True)
        self.assertEqual([r[0] for r in results], list(self.hashes))
        np.testing.assert_allclose(results[0][1:], [0.25]*4)
        np.testing.assert_allclose(results[1][1:], [1.0]*4)
        with self.assertRaises(ValueError):
            summarize(self.rows[6:], self.hashes, by_model=True)
        ocr = [r for r in self.rows if r["model"] in ("rec", "det")]
        self.assertEqual([r[0] for r in summarize(ocr, self.hashes, ocr_only=True, by_model=True)],
                         ["rec", "det"])

    def test_reject_incomplete_or_duplicate_pairs(self):
        for rows in (self.rows[:-1], self.rows[:-1] + [self.rows[-2]]):
            with self.assertRaises(ValueError):
                summarize(rows, self.hashes)

    def test_reject_mismatch(self):
        self.rows[0]["go"]["check"] = "mismatch"
        with self.assertRaises(ValueError):
            summarize(self.rows, self.hashes)

    def test_reject_different_toolchains(self):
        self.rows[0]["go"]["version"] = "different"
        with self.assertRaises(ValueError):
            summarize(self.rows, self.hashes)

    def test_single_model(self):
        rows = [r for r in self.rows if r["model"] == "resnet"]
        results = summarize(rows, self.hashes, single_model="resnet")
        self.assertEqual(results[0][0], "resnet")
        np.testing.assert_allclose(results[0][1:], [1.0]*4)
        for bad in (self.rows, rows[:-1], rows[:-1]+[rows[-2]]):
            with self.assertRaises(ValueError):
                summarize(bad, self.hashes, single_model="resnet")
        with self.assertRaises(ValueError):
            summarize(rows, self.hashes, single_model="resnet", ocr_only=True)
        with self.assertRaises(ValueError):
            summarize(rows, self.hashes, single_model="unknown")

    def test_isolate_followup(self):
        mini = [r for r in self.rows if r["model"] == "minilm"]
        self.assertEqual(len(summarize(mini, self.hashes, minilm_only=True)), 1)
        with self.assertRaises(ValueError):
            summarize(mini, self.hashes)
        with self.assertRaises(ValueError):
            summarize(self.rows, self.hashes, minilm_only=True)

    def test_reject_invalid_samples(self):
        self.rows[0]["go"]["ns"] = [float("nan")]*12
        with self.assertRaises(ValueError):
            summarize(self.rows, self.hashes)

    def test_lengths_are_separate(self):
        mini = [r for r in self.rows if r["model"] == "minilm"]
        mini[0]["minilm_length"] = 256
        with self.assertRaises(ValueError):
            summarize(mini, self.hashes, minilm_only=True)
        for row in mini:
            row["minilm_length"] = 256
        with self.assertRaises(ValueError):
            summarize(self.rows, self.hashes)
        self.assertEqual(len(summarize(mini, self.hashes, minilm_only=True)), 1)

    def test_isolated_ocr_requires_both_models(self):
        rows = [r for r in self.rows if r["model"] in ("rec", "det")]
        result = summarize(rows, self.hashes, ocr_only=True)
        self.assertEqual([x[0] for x in result], ["ocr"])
        for bad in (self.rows, rows[:-1], [r for r in rows if r["model"] == "rec"]):
            with self.assertRaises(ValueError):
                summarize(bad, self.hashes, ocr_only=True)
        with self.assertRaises(ValueError):
            summarize(rows, self.hashes)
