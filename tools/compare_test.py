"""Small validation tests for the benchmark harness."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from compare import compare_outputs, inputs


class OutputChecks(unittest.TestCase):
    def test_minilm_lengths(self):
        for length in (2, 16, 64, 128, 256, 512):
            ids, mask, segments = inputs(None, "minilm", minilm_length=length)
            for x in (ids, mask, segments):
                self.assertEqual(x.shape, (1, length))
                self.assertEqual(x.dtype, np.int64)
            self.assertEqual((ids[0, 0], ids[0, -1]), (101, 102))
            self.assertTrue((mask == 1).all() and (segments == 0).all())
        for length in (1, 513):
            with self.assertRaises(ValueError):
                inputs(None, "minilm", minilm_length=length)
        np.testing.assert_array_equal(inputs(None, "minilm")[0],
                                      inputs(None, "minilm", minilm_length=64)[0])

    def test_require_every_output(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            self.assertEqual(compare_outputs(path, "go")[0], "no reference")
            for name in ("ort0", "go0", "ort1"):
                np.save(path / name, np.array([3], dtype=np.int32))
            self.assertEqual(compare_outputs(path, "go")[0], "output count")
            np.save(path / "go1", np.array([4], dtype=np.int64))
            self.assertEqual(compare_outputs(path, "go"), ("mismatch", 1.))
            np.save(path / "go1", np.array([3], dtype=np.int64))
            self.assertEqual(compare_outputs(path, "go"), ("pass", 0.))

    def test_shapes_and_nonfinite(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            np.save(path / "ort0", np.zeros(2))
            for value, expected in ((np.zeros((1, 2)), "shape mismatch"),
                                    ([np.nan, 0], "nonfinite"),
                                    ([1e-6, 0], "pass"), ([1e-2, 0], "mismatch")):
                np.save(path / "go0", value)
                self.assertEqual(compare_outputs(path, "go")[0], expected)


if __name__ == "__main__":
    unittest.main()
