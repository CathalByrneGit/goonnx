import csv
from pathlib import Path
import unittest

from phase10 import summarize


class LocalityChecks(unittest.TestCase):
    def test_validate_pairs(self):
        path = Path(__file__).resolve().parents[1] / "benchmarks/phase10/locality.csv"
        with path.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r[4] for r in summarize(rows)], [3, 2])
        for bad in (rows[:-1], [rows[0]] + rows, [dict(rows[0], scan_ns=0)] + rows[1:]):
            with self.assertRaises(ValueError):
                list(summarize(bad))
