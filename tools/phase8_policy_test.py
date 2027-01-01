import csv
import json
from pathlib import Path
import unittest

from phase8_policy import summarize


class PolicyReportTests(unittest.TestCase):
    directory = Path(__file__).resolve().parents[1] / "benchmarks/phase8/policies"

    def test_published_results(self):
        for name in ("fixed", "reverse", "load"):
            rows = json.loads((self.directory / f"{name}.json").read_text())
            got = list(summarize(rows, name == "load", name == "reverse"))
            with (self.directory / f"{name}.csv").open() as f:
                expected = list(csv.reader(f))
            self.assertEqual(expected, [list(map(str, row)) for row in got])
            with self.assertRaises(ValueError):
                list(summarize(rows[:-1], name == "load", name == "reverse"))

    def test_reject_invalid_load_run(self):
        rows = json.loads((self.directory / "load.json").read_text())
        rows[0], rows[1] = rows[1], rows[0]
        with self.assertRaises(ValueError):
            list(summarize(rows, True))
        rows[0], rows[1] = rows[1], rows[0]
        rows[0]["Samples"][0] = 0
        with self.assertRaises(ValueError):
            list(summarize(rows, True))
