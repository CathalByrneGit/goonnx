import json
from pathlib import Path
import unittest

from phase8_transfer_report import load_result, transfer


class TransferTests(unittest.TestCase):
    def read(self, name):
        folder = Path(__file__).resolve().parents[1] / "benchmarks/phase8/transfer"
        return json.loads((folder / f"{name}.json").read_text())

    def test_suppress_failed_or_inapplicable_policy(self):
        self.assertEqual(transfer(self.read("mobile"))[-2:], ["", ""])
        result = self.read("resnet")
        self.assertEqual(transfer(result)[0:2], [13, 0])
        result["Samples"][0]["Match"] = False
        self.assertEqual(transfer(result)[-2:], ["", ""])
        result["Samples"].pop()
        with self.assertRaises(ValueError):
            transfer(result)

    def test_queue_measurements(self):
        data = self.read("load1")
        self.assertGreater(load_result(data, 2)[4], 0)
        with self.assertRaises(ValueError):
            load_result(data, 16)
        data["Samples"][0]["Wait"] = data["Samples"][0]["Total"] + 1
        with self.assertRaises(ValueError):
            load_result(data, 2)
