import unittest

from ocr_profile import summarize


class ProfileChecks(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(wall_ns=i*1000000, cpu_ns=(i-1)*1000000,
                          ops_ns={"Conv": 1200000, "Add": 300000}, gc_cycles=int(i == 41))
                     for i in range(41, 1, -1)]

    def test_select_by_wall_and_account_for_costs(self):
        middle, tail = summarize(self.rows)
        self.assertEqual(middle[:3], ["middle", 8, 21.5])
        self.assertEqual(tail, ["tail", 2, 40.5, 39.5, 1.0, 1.2, 0.3, 39.0, 1])

    def test_reject_short_or_inconsistent_trace(self):
        with self.assertRaises(ValueError):
            list(summarize(self.rows[:39]))
        self.rows[0]["wall_ns"] = 1
        with self.assertRaises(ValueError):
            list(summarize(self.rows))
