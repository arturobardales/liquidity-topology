"""Tests for 05_estimation/06_time_filtration_typical.py: the typical curve medians.

Inputs: none (a synthetic time_filtration.csv in a temporary directory).
Outputs: unittest results.
Usage: python -m unittest discover -s tests -v
"""
import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "05_estimation" / "06_time_filtration_typical.py"
spec           = importlib.util.spec_from_file_location("typical_script", SCRIPT)
typical_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(typical_script)

WINDOWS    = [5, 15, 30, 60, 120, 240]
PLAIN_DAYS = ["2021-02-01", "2021-02-02", "2021-02-03"]
FOMC_DAY   = "2021-03-17"


def write_table(path, rows):
    """Write rows of (day, net, anchor, D, gross, b1, circ, lp_failed) as time_filtration.csv."""
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["day", "net", "anchor", "D", "gross", "b1", "circ", "lp_failed"])
        writer.writerows(rows)


class TypicalCurveTest(unittest.TestCase):
    def test_typical_curve_medians(self):
        """Three plain days give the hand-computed medians and a closed share of 1 at D=240."""
        rows = []

        for i, day in enumerate(PLAIN_DAYS):
            for window in WINDOWS:
                rows.append((day, "rule", 12, window, 100.0, 10 * (i + 1), 20.0 * (i + 1) * window / 240, 0))

        rows.append((FOMC_DAY, "rule", 12, 240, 100.0, 999, 99.0, 0))
        rows.append((PLAIN_DAYS[0], "rule", 14, 240, 100.0, 999, 99.0, 0))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "time_filtration.csv"
            write_table(path, rows)
            curve = typical_script.typical_curve(path)

        at_240 = curve["rule"][240]
        self.assertEqual(at_240["closed"], 1.0)
        self.assertEqual(set(at_240), {"share", "closed"})
        self.assertAlmostEqual(at_240["share"], 0.4)
        at_60 = curve["rule"][60]
        self.assertAlmostEqual(at_60["share"], 0.1)
        self.assertAlmostEqual(at_60["closed"], 0.25)
        self.assertEqual(curve["class99all"], {})

    def test_failed_and_empty_windows_are_dropped(self):
        """A window with a failed linear program or zero gross flow does not enter the median."""
        rows = []

        # Plain-day shares 0.1, 0.2 and 0.3, so any extra window moves the median off 0.2.
        for i, day in enumerate(PLAIN_DAYS):
            for window in WINDOWS:
                rows.append((day, "rule", 12, window, 100.0, 10.0, 10.0 * (i + 1), 0))

        rows.append(("2021-02-04", "rule", 12, 60, 100.0, 10.0, 99.0, 1))
        rows.append(("2021-02-05", "rule", 12, 60, 0.0, 10.0, 99.0, 0))

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "time_filtration.csv"
            write_table(path, rows)
            curve = typical_script.typical_curve(path)

        self.assertAlmostEqual(curve["rule"][60]["share"], 0.2)


if __name__ == "__main__":
    unittest.main()
