"""Tests for 04_network_measures/09_five_minute_sample.py.

Inputs: none (five-minute bins built in memory).
Outputs: unittest results.
Usage: python -m unittest discover -s tests -v
"""
import importlib.util
import unittest
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

CODE_DIR = Path(__file__).resolve().parents[1]
SCRIPT   = CODE_DIR / "04_network_measures" / "09_five_minute_sample.py"
spec     = importlib.util.spec_from_file_location("five_minute_sample_script", SCRIPT)
sample   = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sample)

NEW_YORK = ZoneInfo("America/New_York")


def stamp(day, hour, minute):
    """Return the unix second of a New York wall-clock time on 2024-03-<day>."""
    return int(datetime(2024, 3, day, hour, minute, tzinfo=NEW_YORK).timestamp())


class SampleTest(unittest.TestCase):
    """A bin counts when the same bin one day and one week earlier exist."""

    def test_counts_bins_with_both_lags(self):
        """Only bins with a day lag and a week lag count, and their days are counted once."""
        starts = [stamp(day, 12, 0) for day in range(1, 10)] + [stamp(1, 12, 5), stamp(9, 12, 5), stamp(9, 12, 10)]
        # 12:00 exists on days 1 to 9, so days 8 and 9 have both lags.
        # 12:05 exists on days 1 and 9 only, so it has no day lag.
        self.assertEqual(sample.count_sample(starts), (2, 2))

    def test_bins_are_new_york_wall_clock(self):
        """Lags follow the New York clock across the daylight-saving change of 2024-03-10."""
        starts = [stamp(day, 12, 0) for day in range(3, 12)]
        self.assertEqual(sample.count_sample(starts), (2, 2))

    def test_empty_input(self):
        """No bins give no observations and no days."""
        self.assertEqual(sample.count_sample([]), (0, 0))


if __name__ == "__main__":
    unittest.main()
