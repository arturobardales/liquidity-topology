"""Tests for common/fomc_calendar.py: minutes dates, event groups and the weekday filter.

Inputs: data/fomc_text/fomc_crypto.csv when present, otherwise the CSV test is skipped.
Outputs: unittest results.
Usage: python -m unittest discover -s tests -v
"""
import csv
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config
from common import fomc_calendar as cal


class MinutesDatesTest(unittest.TestCase):
    def test_minutes_dates_match_csv(self):
        """Every minutes_released value in the CSV equals the hard-coded date."""
        path = config.raw("fomc_text/fomc_crypto.csv")
        if not path.exists():
            self.skipTest("fomc_crypto.csv not available")
        with open(path) as handle:
            rows = list(csv.DictReader(handle))
        released = {r["meeting"]: r["minutes_released"] for r in rows if r["minutes_released"]}
        self.assertEqual(cal.MINUTES_RELEASED, released)


class GroupsTest(unittest.TestCase):
    def test_groups(self):
        """The rate-only group is the FOMC days from 2021 without a QT announcement."""
        expected = [d for d in cal.FOMC if d >= "2021-01-01" and d not in cal.QT_ANN]
        self.assertEqual(len(cal.GROUPS["rate_only"]), len(expected))
        self.assertEqual(cal.GROUPS["rate_only"], sorted(expected))

    def test_minutes_group_follows_rate_only_meetings(self):
        """The minutes group is the release dates of the rate-only meetings, as in the paper."""
        expected = sorted(cal.MINUTES_RELEASED[m] for m in cal.GROUPS["rate_only"])
        self.assertEqual(cal.GROUPS["minutes"], expected)
        self.assertEqual(len(cal.GROUPS["minutes"]), len(cal.GROUPS["rate_only"]))

    def test_ordinary_weekday_excludes_events_and_weekends(self):
        """An FOMC day, a minutes day and a Saturday are not ordinary weekdays."""
        self.assertFalse(cal.is_ordinary_weekday("2021-01-27"))
        self.assertFalse(cal.is_ordinary_weekday(cal.GROUPS["minutes"][0]))
        self.assertFalse(cal.is_ordinary_weekday("2021-01-30"))
        self.assertFalse(cal.is_ordinary_weekday("2020-06-02"))
        self.assertTrue(cal.is_ordinary_weekday("2021-02-02"))


if __name__ == "__main__":
    unittest.main()
