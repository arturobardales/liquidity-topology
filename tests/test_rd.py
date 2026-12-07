"""Tests for common/rd.py: the RD estimator recovers a known jump.

Inputs: none (a synthetic panel without noise).
Outputs: unittest results.
Usage: python -m unittest discover -s tests -v
"""
import sys
import unittest
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import rd


def synthetic_panel(n_days=40, jump=0.5, n_events=5):
    """Return (P, days, events) with a jump at 14:00 on the first n_events days."""
    start  = date(2021, 3, 1)
    days   = [(start + timedelta(days=i)).isoformat() for i in range(n_days)]
    events = days[:n_events]
    panel  = {}

    for day in days:
        for hour in range(8, 20):
            level              = jump if (day in events and hour >= 14) else 0.0
            panel[(day, hour)] = {"y": level}

    return panel, days, events


class RdTest(unittest.TestCase):
    def test_rd_recovers_known_jump(self):
        """With no noise tau equals the jump of 0.5 within 1e-8."""
        panel, days, events = synthetic_panel()
        design              = rd.RD(panel, "y", days, 3)
        self.assertAlmostEqual(design.tau(events), 0.5, delta=1e-8)

    def test_n_obs_counts_window_hours(self):
        """Bandwidth 3 uses six hours per day."""
        panel, days, _ = synthetic_panel()
        self.assertEqual(rd.RD(panel, "y", days, 3).n_obs, 6 * len(days))

    def test_outcomes_list_has_the_twelve_reported_names(self):
        """OUTCOMES holds the 12 outcomes the paper reports, in table order, without log_relay and log_absorb."""
        self.assertEqual(len(rd.OUTCOMES), 12)
        self.assertEqual(rd.OUTCOMES[0], "circ_share")
        self.assertEqual(rd.OUTCOMES[-1], "retained")
        self.assertNotIn("log_relay", rd.OUTCOMES)
        self.assertNotIn("log_absorb", rd.OUTCOMES)


if __name__ == "__main__":
    unittest.main()
