"""Tests for 05_estimation/01_hourly_rd.py: independent random streams per cell.

Inputs: none (a synthetic pool of days and a tiny synthetic panel).
Outputs: unittest results.
Usage: python -m unittest discover -s tests -v
"""
import contextlib
import importlib.util
import io
import sys
import unittest
import zlib
from datetime import date, timedelta
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import fomc_calendar as cal

SCRIPT    = Path(__file__).resolve().parents[1] / "05_estimation" / "01_hourly_rd.py"
spec      = importlib.util.spec_from_file_location("hourly_rd_script", SCRIPT)
hourly_rd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hourly_rd)


class CellStreamTest(unittest.TestCase):
    def test_cell_rng_is_keyed_by_the_cell(self):
        """Each cell has its own stream seeded from its net, outcome, bandwidth and group."""
        got  = hourly_rd.cell_rng("rule", "circ_share", 2, "rate_only")
        want = np.random.default_rng([0, zlib.crc32(b"rule|circ_share|2|rate_only")])
        self.assertEqual(got.random(), want.random())
        other = hourly_rd.cell_rng("rule", "circ_share", 3, "rate_only")
        self.assertNotEqual(other.random(), hourly_rd.cell_rng("rule", "circ_share", 2, "rate_only").random())

    def test_draw_sets_have_requested_shape(self):
        """Each cell draws N_PLACEBO sets of distinct days."""
        pool = [f"d{i}" for i in range(30)]
        sets = hourly_rd.draw_placebo_sets(np.random.default_rng(1), pool, 4)
        self.assertEqual(len(sets), hourly_rd.N_PLACEBO)
        self.assertTrue(all(len(set(s)) == 4 for s in sets))


def synthetic_panel(n_pool, n_statements, n_minutes, seed):
    """Return (P, days, pool) with random outcomes for hours 8-19 on pool days and event days."""
    candidates = (str(date(2021, 2, 1) + timedelta(days=i)) for i in range(150))
    pool       = [d for d in candidates if cal.is_ordinary_weekday(d)][:n_pool]
    events     = cal.GROUPS["rate_only"][:n_statements] + cal.GROUPS["minutes"][:n_minutes]
    days       = sorted(set(pool) | set(events))
    gen        = np.random.default_rng(seed)
    panel      = {(d, h): {"circ_share": gen.normal(), "log_value": gen.normal()}
                  for d in days for h in range(8, 20)}
    return panel, days, pool


class IndependenceTest(unittest.TestCase):
    def run_with(self, panels, nets, names):
        """Run the given nets and outcomes on synthetic panels with 5 placebo sets per cell."""
        saved                  = (hourly_rd.cached_panel, hourly_rd.N_PLACEBO)
        hourly_rd.cached_panel = lambda net: panels[net]
        hourly_rd.N_PLACEBO    = 5

        try:
            with contextlib.redirect_stdout(io.StringIO()):
                return hourly_rd.run(nets, names, 1)
        finally:
            hourly_rd.cached_panel, hourly_rd.N_PLACEBO = saved

    def test_cell_result_does_not_depend_on_other_cells(self):
        """A subset run gives the same cells as the full run, so se and p are exact for any subset."""
        panels = {"net_a": synthetic_panel(60, 4, 3, 1), "net_b": synthetic_panel(50, 3, 2, 2)}
        full   = self.run_with(panels, ["net_a", "net_b"], ["circ_share", "log_value"])
        subset = self.run_with(panels, ["net_b"], ["log_value"])
        self.assertEqual(subset["net_b"]["log_value"], full["net_b"]["log_value"])
        self.assertEqual(subset["net_b"]["n_pool"], full["net_b"]["n_pool"])


if __name__ == "__main__":
    unittest.main()
