"""Tests for 05_estimation/04_time_filt_rd.py: one random stream per net and group.

Inputs: none (a synthetic window table).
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

SCRIPT    = Path(__file__).resolve().parents[1] / "05_estimation" / "04_time_filt_rd.py"
spec      = importlib.util.spec_from_file_location("time_filt_script", SCRIPT)
time_filt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(time_filt)


def synthetic_raw(nets, seed):
    """Return raw[(net, day, anchor, D)] with random windows for ordinary days and a few events."""
    candidates = (str(date(2021, 2, 1) + timedelta(days=i)) for i in range(100))
    pool       = [d for d in candidates if cal.is_ordinary_weekday(d)][:40]
    days       = pool + cal.GROUPS["rate_only"][:3] + cal.GROUPS["minutes"][:3]
    gen        = np.random.default_rng(seed)
    raw        = {}

    for net in nets:
        for day in days:
            for anchor in (11, 12, 13, 14, 15, 16):
                for window in time_filt.WINDOWS:
                    gross                           = 100 + gen.random()
                    raw[(net, day, anchor, window)] = (gross, gen.random() * 10, gen.random() * 50)

    return raw


class GroupStreamTest(unittest.TestCase):
    def test_group_rng_is_keyed_by_net_and_group(self):
        """The stream of a net and group is seeded from its key and differs between groups."""
        got  = time_filt.group_rng("rule", "rate_only")
        want = np.random.default_rng([0, zlib.crc32(b"rule|rate_only")])
        self.assertEqual(got.random(), want.random())
        self.assertNotEqual(time_filt.group_rng("rule", "minutes").random(),
                            time_filt.group_rng("rule", "rate_only").random())

    def test_net_result_does_not_depend_on_other_nets(self):
        """Estimating one net alone gives the same cells as estimating it after another net."""
        raw                 = synthetic_raw(["rule", "class99all"], 3)
        saved               = time_filt.N_PLACEBO
        time_filt.N_PLACEBO = 4

        try:
            with contextlib.redirect_stdout(io.StringIO()):
                both, alone = {}, {}
                time_filt.estimate_net(raw, "rule", both)
                time_filt.estimate_net(raw, "class99all", both)
                time_filt.estimate_net(raw, "class99all", alone)
        finally:
            time_filt.N_PLACEBO = saved

        self.assertTrue(alone)
        for cell, value in alone.items():
            self.assertEqual(both[cell], value)


if __name__ == "__main__":
    unittest.main()
