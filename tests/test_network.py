"""Tests for common/network.py and the retention step of 04_network_measures/05_hourly_retention.py.

Inputs: none (tiny synthetic graphs and flows).
Outputs: unittest results.
Usage: python -m unittest discover -s tests -v
"""
import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from common import network

RETENTION_SCRIPT = CODE_DIR / "04_network_measures" / "05_hourly_retention.py"
spec             = importlib.util.spec_from_file_location("retention_script", RETENTION_SCRIPT)
retention_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(retention_script)


class NetworkTest(unittest.TestCase):
    """Check the strongly connected component and circulation helpers."""

    def test_max_circ_triangle(self):
        """A 3-cycle with capacities 5, 3 and 4 carries a circulation of 3 on each edge."""
        x                   = np.array([0, 1, 2])
        y                   = np.array([1, 2, 0])
        w                   = np.array([5.0, 3.0, 4.0])
        keep                = np.arange(3)
        inside, labels, _   = network.scc_edges(x, y, 3, keep)
        total, flow, failed = network.max_circ(x, y, w, keep[inside], labels)
        self.assertEqual(failed, 0)
        self.assertAlmostEqual(flow.sum(), 9.0, places=6)
        self.assertAlmostEqual(total, 9.0, places=6)
        self.assertTrue(np.allclose(flow, 3.0))

    def test_scc_b1(self):
        """Two disjoint 2-cycles give directed Betti number 2."""
        x             = np.array([0, 1, 2, 3])
        y             = np.array([1, 0, 3, 2])
        inside, _, b1 = network.scc_edges(x, y, 4, np.arange(4))
        self.assertEqual(b1, 2)
        self.assertEqual(len(inside), 4)


class RetentionTest(unittest.TestCase):
    """Check the retained share of absorbed value."""

    def test_retained(self):
        """Node 1 absorbs 10 and pays out a net 3 next hour, node 2 absorbs 5 and pays nothing."""
        scale = 1e6
        now = retention_script.net_flow(np.array([0, 0]), np.array([1, 2]), np.array([10 * scale, 5 * scale]))
        later = retention_script.net_flow(np.array([1, 3]), np.array([3, 1]), np.array([4 * scale, 1 * scale]))
        share = retention_script.retained(now, later)
        self.assertAlmostEqual(share, 1 - 3.0 / 15.0, places=9)

    def test_retained_unobserved_next_hour(self):
        """Without the next hour the share is NaN."""
        now = retention_script.net_flow(np.array([0]), np.array([1]), np.array([1e6]))
        self.assertTrue(np.isnan(retention_script.retained(now, None)))


if __name__ == "__main__":
    unittest.main()
