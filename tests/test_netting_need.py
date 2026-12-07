"""Tests for the liquidity need function of 04_network_measures/08_netting_need.py.

Inputs: none (a three-wallet payment cycle built in memory).
Outputs: unittest results.
Usage: python -m unittest discover -s tests -v
"""
import importlib.util
import unittest
from pathlib import Path

import numpy as np

CODE_DIR            = Path(__file__).resolve().parents[1]
SCRIPT              = CODE_DIR / "04_network_measures" / "08_netting_need.py"
spec                = importlib.util.spec_from_file_location("netting_need_script", SCRIPT)
netting_need_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(netting_need_script)


class NettingNeedTest(unittest.TestCase):
    """Check the per-wallet liquidity need under batch settlement."""

    def setUp(self):
        """Build the cycle 0 -> 1 -> 2 -> 0 with a payment of 10 on each leg."""
        self.senders   = np.array([0, 1, 2])
        self.receivers = np.array([1, 2, 0])
        self.amounts   = np.array([10, 10, 10], dtype=np.int64)

    def test_need_end_of_day_netting(self):
        """A cycle settled in one batch needs nothing and the same cycle in separate seconds needs the first payment."""
        one_batch = netting_need_script.need(3, self.senders, self.receivers, self.amounts, np.array([0, 0, 0]))
        self.assertEqual(one_batch.sum(), 0)
        separate = netting_need_script.need(3, self.senders, self.receivers, self.amounts, np.array([0, 1, 2]))
        self.assertEqual(separate.sum(), 10)
        self.assertEqual(separate[0], 10)
        self.assertEqual(separate.dtype, np.int64)

    def test_need_of_empty_input_is_zeros(self):
        """No payments give a zero need for every node and no error."""
        empty  = np.array([], dtype=np.int64)
        result = netting_need_script.need(4, empty, empty, empty, empty)
        self.assertEqual(result.tolist(), [0, 0, 0, 0])
        self.assertEqual(result.dtype, np.int64)
        self.assertEqual(netting_need_script.need(0, empty, empty, empty, empty).tolist(), [])


if __name__ == "__main__":
    unittest.main()
