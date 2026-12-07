"""Tests for common/duck.connect settings and optional parameters."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import duck


def setting(con, name):
    """Return the current value of a DuckDB setting."""
    return con.execute("SELECT current_setting(?)", [name]).fetchone()[0]


class DuckTests(unittest.TestCase):
    def test_defaults_do_not_keep_insertion_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            con = duck.connect(tmp, "1GB", 2)
            self.assertFalse(setting(con, "preserve_insertion_order"))
            self.assertEqual(setting(con, "threads"), 2)

    def test_insertion_order_can_be_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            con = duck.connect(tmp, "1GB", 2, preserve_insertion_order=True)
            self.assertTrue(setting(con, "preserve_insertion_order"))

    def test_limits_are_optional(self):
        con = duck.connect(preserve_insertion_order=True)
        self.assertEqual(con.execute("SELECT 1").fetchone()[0], 1)
        self.assertTrue(setting(con, "preserve_insertion_order"))


if __name__ == "__main__":
    unittest.main()
