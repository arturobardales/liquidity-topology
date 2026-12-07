"""Tests for 03_owners_classifier/06_within_owner_shares.py and 06_exhibits/08_text_numbers.py.

Inputs: none (synthetic inputs in a temporary directory).
Outputs: unittest results.
Usage: python -m unittest discover -s tests -v
"""
import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(relative, name):
    """Import a script whose file name starts with a digit."""
    spec   = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


shares  = load("03_owners_classifier/06_within_owner_shares.py", "within_owner_shares_script")
numbers = load("06_exhibits/08_text_numbers.py", "text_numbers_script")


class StatsTest(unittest.TestCase):
    """The class99all stats file may repeat a day when a day was rerun."""

    def test_stats_dedup_keeps_last(self):
        """A repeated day keeps its last line and the shares use only that line."""
        lines = ["2020-01-01,100,10,1000.0,100.0",
                 "2020-01-02,100,20,1000.0,200.0",
                 "2020-01-01,200,80,3000.0,1500.0"]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "_stats.csv"
            path.write_text("\n".join(lines) + "\n")
            table  = shares.load_stats(path)
            result = shares.class_shares(path)

        self.assertEqual(list(table.day), ["2020-01-01", "2020-01-02"])
        self.assertEqual(int(table.rows.iloc[0]), 200)
        self.assertAlmostEqual(result["transfers"], (80 + 20) / (200 + 100))
        self.assertAlmostEqual(result["value"], (1500 + 200) / (3000 + 1000))


class FormatTest(unittest.TestCase):
    """The formatters write numbers the way the paper's text does."""

    def test_format_matches_paper(self):
        """Counts, values, shares and component sizes use the paper's wording."""
        self.assertEqual(numbers.billion(3_410_000_000), "3.41 billion")
        self.assertEqual(numbers.trillion(26.99e12), "26.99 trillion")
        self.assertEqual(numbers.percent(0.135), "13.5")
        self.assertEqual(numbers.million(10_400_000), "10.4 million")


class ColumnsTest(unittest.TestCase):
    """The output columns name the quoted string as the paper's text."""

    def test_columns(self):
        """text_numbers.csv has the columns key, value, paper_text, source, match."""
        self.assertEqual(numbers.COLUMNS, ["key", "value", "paper_text", "source", "match"])


if __name__ == "__main__":
    unittest.main()
