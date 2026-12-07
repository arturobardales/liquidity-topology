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
    """The class99all shares come from the daily stats file of owner_apply."""

    def test_class_shares_sum_the_days_of_the_window(self):
        """Shares are summed over the days of the window, a day after it is left out."""
        lines = ["2020-01-01,100,10,1000.0,100.0",
                 "2020-01-02,100,20,1000.0,200.0",
                 "2026-07-19,200,80,3000.0,1500.0"]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "_stats.csv"
            path.write_text("\n".join(lines) + "\n")
            result = shares.class_shares(path)

        self.assertAlmostEqual(result["transfers"], (10 + 20) / (100 + 100))
        self.assertAlmostEqual(result["value"], (100 + 200) / (1000 + 1000))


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
