"""Tests for common/latex.py: stars, est, se and write_table.

Inputs: none (synthetic values and a temporary directory).
Outputs: unittest results.
Usage: python -m unittest discover -s tests -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import latex


class StarsTest(unittest.TestCase):
    def test_thresholds(self):
        self.assertEqual(latex.stars(0.009), "^{***}")
        self.assertEqual(latex.stars(0.049), "^{**}")
        self.assertEqual(latex.stars(0.099), "^{*}")
        self.assertEqual(latex.stars(0.1), "")

    def test_boundaries_are_strict(self):
        self.assertEqual(latex.stars(0.01), "^{**}")
        self.assertEqual(latex.stars(0.05), "^{*}")


class CellTest(unittest.TestCase):
    def test_est_positive_with_stars(self):
        self.assertEqual(latex.est(0.0269, 0.03), "$+0.027^{**}$")

    def test_est_negative_without_stars(self):
        self.assertEqual(latex.est(-0.0064, 0.5), "$-0.006$")

    def test_est_digits(self):
        self.assertEqual(latex.est(0.12345, 0.5, digits=4), "$+0.1235$")

    def test_se(self):
        self.assertEqual(latex.se(0.0107), "\\scriptsize(0.011)")


class WriteTableTest(unittest.TestCase):
    def test_comments_are_prefixed_and_file_ends_with_newline(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.tex"
            latex.write_table(path, ["first", "second"], ["\\begin{tabular}{l}", "\\end{tabular}"])
            self.assertEqual(path.read_text(), "% first\n% second\n\\begin{tabular}{l}\n\\end{tabular}\n")


if __name__ == "__main__":
    unittest.main()
