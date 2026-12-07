"""Tests for 06_exhibits/06_figure_data.py: the figure data CSV formats.

Inputs: none (synthetic inputs in a temporary directory).
Outputs: unittest results.
Usage: python -m unittest discover -s tests -v
"""
import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SCRIPT      = Path(__file__).resolve().parents[1] / "06_exhibits" / "06_figure_data.py"
spec        = importlib.util.spec_from_file_location("figure_data_script", SCRIPT)
figure_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(figure_data)

WINDOWS = [5, 15, 30, 60, 120, 240]


def typical_json(path):
    """Write a time_filtration.json with one entry per net and window."""
    entry   = {"share": 0.123456, "closed": 0.5, "n": 7}
    typical = {net: {str(d): dict(entry) for d in WINDOWS} for net in ("rule", "class99all")}
    with open(path, "w") as handle:
        json.dump({"typical": typical}, handle)


class TimeFiltCsvTest(unittest.TestCase):
    def test_time_filt_csv_format(self):
        """The header is fixed, x is log10(D) with 4 decimals and values have 4 decimals."""
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "time_filtration.json"
            target = Path(tmp) / "p_time_filt.csv"

            typical_json(source)
            figure_data.write_time_filt(source, target)
            lines = target.read_text().splitlines()

        self.assertEqual(lines[0], "D,x,rule_share,rule_closed,class99all_share,class99all_closed")
        self.assertEqual(len(lines), 7)
        self.assertEqual(lines[1], "5,0.6990,0.1235,0.5000,0.1235,0.5000")
        self.assertEqual(lines[6].split(",")[1], "2.3802")


class NettingCsvTest(unittest.TestCase):
    def test_netting_need_columns_and_median(self):
        """Medians per network and period give share and save columns with 5 decimals."""
        header = ["day", "network", "gross"] + [f"need_{w}" for w in figure_data.NETTING_WINDOWS]
        rows   = []
        for day in ("2020-03-01", "2020-03-02", "2020-03-03"):
            rows.append([day, "rule", 100.0, 40.0] + [20.0] * 5)

        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "netting_need.csv"
            target = Path(tmp) / "p_netting_need.csv"

            with open(source, "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(header)
                writer.writerows(rows)

            figure_data.write_netting_need(source, target)
            lines = target.read_text().splitlines()

        self.assertEqual(lines[0], "x,rule_2020-21_share,rule_2020-21_save")
        self.assertEqual(lines[1], "0.00000,0.40000,0.00000")
        self.assertEqual(lines[2], "1.77815,0.20000,0.50000")
        self.assertEqual(len(lines), 7)


if __name__ == "__main__":
    unittest.main()
