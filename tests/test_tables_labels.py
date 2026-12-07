"""Label and layout tests for the owner table writers using synthetic results.

Inputs: none (synthetic JSON files written to a temporary directory).
Outputs: unittest results.
Usage: python -m unittest discover -s tests -v
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CODE     = Path(__file__).resolve().parents[1]
SCRIPTS  = ("03_table_typical_hour.py", "04_table_circ_type.py", "05_tables_time_filt.py")
WINDOWS  = (5, 15, 30, 60, 120, 240)
NETWORKS = ("rule", "class99all")


def fake_typical():
    base = {"circ_share": 0.06, "relay_share": 0.37, "absorb_share": 0.55, "b1": 2956.0,
            "b1_robust": 0.054, "surv10k": 0.78, "retained": 0.82, "gross_m_2024": 601.4, "circ_m_2024": 33.5}
    other = {key: value * 1.5 for key, value in base.items()}
    return {"rule": base, "class99all": other}


def fake_circ_type():
    names = ("circ", "circ_cc", "circ_cs", "circ_ss", "circ_hh", "circ_ho", "circ_oo")
    data  = {name: {"stat": 0.01 * (i + 1) * (-1) ** i, "se": 0.002 * (i + 1), "p": 0.03 * (i + 1)}
             for i, name in enumerate(names)}
    data.update(n=38, n_pool=1357)

    return data


def fake_time_filt():
    data  = {}
    index = 0

    for network in NETWORKS:
        for stat in ("log_b1", "share", "closed"):
            for group in ("statements", "minutes"):
                for window in WINDOWS:
                    index += 1
                    data[f"{network}|{stat}|{group}|{window}"] = {
                        "stat": 0.0123 * index, "se": 0.0045 * index, "p": 0.02 * (index % 7),
                        "n": 38 if window == 60 else 37, "n_obs": 8370}

    return data


class OwnerTableLabelTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root       = Path(self.temp.name)
        self.out   = root / "work"
        self.paper = root / "paper"
        self.out.mkdir()

        for name, data in (("typical_hour", fake_typical()), ("circ_type_rd", fake_circ_type()),
                           ("time_filt_rd", fake_time_filt())):
            (self.out / f"{name}.json").write_text(json.dumps(data))

    def run_script(self, script):
        env = dict(os.environ, TOPO_OUT_DIR=str(self.out), TOPO_PAPER_DIR=str(self.paper))
        subprocess.run([sys.executable, str(CODE / "06_exhibits" / script)], env=env, check=True)

    def read(self, name):
        return (self.paper / "tables" / f"tbl_p_{name}.tex").read_text()

    def test_owner_tables_use_heuristic_rule_label(self):
        for script in SCRIPTS:
            self.run_script(script)

        for name in ("typical_hour", "time_filt", "time_filt_long"):
            text = self.read(name)
            self.assertIn("Heuristic rule", text)
            self.assertNotIn("Rule owners", text)
            self.assertNotIn(r"\rowcolor", text)

        self.assertNotIn(r"\rowcolor", self.read("circ_type"))

    def test_typical_hour_rows_follow_json_values(self):
        self.run_script(SCRIPTS[0])
        text = self.read("typical_hour")
        self.assertIn("Independent cycles & 2,956 & 4,434", text)
        self.assertIn("Gross flow & 601 & 902", text)
        self.assertNotIn("birth", text.lower().replace("%", ""))

    def test_circ_type_reports_days_and_signs(self):
        self.run_script(SCRIPTS[1])
        text = self.read("circ_type")
        self.assertIn("Statement days & 38", text)
        self.assertIn("Ordinary weekdays & 1,357", text)
        self.assertIn("$+0.0100^{**}$", text)
        self.assertIn("$-0.0200^{*}$", text)
        self.assertIn("\\scriptsize(0.0020)", text)

    def test_time_filt_scales_and_blanks_closed_at_240(self):
        self.run_script(SCRIPTS[2])
        short = self.read("time_filt")
        long  = self.read("time_filt_long")

        self.assertNotIn("Design", short)
        self.assertNotIn("2 hours", short)
        self.assertIn("2 hours", long)
        self.assertEqual(long.count("---"), 4)
        data  = fake_time_filt()
        share = data["rule|share|statements|5"]
        self.assertIn(f"{share['stat'] * 100:+.3f}", short)
        self.assertIn(f"\\scriptsize({share['se'] * 100:.3f})", short)
        closed = data["rule|closed|statements|5"]
        self.assertIn(f"{closed['stat'] * 100:+.3f}", long)
        self.assertIn("38 statements, 38 minutes releases", short)


if __name__ == "__main__":
    unittest.main()
