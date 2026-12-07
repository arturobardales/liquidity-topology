"""Layout tests for the RD table writers using synthetic results.

Inputs: none (synthetic dictionaries).
Outputs: unittest results.
Usage: python -m unittest discover -s tests -v
"""
import importlib.util
import sys
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))


def load(name):
    spec   = importlib.util.spec_from_file_location(name, CODE / "06_exhibits" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def fake_rd():
    entry    = {"stat": 0.02, "p": 0.03, "se": 0.01, "n": 38, "n_obs": 100}
    outcomes = ("circ_share", "log_circ", "relay_share", "absorb_share", "log_value", "log_payments",
                "log_b1", "b1_robust", "b1_birth_med", "circ_robust_share", "circ_surv4", "retained")
    block    = {o: {"rate_only|3": dict(entry), "minutes|3": dict(entry)} for o in outcomes}
    return {"wallet": block, "rule": block, "class99all": block}


def fake_rates():
    entry = {"n": 38, "abs": 0.1, "signed": 0.2, "se_perm": [0.01, 0.02], "p_perm": [0.5, 0.5], "mean_abs_s": 3.1}
    keys  = ("log_b1", "circ_share", "log_circ", "b1_robust", "retained")
    return {f"mps_me|{n}|{k}": dict(entry) for n in ("rule", "class99all", "wallet") for k in keys}


class RdTableLayoutTest(unittest.TestCase):
    def test_owner_tables_use_labels_and_no_focus_rows(self):
        module = load("01_tables_rd")

        for lines in (module.rateonly_table(fake_rd()), module.events_table(fake_rd())):
            text = "\n".join(lines)
            self.assertIn("A. Heuristic rule", text)
            self.assertIn("B. Classifier owners", text)
            self.assertNotIn("rowcolor", text)

    def test_wallet_table_has_focus_rows(self):
        text = "\n".join(load("01_tables_rd").wallet_table(fake_rd()))
        self.assertEqual(text.count(r"\rowcolor{focus}"), 4)

    def test_rate_sign_focus_only_on_wallet_direction_column(self):
        module = load("02_tables_rate_sign")
        self.assertNotIn("focus", "\n".join(module.main_table(fake_rates(), fake_rd())))
        wallet = "\n".join(module.wallet_table(fake_rates()))
        self.assertEqual(wallet.count(r"\cellcolor{focus}"), 8)

    def test_rate_sign_scales_coefficients_by_ten(self):
        module = load("02_tables_rate_sign")
        cells  = module.size_and_direction(fake_rates(), "rule", "log_b1")
        self.assertEqual(cells[0], ("$+1.000$", "\\scriptsize(0.100)"))


if __name__ == "__main__":
    unittest.main()
