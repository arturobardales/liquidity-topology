"""Test that 06_exhibits/07_build_figures.sh needs its data under TOPO_PAPER_DIR.

Inputs: none (a temporary paper folder without plots/data).
Outputs: unittest results.
Usage: python -m unittest discover -s tests -v
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "06_exhibits" / "07_build_figures.sh"


@unittest.skipUnless(shutil.which("pdflatex"), "pdflatex not installed")
class BuildFiguresTest(unittest.TestCase):
    def test_missing_plot_data_fails_and_writes_no_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            env  = {**os.environ, "TOPO_PAPER_DIR": tmp}
            done = subprocess.run(["bash", str(SCRIPT), "fig_p_netting_need"],
                                  capture_output=True, text=True, env=env)
            self.assertEqual(done.returncode, 1, done.stdout + done.stderr)
            self.assertIn("FAILED fig_p_netting_need", done.stdout)
            self.assertFalse((Path(tmp) / "plots" / "fig_p_netting_need.pdf").exists())


if __name__ == "__main__":
    unittest.main()
