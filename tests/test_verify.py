"""Tests for verify.sh counters, stale-file handling and exit status."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
TBL  = "tbl_p_typical_hour.tex"


class VerifyTests(unittest.TestCase):
    def setUp(self):
        self.tmp  = tempfile.TemporaryDirectory()
        root      = Path(self.tmp.name)
        self.code = root / "release"
        (self.code / "tools").mkdir(parents=True)
        (self.code / "06_exhibits").mkdir()
        (self.code / "05_estimation").mkdir()
        shutil.copy(CODE / "verify.sh", self.code / "verify.sh")
        shutil.copy(CODE / "tools" / "compare.py", self.code / "tools" / "compare.py")
        self.ref = root / "ref"
        (self.ref / "tables").mkdir(parents=True)
        (self.ref / "tables" / TBL).write_text("row\n")
        self.out = root / "out"
        self.env = dict(os.environ, VERIFY_OUT=str(self.out), PYTHON=sys.executable,
                        TOPO_REFERENCE_DIR = str(self.ref))
        self.env.pop("VERIFY_SEED_DIR", None)
        self.env.pop("TOPO_FIGDATA_REFERENCE_DIR", None)

    def tearDown(self):
        self.tmp.cleanup()

    def script(self, stage, name, body):
        path = self.code / stage / name
        path.write_text(body)

    def verify(self, *args):
        return subprocess.run(["bash", str(self.code / "verify.sh"), *args],
                              capture_output=True, text=True, env=self.env)

    def writer(self, text="row\n"):
        return ("import os\nfrom pathlib import Path\n"
                "p = Path(os.environ['TOPO_PAPER_DIR']) / 'tables' / '" + TBL + "'\n"
                "p.parent.mkdir(parents=True, exist_ok=True)\n"
                "p.write_text(" + repr(text) + ")\n")

    def test_good_run_matches(self):
        self.script("06_exhibits", "01_a.py", self.writer())
        done = self.verify()
        self.assertIn("MATCH " + TBL, done.stdout)
        self.assertEqual(done.returncode, 0, done.stdout)

    def test_failed_script_does_not_leave_stale_match(self):
        self.script("06_exhibits", "01_a.py", self.writer())
        self.assertEqual(self.verify().returncode, 0)
        self.script("06_exhibits", "01_a.py", "raise SystemExit(3)\n")
        done = self.verify()
        self.assertNotIn("MATCH " + TBL, done.stdout)
        self.assertIn("failed=1", done.stdout)
        self.assertNotEqual(done.returncode, 0)

    def test_compare_crash_is_counted_error(self):
        self.script("06_exhibits", "01_a.py", self.writer())
        bad = self.code / "tools" / "compare.py"
        bad.write_text("raise RuntimeError('boom')\n")
        done = self.verify()
        self.assertIn("ERROR " + TBL, done.stdout)
        self.assertIn("error=1", done.stdout)
        self.assertNotEqual(done.returncode, 0)

    def test_estimate_twice_regenerates_work(self):
        body = ("from pathlib import Path\nimport os, sys\n"
                "sys.path.insert(0, os.environ['RELEASE_DIR'])\n"
                "from common import config\n"
                "config.output('a.json').write_text('x')\n")

        shutil.copytree(CODE / "common", self.code / "common",
                        ignore=shutil.ignore_patterns("__pycache__"))
        self.env["RELEASE_DIR"] = str(self.code)
        self.script("05_estimation", "01_est.py", body)
        self.assertNotIn("failed=1", self.verify("--estimate").stdout)
        second = self.verify("--estimate")
        self.assertIn("failed=0", second.stdout)

    def test_seed_dir_copied_after_clearing_work(self):
        seed = Path(self.tmp.name) / "seed"
        seed.mkdir()
        (seed / "s.json").write_text("{}")
        self.env["VERIFY_SEED_DIR"] = str(seed)
        (self.out / "work").mkdir(parents=True)
        (self.out / "work" / "old.txt").write_text("old")
        self.verify("--estimate")
        self.assertTrue((self.out / "work" / "s.json").exists())
        self.assertFalse((self.out / "work" / "old.txt").exists())

    def stub_stage05(self):
        """Install a stage 05 stub that writes seed_me.json through config.output."""
        shutil.copytree(CODE / "common", self.code / "common",
                        ignore=shutil.ignore_patterns("__pycache__"))
        self.env["RELEASE_DIR"] = str(self.code)

        self.script("05_estimation", "01_est.py",
                    "import os, sys\n"
                    "sys.path.insert(0, os.environ['RELEASE_DIR'])\n"
                    "from common import config\n"
                    "config.output('seed_me.json').write_text('fresh')\n")

    def test_estimate_regenerates_seeded_stage05_output(self):
        self.stub_stage05()
        seed = Path(self.tmp.name) / "seed"
        seed.mkdir()
        (seed / "seed_me.json").write_text("stale")
        (seed / "keep.json").write_text("kept")
        self.env["VERIFY_SEED_DIR"] = str(seed)

        self.script("06_exhibits", "01_a.py",
                    "import os\nfrom pathlib import Path\n"
                    "text = (Path(os.environ['TOPO_OUT_DIR']) / 'seed_me.json').read_text()\n"
                    "assert text == 'fresh', text\n")

        done = self.verify("--estimate")
        self.assertIn("failed=0", done.stdout)
        self.assertNotIn("FAILED", done.stdout)
        self.assertEqual((self.out / "work" / "seed_me.json").read_text(), "fresh")
        self.assertEqual((self.out / "work" / "keep.json").read_text(), "kept")

    def test_work_kept_without_estimate(self):
        (self.out / "work").mkdir(parents=True)
        (self.out / "work" / "pre.csv").write_text("x")
        self.verify()
        self.assertTrue((self.out / "work" / "pre.csv").exists())

    def test_header_only_text_numbers_is_not_match(self):
        self.script("06_exhibits", "01_a.py",
                    "import os\nfrom pathlib import Path\n"
                    "p = Path(os.environ['TOPO_PAPER_DIR']) / 'text_numbers.csv'\n"
                    "p.parent.mkdir(parents=True, exist_ok=True)\n"
                    "p.write_text('label,match\\n')\n")

        done = self.verify()
        self.assertNotIn("MATCH text_numbers.csv", done.stdout)
        self.assertNotEqual(done.returncode, 0)

    def test_unreadable_reference_is_error(self):
        self.script("06_exhibits", "01_a.py", self.writer())
        ref = self.ref / "tables" / TBL
        ref.chmod(0)

        try:
            if os.access(ref, os.R_OK):
                self.skipTest("running as a user that reads mode 0 files")
            done = self.verify()
        finally:
            ref.chmod(0o644)

        self.assertIn("ERROR " + TBL, done.stdout)
        self.assertIn("error=1", done.stdout)
        self.assertNotEqual(done.returncode, 0)

    def figure_data_writer(self, text):
        return (self.writer() +
                "q = Path(os.environ['TOPO_PAPER_DIR']) / 'plots' / 'data' / 'p_netting_need.csv'\n"
                "q.parent.mkdir(parents=True, exist_ok=True)\n"
                "q.write_text(" + repr(text) + ")\n")

    def test_figure_data_diff_is_counted(self):
        self.script("06_exhibits", "01_a.py", self.figure_data_writer("a\n"))
        (self.ref / "plots" / "data").mkdir(parents=True)
        (self.ref / "plots" / "data" / "p_netting_need.csv").write_text("b\n")
        done = self.verify()
        self.assertIn("DIFF plots/data/p_netting_need.csv", done.stdout)
        self.assertNotIn("INFO", done.stdout)
        self.assertNotEqual(done.returncode, 0)

    def test_figure_data_compare_crash_is_counted_error(self):
        self.script("06_exhibits", "01_a.py", self.figure_data_writer("a\n"))
        (self.ref / "plots" / "data").mkdir(parents=True)
        (self.ref / "plots" / "data" / "p_netting_need.csv").write_text("a\n")
        (self.code / "tools" / "compare.py").write_text("raise RuntimeError('boom')\n")
        done = self.verify()
        self.assertIn("ERROR plots/data/p_netting_need.csv", done.stdout)
        self.assertNotIn("INFO", done.stdout)

    def test_default_reference_is_the_shipped_paper_folder(self):
        (self.code / "paper" / "tables").mkdir(parents=True)
        (self.code / "paper" / "tables" / TBL).write_text("row\n")
        self.env.pop("TOPO_REFERENCE_DIR")
        self.script("06_exhibits", "01_a.py", self.writer())
        done = self.verify()
        self.assertIn("MATCH " + TBL, done.stdout)

    def test_text_numbers_without_match_column_is_error(self):
        self.script("06_exhibits", "01_a.py",
                    "import os\nfrom pathlib import Path\n"
                    "p = Path(os.environ['TOPO_PAPER_DIR']) / 'text_numbers.csv'\n"
                    "p.parent.mkdir(parents=True, exist_ok=True)\n"
                    "p.write_text('key,value\\nk,1\\n')\n")

        done = self.verify()
        self.assertIn("ERROR text_numbers.csv", done.stdout)
        self.assertNotEqual(done.returncode, 0)

    def test_out_equal_to_release_folder_is_refused(self):
        (self.code / "paper" / "tables").mkdir(parents=True)
        (self.code / "paper" / "tables" / TBL).write_text("row\n")
        self.env["VERIFY_OUT"] = str(self.code)
        done = self.verify()
        self.assertEqual(done.returncode, 2, done.stdout)
        self.assertIn("refusing VERIFY_OUT", done.stderr)
        self.assertTrue((self.code / "paper" / "tables" / TBL).exists())

    def test_out_containing_the_reference_is_refused(self):
        self.env["VERIFY_OUT"] = str(self.ref.parent)
        done = self.verify()
        self.assertEqual(done.returncode, 2, done.stdout)
        self.assertIn("refusing VERIFY_OUT", done.stderr)
        self.assertTrue((self.ref / "tables" / TBL).exists())

    def test_out_inside_the_reference_is_refused(self):
        self.env["VERIFY_OUT"] = str(self.ref / "sub" / "..")
        done = self.verify()
        self.assertEqual(done.returncode, 2, done.stdout)
        self.assertIn("refusing VERIFY_OUT", done.stderr)
        self.assertTrue((self.ref / "tables" / TBL).exists())


if __name__ == "__main__":
    unittest.main()
