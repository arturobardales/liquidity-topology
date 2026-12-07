"""Tests for run_all.sh argument handling and the BigQuery-free stage 00.

Inputs: none.
Outputs: unittest results.
Usage: python -m unittest discover -s tests -v
"""
import os
import re
import subprocess
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
SCRIPT   = CODE_DIR / "run_all.sh"
TAGS     = ("[SQL]", "[DuckDB]", "[Python]", "[C++]", "[LaTeX]")


def run(*args):
    env = {k: v for k, v in os.environ.items()}
    return subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, env=env)


class RunAllTests(unittest.TestCase):
    def test_stage_zero_prints_instructions_only(self):
        done = run("0", "0")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("PROVENANCE.md", done.stdout)
        self.assertIn("01_export_bq.sh", done.stdout)
        self.assertNotIn("bq query", done.stdout.replace("never", ""))

    def test_bad_stage_numbers_fail(self):
        self.assertEqual(run("7").returncode, 2)
        self.assertEqual(run("3", "1").returncode, 2)
        self.assertEqual(run("x").returncode, 2)

    def test_dry_list_shows_stage_order(self):
        done = run("--list")
        self.assertEqual(done.returncode, 0, done.stderr)
        lines = [line for line in done.stdout.splitlines() if line.startswith("stage ")]
        self.assertEqual([line.split()[1] for line in lines], ["00", "01", "02", "03", "04", "05", "06"])
        text = done.stdout
        self.assertEqual(text.count("07_time_filtration.py"), 2)
        self.assertIn("02_time_bins_cpp.sh", text)
        self.assertIn("make", text)

    def test_dry_list_tags_every_command(self):
        """Every printed command carries a language tag."""
        done     = run("--list")
        commands = [line for line in done.stdout.splitlines() if line.startswith("+ ")]
        self.assertTrue(commands)
        for line in commands:
            self.assertIn(line.split()[1], TAGS, line)

    def test_dry_list_names_existing_scripts(self):
        """Every script named by --list exists, and every C++ step ends in _cpp.sh."""
        done    = run("--list")
        scripts = re.findall(r"\b(\d\d_[a-z_]+/\d\d_[a-z0-9_]+\.(?:py|sh))\b", done.stdout)
        self.assertGreater(len(scripts), 30)
        for script in scripts:
            self.assertTrue((CODE_DIR / script).is_file(), script)
        for line in done.stdout.splitlines():
            if line.startswith("+ [C++] bash "):
                self.assertTrue(line.split()[3].endswith("_cpp.sh"), line)
        self.assertIn("make -C cpp_src all", done.stdout)

    def test_every_stage_with_cpp_steps_builds_first(self):
        """Each of stages 02, 03 and 04 runs make before its first C++ step, also when run alone."""
        done = run("--list")
        for stage in ("2", "3", "4"):
            block = done.stdout.split("stage 0" + stage + "\n")[1].split("\nstage 0")[0].splitlines()
            cmds  = [l for l in block if l.startswith("+ ")]
            self.assertIn("make -C cpp_src all", cmds[0], stage)
            self.assertTrue(any(l.startswith("+ [C++] bash ") for l in cmds), stage)


if __name__ == "__main__":
    unittest.main()
