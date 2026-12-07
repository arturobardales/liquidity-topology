"""Tests for tools/privacy_check.sh author-line exclusion."""
import subprocess
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "privacy_check.sh"


def check(files, sub="", relative=False):
    with tempfile.TemporaryDirectory() as tmp:
        for rel, text in files.items():
            path = Path(tmp) / rel
            path.parent.mkdir(parents=True, exist_ok=True)

            if isinstance(text, bytes):
                path.write_bytes(text)
            else:
                path.write_text(text)

        if relative:
            return subprocess.run(["bash", str(SCRIPT), sub or "."], cwd=tmp,
                                  capture_output=True, text=True)

        return subprocess.run(["bash", str(SCRIPT), str(Path(tmp) / sub)],
                              capture_output=True, text=True)


class PrivacyTests(unittest.TestCase):
    def test_privacy_check_ignores_author_lines(self):
        name = "An" + "ton Smith"
        ok   = check({"paper/x.tex": "\\author{" + name + "}\n"})
        self.assertEqual(ok.returncode, 0, ok.stdout)
        self.assertIn("PRIVACY PASS", ok.stdout)
        bad = check({"paper/x.tex": "path /ho" + "me/x here\n"})
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("PRIVACY FAIL", bad.stdout)

    def test_author_exclusion_when_root_is_paper(self):
        name = "An" + "ton Smith"
        ok   = check({"paper/x.tex": "\\author{" + name + "}\n"}, "paper", relative=True)
        self.assertEqual(ok.returncode, 0, ok.stdout)

    def test_file_names_are_scanned(self):
        bad = check({"notes_ar" + "turo.txt": "clean\n"})
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("PRIVACY FAIL", bad.stdout)

    def test_binary_pdf_metadata_is_scanned(self):
        data = b"%PDF-1.4\x00\x01\xff /Creator (/ho" + b"me/x/plot.py)\n\x00"
        bad  = check({"paper/plots/f.pdf": data})
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("PRIVACY FAIL", bad.stdout)

    def test_build_products_in_cpp_src_bin_are_not_scanned(self):
        path_text = "/ho" + "me/x\n"
        ok        = check({"cpp_src/bin/prog": path_text})
        self.assertEqual(ok.returncode, 0, ok.stdout)
        bad = check({"cpp_src/prog.cpp": path_text})
        self.assertNotEqual(bad.returncode, 0)

    def test_directory_names_are_scanned(self):
        bad = check({"notes_ar" + "turo/clean.txt": "clean\n"})
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("PRIVACY FAIL", bad.stdout)

    def test_nonexistent_root_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            done = subprocess.run(["bash", str(SCRIPT), str(Path(tmp) / "missing")],
                                  capture_output=True, text=True)

        self.assertNotEqual(done.returncode, 0)
        self.assertNotIn("PRIVACY PASS", done.stdout)


if __name__ == "__main__":
    unittest.main()
