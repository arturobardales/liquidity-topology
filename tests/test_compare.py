"""Tests for tools/compare.py table and csv subcommands."""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

COMPARE = Path(__file__).resolve().parents[1] / "tools" / "compare.py"


def run(kind, a_text, b_text):
    with tempfile.TemporaryDirectory() as tmp:
        a = Path(tmp) / "a"
        b = Path(tmp) / "b"

        a.write_text(a_text)
        b.write_text(b_text)
        done = subprocess.run([sys.executable, str(COMPARE), kind, str(a), str(b)],
                              capture_output=True, text=True)
        return done.stdout.strip()


def make_pdf(path, gray_boxes):
    from PIL import Image, ImageDraw
    img  = Image.new("L", (200, 200), 255)
    draw = ImageDraw.Draw(img)
    for box in gray_boxes:
        draw.rectangle(box, fill=0)
    img.save(path, "PDF", resolution=150)


class CompareTests(unittest.TestCase):
    def test_compare_table_ignores_percent_lines(self):
        a = "% made by script A\nrow & 1 \\\\\nrow & 2 \\\\\n"
        b = "% made by script B\nextra\nrow & 1 \\\\\nrow & 2 \\\\\n".replace("extra\n", "% extra\n")
        self.assertEqual(run("table", a, b), "MATCH")
        c = "% other\nrow & 1 \\\\\nrow & 3 \\\\\n"
        self.assertEqual(run("table", a, c), "DIFF 1 lines")

    def test_compare_csv_exact(self):
        self.assertEqual(run("csv", "a,b\n1,2\n", "a,b\n1,2\n"), "MATCH")
        self.assertEqual(run("csv", "a,b\n1,2\n", "a,b\n1,2.0\n"), "DIFF 1 lines")

    def test_count_diff_is_not_positional(self):
        self.assertEqual(run("csv", "h\nx\ny\n", "x\ny\n"), "DIFF 1 lines")
        self.assertEqual(run("csv", "a\nb\nc\nd\n", "b\nc\nd\n"), "DIFF 1 lines")

    @unittest.skipUnless(shutil.which("pdftoppm"), "pdftoppm missing")
    def test_compare_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            one, same, other = (Path(tmp) / n for n in ("1.pdf", "2.pdf", "3.pdf"))
            make_pdf(one, [(20, 20, 100, 100)])
            make_pdf(same, [(20, 20, 100, 100)])
            make_pdf(other, [(20, 20, 180, 180)])

            def call(a, b):
                return subprocess.run([sys.executable, str(COMPARE), "pdf", str(a), str(b)],
                                      capture_output=True, text=True)

            ok = call(one, same)
            self.assertEqual(ok.returncode, 0, ok.stderr)
            self.assertTrue(ok.stdout.startswith("MATCH"), ok.stdout)
            bad = call(one, other)
            self.assertEqual(bad.returncode, 1, bad.stderr)
            self.assertTrue(bad.stdout.startswith("DIFF"), bad.stdout)

    @unittest.skipUnless(shutil.which("pdftoppm"), "pdftoppm missing")
    def test_default_pdf_tolerance_is_tight(self):
        with tempfile.TemporaryDirectory() as tmp:
            one, near = (Path(tmp) / n for n in ("1.pdf", "2.pdf"))
            make_pdf(one, [(20, 20, 100, 100)])
            make_pdf(near, [(20, 20, 100, 100), (150, 150, 150, 150)])
            done = subprocess.run([sys.executable, str(COMPARE), "pdf", str(one), str(near)],
                                  capture_output=True, text=True)
            self.assertEqual(done.returncode, 1, done.stdout)
            self.assertTrue(done.stdout.startswith("DIFF"), done.stdout)


if __name__ == "__main__":
    unittest.main()
