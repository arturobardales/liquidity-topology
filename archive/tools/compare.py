"""Compare a regenerated exhibit with its reference.

Inputs:  two files, A (new) and B (reference)
Outputs: one line on stdout, MATCH or DIFF <n> lines, for pdf MATCH or DIFF with the pixel share
Usage:   compare.py table|csv|pdf A B [--tol 0.0005]

table drops lines starting with % and compares the rest, csv compares every line exactly.
pdf rasterizes at 150 dpi and compares the share of differing pixels.
Exit code is 0 on MATCH and 1 on DIFF.
"""
import argparse
import difflib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


# --- Text comparison ---

def read_lines(path, drop_percent):
    lines = Path(path).read_text().splitlines()
    if drop_percent:
        lines = [line for line in lines if not line.startswith("%")]
    return lines


def count_diff(a_lines, b_lines):
    matcher = difflib.SequenceMatcher(None, a_lines, b_lines, autojunk=False)
    diff    = 0

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "equal":
            diff += max(i2 - i1, j2 - j1)

    return diff


def text_compare(a, b, drop_percent):
    n = count_diff(read_lines(a, drop_percent), read_lines(b, drop_percent))
    print("MATCH" if n == 0 else f"DIFF {n} lines")
    return n == 0


# --- PDF comparison ---

def rasterize(pdf, workdir, tag):
    prefix = str(Path(workdir) / tag)

    # Prefer poppler, fall back to PyMuPDF.
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-r", "150", "-png", str(pdf), prefix], check=True)
        import numpy as np
        from PIL import Image

        return [np.asarray(Image.open(p).convert("L")) for p in sorted(Path(workdir).glob(tag + "*.png"))]

    import fitz
    import numpy as np
    pages = []

    for page in fitz.open(str(pdf)):
        pix = page.get_pixmap(dpi=150, colorspace=fitz.csGRAY)
        pages.append(np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width))

    return pages


def pdf_compare(a, b, tol):
    import numpy as np

    with tempfile.TemporaryDirectory() as tmp:
        pa = rasterize(a, tmp, "a")
        pb = rasterize(b, tmp, "b")

    if len(pa) != len(pb):
        print(f"DIFF page count {len(pa)} vs {len(pb)}")
        return False

    # The worst page decides, pages must have the same size.
    worst = 0.0

    for x, y in zip(pa, pb):
        if x.shape != y.shape:
            print(f"DIFF size {x.shape} vs {y.shape}")
            return False

        worst = max(worst, float(np.mean(x != y)))

    ok = worst <= tol
    print(f"{'MATCH' if ok else 'DIFF'} pixel_share={worst:.5f}")

    return ok


# --- Main ---

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("kind", choices=["table", "csv", "pdf"])
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--tol", type=float, default=0.0005)
    args = parser.parse_args()

    if args.kind == "pdf":
        ok = pdf_compare(args.a, args.b, args.tol)
    else:
        ok = text_compare(args.a, args.b, args.kind == "table")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
