"""LaTeX formatting helpers shared by the stage 06 table writers.

Inputs:  numbers (statistic, p-value, standard error) and table lines
Outputs: formatted table cells, and table files with a % comment header
Usage:   from common import latex, then latex.est(0.0269, 0.03) gives "$+0.027^{**}$"
"""
from pathlib import Path


# --- Cells ---

def stars(p):
    """Return the significance stars for a p-value, 1, 5 and 10 percent."""
    if p < 0.01:
        return "^{***}"
    if p < 0.05:
        return "^{**}"
    if p < 0.10:
        return "^{*}"
    return ""


def est(stat, p, digits=3):
    """Return an estimate cell with a sign and stars."""
    return f"${stat:+.{digits}f}{stars(p)}$"


def se(x, digits=3):
    """Return a standard error cell in parentheses and small type."""
    return f"\\scriptsize({x:.{digits}f})"


# --- File ---

def write_table(path, comment_lines, lines):
    """Write the % comment lines, then the table lines, with a final newline."""
    text = "".join(f"% {line}\n" for line in comment_lines) + "\n".join(lines) + "\n"
    Path(path).write_text(text)
