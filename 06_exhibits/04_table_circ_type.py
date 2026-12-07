"""Write the circulation by endpoint type table (regression discontinuity at 14:00).

Inputs:  circ_type_rd.json (intermediate) from 05_estimation/03_circ_type_rd.py
Outputs: tables/tbl_p_circ_type.tex under the paper directory
Usage:   python 04_table_circ_type.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, latex

# --- Constants ---

DIGITS = 4  # decimals of estimates and standard errors
# Panels as (title, rows), each row (label, key in circ_type_rd.json).
PANELS = (
    ("A. By custody", (
        ("Custodial -- custodial", "circ_cc"),
        ("Custodial -- self-custody", "circ_cs"),
        ("Self-custody -- self-custody", "circ_ss"),
    )),
    ("B. By size", (
        ("Hub -- hub", "circ_hh"),
        ("Hub -- other", "circ_ho"),
        ("Other -- other", "circ_oo"),
    )),
)


# --- Rows and table ---

def estimate_rows(entry, label, indent):
    """Return the estimate row and the standard error row for one entry."""
    prefix = r"\quad " if indent else ""
    return [
        f"{prefix}{label} & {latex.est(entry['stat'], entry['p'], DIGITS)} \\\\",
        f" & {latex.se(entry['se'], DIGITS)} \\\\",
    ]


def table_lines(results):
    """Return the table lines from the circ_type_rd results."""
    lines = [
        r"\begin{tabular}{l r}",
        r"\toprule",
        r" & Change after statements \\",
        r"\midrule",
    ]

    # Total first, then one panel per endpoint classification.
    lines += estimate_rows(results["circ"], "All circulation", False)

    for title, rows in PANELS:
        lines.append(r"\addlinespace[3pt]")
        lines.append(r"\multicolumn{2}{l}{\textit{%s}} \\" % title)
        for label, key in rows:
            lines += estimate_rows(results[key], label, True)

    # Footer with the sample sizes.
    return lines + [
        r"\midrule",
        f"Statement days & {results['n']:,} \\\\",
        f"Ordinary weekdays & {results['n_pool']:,} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ]


# --- Main ---

def main():
    """Read circ_type_rd.json and write the table."""
    results = json.loads(config.intermediate("circ_type_rd.json").read_text())

    comment = [
        "Wallet-level circulation response by endpoint type, regression discontinuity at 14:00",
        "(05_estimation/03_circ_type_rd.py).",
    ]

    latex.write_table(config.exhibit("tables/tbl_p_circ_type.tex"), comment, table_lines(results))


if __name__ == "__main__":
    main()
