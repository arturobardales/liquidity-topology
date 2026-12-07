"""Write the typical weekday hour table for the two owner definitions.

Inputs:  typical_hour.json (intermediate) from 05_estimation/05_typical_hour.py
Outputs: tables/tbl_p_typical_hour.tex under the paper directory
Usage:   python 03_table_typical_hour.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, latex

# --- Constants ---

NETWORKS = ("rule", "class99all")
SPACER   = r"\addlinespace[3pt]"
# Row groups as (title, rows), each row (label, key in typical_hour.json, number format).
GROUPS = (
    ("Liquidity decomposition (share of gross flow)", (
        ("Circulating (nettable)", "circ_share", "{:.2f}"),
        ("Relayed", "relay_share", "{:.2f}"),
        ("Absorbed", "absorb_share", "{:.2f}"),
    )),
    ("Directed cycles", (
        ("Independent cycles", "b1", "{:,.0f}"),
        (r"Share with all legs $\ge$ \$10k", "b1_robust", "{:.3f}"),
        (r"Share of nettable value retained at \$10,000", "surv10k", "{:.2f}"),
    )),
    ("Absorption", (
        ("Retained share", "retained", "{:.2f}"),
    )),
    (r"Value, 2024--2026 (\$ million per hour)", (
        ("Gross flow", "gross_m_2024", "{:,.0f}"),
        ("Maximum circulation", "circ_m_2024", "{:,.0f}"),
    )),
)


# --- Table ---

def table_lines(typical):
    """Return the table lines from the per-network medians."""
    lines = [
        r"\begin{tabular}{l rr}",
        r"\toprule",
        r" & Heuristic rule & Classifier owners \\",
        r"\midrule",
    ]

    for index, (title, rows) in enumerate(GROUPS):
        if index:
            lines.append(SPACER)
        lines.append(r"\multicolumn{3}{l}{\textit{%s}} \\" % title)

        for label, key, pattern in rows:
            values = " & ".join(pattern.format(typical[network][key]) for network in NETWORKS)
            lines.append(f"\\quad {label} & {values} \\\\")

    return lines + [r"\bottomrule", r"\end{tabular}"]


# --- Main ---

def main():
    """Read typical_hour.json and write the table."""
    typical = json.loads(config.intermediate("typical_hour.json").read_text())
    comment = [
        "Medians over weekday hours 12:00-16:00, 2021-2026 (05_estimation/05_typical_hour.py).",
    ]
    latex.write_table(config.exhibit("tables/tbl_p_typical_hour.tex"), comment, table_lines(typical))


if __name__ == "__main__":
    main()
