"""Write the size versus direction tables for the monetary policy surprise.

Inputs:  rate_sign_usmpd.json from 05_estimation/02_rate_sign_usmpd.py
         hourly_rd.json for the observation counts
Outputs: tables/tbl_p_rate_sign.tex and tables/tbl_p_rate_sign_wallet.tex under the paper directory
Usage:   python 02_tables_rate_sign.py

Coefficients are per 10 bp. SE is the SD over permutations and stars use the permutation p-values.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, latex

# --- Constants ---

# the surprise measure the paper reports
MEASURE         = "mps_me"
# hours on each side of 14:00, used for the observation counts
BANDWIDTH       = 3
# coefficients are shown per 10 bp
SCALE           = 10
NETWORKS        = (("rule", "Heuristic rule"), ("class99all", "Classifier owners"))
MAIN_OUTCOMES   = (
    ("log_b1", "Directed cycles (log)"),
    ("circ_share", "Circulating share"),
    ("log_circ", "Circulating value (log)"),
    ("b1_robust", r"Share of cycles with legs $\ge$\$10k"),
    ("retained", "Retained share"),
)
WALLET_OUTCOMES = (
    ("circ_share", "Circulating share"),
    ("log_circ", "Circulating value (log)"),
    ("retained", "Retained share"),
    ("log_b1", "Directed cycles (log)"),
)
# shading of the wallet direction column
FOCUS_CELL      = r"\cellcolor{focus}"
END             = [r"\bottomrule", r"\end{tabular}"]


# --- Cells ---

def size_and_direction(rates, network, outcome):
    """Return the (estimate, SE) cells for |s| and s, per 10 bp."""
    entry = rates[f"{MEASURE}|{network}|{outcome}"]
    return [
        (
            latex.est(SCALE * entry[name], entry["p_perm"][j]),
            latex.se(SCALE * entry["se_perm"][j]),
        )
        for j, name in enumerate(("abs", "signed"))
    ]


# --- Tables ---

def main_table(rates, rd):
    """Return the lines of the owner table for size and direction."""
    outcomes = MAIN_OUTCOMES
    width    = len(outcomes) + 1

    lines    = [
        r"\begin{tabular}{l " + "r" * len(outcomes) + "}",
        r"\toprule",
        " & " + " & ".join(label for _, label in outcomes) + r" \\",
        " & " + " & ".join(f"({j + 1})" for j in range(len(outcomes))) + r" \\",
        r"\midrule",
    ]

    # One panel per owner network, with size and direction rows.
    for index, (network, title) in enumerate(NETWORKS):
        if index:
            lines.append(r"\addlinespace[4pt]")
        lines.append(r"\multicolumn{%d}{l}{\textit{%s. %s}} \\" % (width, chr(65 + index), title))
        cells = [size_and_direction(rates, network, key) for key, _ in outcomes]

        for j, label in enumerate(("Size $|s|$", "Direction $s$")):
            lines.append(f"\\quad {label} & " + " & ".join(c[j][0] for c in cells) + r" \\")
            lines.append(" & " + " & ".join(c[j][1] for c in cells) + r" \\")

    # Footer rows, from the first network.
    base  = NETWORKS[0][0]
    first = [rates[f"{MEASURE}|{base}|{key}"] for key, _ in outcomes]
    n_obs = [rd[base][key][f"rate_only|{BANDWIDTH}"]["n_obs"] for key, _ in outcomes]
    lines += [
        r"\midrule",
        "Observations (day-hours) & " + " & ".join(f"{n:,}" for n in n_obs) + r" \\",
        "Meetings & " + " & ".join(str(x["n"]) for x in first) + r" \\",
        "Mean $|s|$ (bp) & " + " & ".join(f"{x['mean_abs_s']:.1f}" for x in first) + r" \\",
    ]

    return lines + END


def wallet_table(rates):
    """Return the lines of the wallet table with shaded direction column."""
    lines = [
        r"\begin{tabular}{l rr}",
        r"\toprule",
        r" & Size $|s|$ & Direction $s$ \\",
        r" & (1) & (2) \\",
        r"\midrule",
        r"\multicolumn{3}{l}{\textit{A. Wallets}} \\",
    ]

    for key, label in WALLET_OUTCOMES:
        (size, size_se), (direction, direction_se) = size_and_direction(rates, "wallet", key)
        lines.append(f"\\quad {label} & {size} & {FOCUS_CELL}{direction} \\\\")
        lines.append(f" & {size_se} & {FOCUS_CELL}{direction_se} \\\\")

    x = rates[f"{MEASURE}|wallet|{WALLET_OUTCOMES[-1][0]}"]
    lines += [
        r"\midrule",
        f"Meetings & \\multicolumn{{2}}{{c}}{{{x['n']}}} \\\\",
        f"Mean $|s|$ (bp) & \\multicolumn{{2}}{{c}}{{{x['mean_abs_s']:.1f}}} \\\\",
    ]

    return lines + END


# --- Main ---

def main():
    """Read the JSON inputs and write both tables."""
    rates = json.loads(config.intermediate("rate_sign_usmpd.json").read_text())
    rd    = json.loads(config.intermediate("hourly_rd.json").read_text())

    # Comment lines at the top of each table file.
    comment = [
        "Stacked regression discontinuity in event time with common event-day slopes.",
        "The jump at 14:00 has a constant, a size term and a direction term (05_estimation/02_rate_sign_usmpd.py, measure mps_me).",
        "Observation counts come from 05_estimation/01_hourly_rd.py.",
        "s = USMPD policy surprise over statement + press conference (Acosta et al. 2025, mps.csv ME), in bp.",
        "Coefficients are per 10 bp.",
        "SE = SD over 2,000 permutations of the surprises across meetings. Stars come from the same permutations.",
    ]

    # Write both tables.
    latex.write_table(config.exhibit("tables/tbl_p_rate_sign.tex"), comment, main_table(rates, rd))
    latex.write_table(config.exhibit("tables/tbl_p_rate_sign_wallet.tex"), comment, wallet_table(rates))


if __name__ == "__main__":
    main()
