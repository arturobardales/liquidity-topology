"""Write the pooled regression discontinuity tables for the hourly windows.

Inputs:  hourly_rd.json (intermediate) from 05_estimation/01_hourly_rd.py, read at bandwidth 3 hours
Outputs: tables/tbl_p_rateonly.tex, tables/tbl_p_rateonly_wallet.tex and tables/tbl_p_ph_events.tex
         under the paper directory
Usage:   python 01_tables_rd.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, latex

# --- Constants ---

BANDWIDTH     = 3                    # hours on each side of 14:00, the main bandwidth
GROUPS        = (("Rate-only statements", "rate_only"), ("Minutes releases", "minutes"))
NETWORKS      = (("rule", "Heuristic rule"), ("class99all", "Classifier owners"))
FOCUS         = r"\rowcolor{focus}"  # shading of the wallet estimate rows
FIXED_EFFECTS = (
    "Weekday-by-hour fixed effects",
    "Date fixed effects",
)

# Column set and LaTeX header of the rate-only tables.
RATEONLY_COLUMNS = ("circ_share", "log_circ", "relay_share", "absorb_share", "log_value", "log_payments")
RATEONLY_HEAD    = [
    r"\begin{tabular}{l rr r r rr}",
    r"\toprule",
    r" & \multicolumn{2}{c}{Circulating} & \multicolumn{1}{c}{Relayed} & \multicolumn{1}{c}{Absorbed}"
    r" & \multicolumn{2}{c}{Gross} \\",
    r"\cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-5}\cmidrule(lr){6-7}",
    r" & Share & Value (log) & Share & Share & Value (log) & Payments (log) \\",
]

# Column set and LaTeX header of the cycles and retention table.
EVENT_COLUMNS = ("log_b1", "b1_robust", "b1_birth_med", "circ_robust_share", "circ_surv4", "retained")
EVENT_HEAD    = [
    r"\begin{tabular}{l rrr rr r}",
    r"\toprule",
    r" & \multicolumn{3}{c}{Cycles} & \multicolumn{2}{c}{Circulation (Share of Value)}"
    r" & \multicolumn{1}{c}{Absorption} \\",
    r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-7}",
    r" & Number & Legs $\ge$\$10k & Birth & Legs $\ge$\$10k & Survives \$10k & Retained \\",
]
END           = [r"\bottomrule", r"\end{tabular}"]


# --- Row builders ---

def cell(results, network, outcome, group):
    """Return the result entry for one network, outcome and event group."""
    return results[network][outcome][f"{group}|{BANDWIDTH}"]


def number_row(label, values, prefix=""):
    """Return one indented row of estimate cells."""
    return prefix + f"\\quad {label} & " + " & ".join(values) + r" \\"


def estimate_rows(results, network, columns, prefix=""):
    """Return the estimate and standard error rows of both event groups for one network."""
    lines = []

    for label, group in GROUPS:
        cells = [cell(results, network, outcome, group) for outcome in columns]
        lines.append(number_row(label, [latex.est(c["stat"], c["p"]) for c in cells], prefix))
        lines.append(prefix + " & " + " & ".join(latex.se(c["se"]) for c in cells) + r" \\")

    return lines


def panel_lines(results, columns, networks=NETWORKS):
    """Return the owner panels with estimate and standard error rows."""
    width = len(columns) + 1
    lines = []

    for index, (network, title) in enumerate(networks):
        if index:
            lines.append(r"\addlinespace[4pt]")
        lines.append(r"\multicolumn{%d}{l}{\textit{%s. %s}} \\" % (width, chr(65 + index), title))
        lines += estimate_rows(results, network, columns)

    return lines


def count_row(label, values, indent=False):
    """Return a row of comma formatted counts."""
    prefix = "\\quad " if indent else ""
    text   = f"{prefix}{label} & " + " & ".join(f"{v:,}" for v in values) + r" \\"
    return text


def fixed_effect_rows(count):
    """Return the fixed effect rows with Yes in every column."""
    return [f"{label} & " + " & ".join(["Yes"] * count) + r" \\" for label in FIXED_EFFECTS]


def numbering(count):
    """Return the column number row."""
    return " & " + " & ".join(f"({i + 1})" for i in range(count)) + r" \\"


def n_obs(results, network, columns, group="rate_only"):
    """Return the observation counts for each column."""
    return [cell(results, network, outcome, group)["n_obs"] for outcome in columns]


def n_events(results, network, columns, group):
    """Return the event counts for each column."""
    return [cell(results, network, outcome, group)["n"] for outcome in columns]


# --- Tables ---

def rateonly_table(results):
    """Return the lines of the rate-only owner table."""
    columns = RATEONLY_COLUMNS
    base    = NETWORKS[0][0]
    return (
        RATEONLY_HEAD
        + [numbering(len(columns)), r"\midrule"]
        + panel_lines(results, columns)
        + [r"\midrule"]
        + [
            count_row("Observations, statements", n_obs(results, base, columns)),
            count_row("Observations, minutes releases", n_obs(results, base, columns, "minutes")),
            count_row("Events, statements", n_events(results, base, columns, "rate_only")),
            count_row("Events, minutes releases", n_events(results, base, columns, "minutes")),
        ]
        + fixed_effect_rows(len(columns))
        + END
    )


def wallet_table(results):
    """Return the lines of the wallet table with shaded estimate rows."""
    columns = RATEONLY_COLUMNS
    width   = len(columns) + 1
    return (
        RATEONLY_HEAD
        + [numbering(len(columns)), r"\midrule"]
        + [r"\multicolumn{%d}{l}{\textit{A. Wallets}} \\" % width]
        + estimate_rows(results, "wallet", columns, prefix=FOCUS)
        + [count_row("Observations", n_obs(results, "wallet", columns), indent=True), r"\midrule"]
        + [
            count_row("Events, statements", n_events(results, "wallet", columns, "rate_only")),
            count_row("Events, minutes releases", n_events(results, "wallet", columns, "minutes")),
        ]
        + fixed_effect_rows(len(columns))
        + END
    )


def events_table(results):
    """Return the lines of the cycles and retention table."""
    columns = EVENT_COLUMNS
    base    = NETWORKS[0][0]
    return (
        EVENT_HEAD
        + [numbering(len(columns)), r"\midrule"]
        + panel_lines(results, columns)
        + [r"\midrule", count_row("Observations", n_obs(results, base, columns), indent=True)]
        + fixed_effect_rows(len(columns))
        + END
    )


# --- Main ---

def main():
    """Read hourly_rd.json and write the three tables."""
    results = json.loads(config.intermediate("hourly_rd.json").read_text())

    # Comment lines at the top of each table file.
    pooled = [
        "Pooled regression discontinuity at 14:00 on hourly windows (05_estimation/01_hourly_rd.py).",
        "Placebo SE from 2,000 random same-size sets of ordinary weekdays.",
    ]

    events = [
        "Regression discontinuity at 14:00 on hourly windows (05_estimation/01_hourly_rd.py).",
        "Rows are the rate-only statement and minutes release effects at the 3 hour bandwidth.",
    ]

    wallet = pooled + ["Wallet table, with the estimate rows shaded."]

    # Write the three tables.
    latex.write_table(config.exhibit("tables/tbl_p_rateonly.tex"), pooled, rateonly_table(results))
    latex.write_table(config.exhibit("tables/tbl_p_rateonly_wallet.tex"), wallet, wallet_table(results))
    latex.write_table(config.exhibit("tables/tbl_p_ph_events.tex"), events, events_table(results))


if __name__ == "__main__":
    main()
