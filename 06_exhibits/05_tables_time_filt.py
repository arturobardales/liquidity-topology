"""Write the time filtration tables for windows after Fed news.

Inputs:  time_filt_rd.json (intermediate) from 05_estimation/04_time_filt_rd.py
Outputs: tables/tbl_p_time_filt.tex and tables/tbl_p_time_filt_long.tex under the paper directory
Usage:   python 05_tables_time_filt.py

Share and closed are shown times 100. The closed share at 240 minutes is always 1, so it prints ---.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, latex

# --- Constants ---

NETWORKS     = ("rule", "class99all")
OWNER_LABELS = ("Heuristic rule", "Classifier owners")
LABELS = {5: "5 minutes", 15: "15 minutes", 30: "30 minutes", 60: "1 hour", 120: "2 hours", 240: "4 hours"}
GROUPS = (("statements", "A. Rate-only statements"), ("minutes", "B. Minutes releases"))
# Columns as (statistic, scale, label).
CYCLES        = ("log_b1", 1, "Cycles (log)")
CIRCULATING   = ("share", 100, "Circulating")
CLOSED        = ("closed", 100, "Closed")
SHORT_WINDOWS = (5, 15, 30, 60)            # main text table, estimated by RD across anchors
LONG_WINDOWS  = (5, 15, 30, 60, 120, 240)  # appendix table, adds the 14:00 anchor windows


# --- Cells ---


def cell_pair(results, network, stat, scale, group, window):
    """Return the estimate and standard error cells, or dashes for closed at 240."""
    if stat == "closed" and window == 240:
        return "---", ""
    entry = results[f"{network}|{stat}|{group}|{window}"]
    return latex.est(entry["stat"] * scale, entry["p"]), latex.se(entry["se"] * scale)


# --- Table ---

def table_lines(results, columns, windows, footer):
    """Return the table lines for the given columns and windows."""
    count = len(columns)
    width = 2 * count + 1

    lines = [
        r"\begin{tabular}{l " + " ".join(["r" * count] * 2) + "}",
        r"\toprule",
        r" & \multicolumn{%d}{c}{%s} & \multicolumn{%d}{c}{%s} \\" % (count, OWNER_LABELS[0], count, OWNER_LABELS[1]),
        r"\cmidrule(lr){2-%d}\cmidrule(lr){%d-%d}" % (count + 1, count + 2, width),
        "Window & " + " & ".join(label for _, _, label in columns * 2) + r" \\",
        " & " + " & ".join(f"({i})" for i in range(1, 2 * count + 1)) + r" \\",
        r"\midrule",
    ]

    # One panel per event group, two rows per window.
    for index, (group, title) in enumerate(GROUPS):
        if index:
            lines.append(r"\addlinespace[4pt]")
        lines.append(r"\multicolumn{%d}{l}{\textit{%s}} \\" % (width, title))

        for window in windows:
            cells = [cell_pair(results, network, stat, scale, group, window)
                     for network in NETWORKS for stat, scale, _ in columns]
            lines.append(f"\\quad {LABELS[window]} & " + " & ".join(c[0] for c in cells) + r" \\")
            lines.append(" & " + " & ".join(c[1] for c in cells) + r" \\")

    # Footer rows with the sample sizes, then the table-specific note rows.
    statements = results["rule|share|statements|60"]
    minutes    = results["rule|share|minutes|60"]
    lines += [
        r"\midrule",
        r"Event days & \multicolumn{%d}{c}{%d statements, %d minutes releases} \\" % (2 * count, statements["n"], minutes["n"]),
    ]

    return lines + footer(2 * count, statements, minutes) + [r"\bottomrule", r"\end{tabular}"]


# --- Footers ---

def short_footer(span, statements, minutes):
    """Return the observation row of the main text table."""
    return [r"Observations (day-start times) & \multicolumn{%d}{c}{%s statements, %s minutes releases} \\"
            % (span, f"{statements['n_obs']:,}", f"{minutes['n_obs']:,}")]


def long_footer(span, statements, minutes):
    """Return the two note rows of the appendix table."""
    return [
        r"Windows up to 1 hour, cycles and circulating & \multicolumn{%d}{c}{as Table~\ref{tab:time_filt}} \\" % span,
        r"Closed share and longer windows & \multicolumn{%d}{c}{14:00 start vs ordinary weekdays} \\" % span,
    ]


# --- Main ---

def main():
    """Read time_filt_rd.json and write both tables."""
    results       = json.loads(config.intermediate("time_filt_rd.json").read_text())

    short_comment = [
        "Time filtration after Fed news, regression discontinuity across window start times",
        "(05_estimation/04_time_filt_rd.py). Windows up to 1 hour.",
    ]

    long_comment  = [
        "Time filtration, closed share and windows over 1 hour (05_estimation/04_time_filt_rd.py).",
        "These use the 14:00 start against ordinary weekdays.",
    ]

    latex.write_table(config.exhibit("tables/tbl_p_time_filt.tex"), short_comment,
                      table_lines(results, [CYCLES, CIRCULATING], SHORT_WINDOWS, short_footer))
    latex.write_table(config.exhibit("tables/tbl_p_time_filt_long.tex"), long_comment,
                      table_lines(results, [CYCLES, CIRCULATING, CLOSED], LONG_WINDOWS, long_footer))


if __name__ == "__main__":
    main()
