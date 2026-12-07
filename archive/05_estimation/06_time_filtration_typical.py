"""Typical curve of the time filtration on plain days.

Inputs:  time_filtration.csv (intermediate) from 04_network_measures/07_time_filtration.py
Outputs: time_filtration.json as {"typical": {net: {D: {share, closed, b1_closed, n}}}}
Usage:   python 06_time_filtration_typical.py

The sample is the 12:00 anchor on days that are neither an FOMC meeting nor a minutes release.
share = C*(D)/G(D), closed = C*(D)/C*(240) and b1_closed = b1(D)/b1(240).
Each entry is the median over days and n is the number of days. Failed or empty windows are dropped.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config
from common import fomc_calendar as cal

# --- Constants ---

NETS   = ("rule", "class99all")
ANCHOR = 12  # New York anchor hour of the typical curve


# --- Compute ---

def typical_curve(path):
    """Return {net: {D: {share, closed, b1_closed, n}}} for the table at path."""
    # Keep windows with a solved program and positive gross value.
    table          = pd.read_csv(path, dtype={"day": str})
    table          = table[(table.lp_failed == 0) & (table.gross > 0)].copy()
    table["share"] = table.circ / table.gross

    # Compare each window with the 240-minute window of the same day, net and anchor.
    top = table[table.D == 240].set_index(["day", "net", "anchor"])
    table = table.join(top[["circ", "b1"]].rename(columns={"circ": "c240", "b1": "b240"}),
                       on=["day", "net", "anchor"])
    table["closed"]    = table.circ / table.c240
    table["b1_closed"] = table.b1 / table.b240

    # Plain days are those that are neither FOMC meetings nor minutes releases.
    event_days = set(cal.FOMC) | set(cal.MINUTES_RELEASED.values())
    plain      = {d for d in table.day.unique() if d not in event_days}

    # Median over days for each net and window length.
    curve = {}

    for net in NETS:
        sample     = table[(table.net == net) & (table.anchor == ANCHOR) & table.day.isin(plain)]
        curve[net] = {int(window): {c: float(group[c].median()) for c in ("share", "closed", "b1_closed")}
                      | {"n": int(len(group))} for window, group in sample.groupby("D")}

    return curve


# --- Main ---

def main():
    """Compute the typical curve and write time_filtration.json."""
    with open(config.output("time_filtration.json"), "w") as handle:
        json.dump({"typical": typical_curve(config.intermediate("time_filtration.csv"))}, handle, indent=1)


if __name__ == "__main__":
    main()
