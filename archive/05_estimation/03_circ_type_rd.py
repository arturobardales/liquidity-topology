"""Regression discontinuity of circulation by endpoint type, wallet network.

Inputs:  circ_by_type.csv (intermediate) from 04_network_measures/06_circ_by_type.py
Outputs: circ_type_rd.json with n_pool, n and one entry per outcome with stat, se, p, n and n_obs
Usage:   python 03_circ_type_rd.py

The unit is one New York clock hour. The design is common/rd.py at bandwidth 3,
on the rate-only statements.
Outcomes run in the order of OUTCOMES and share one default_rng(0), so do not reorder them.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config
from common import fomc_calendar as cal
from common import rd

# --- Constants ---

# run order
OUTCOMES  = ["circ", "circ_cc", "circ_cs", "circ_ss", "circ_hh", "circ_ho", "circ_oo"]
# hours on each side of 14:00
BANDWIDTH = 3
# random placebo day sets per outcome
N_PLACEBO = 2000


# --- Load ---

def read_panel():
    """Return P[(day, hour)] -> outcome shares of gross, for hours with positive gross."""
    panel = {}

    with open(config.intermediate("circ_by_type.csv")) as handle:
        for row in csv.DictReader(handle):
            gross = float(row["G"])
            if gross > 0:
                panel[(row["day"], int(row["hour"]))] = {v: float(row[v]) / gross for v in OUTCOMES}

    return panel


# --- Main ---

def main():
    """Estimate every outcome and write circ_type_rd.json."""
    panel = read_panel()

    # Event days, and the ordinary weekdays that serve as comparison days.
    days   = sorted({day for day, _ in panel})
    pool   = [d for d in days if cal.is_ordinary_weekday(d)]
    events = [d for d in cal.GROUPS["rate_only"] if d in days]
    sample = sorted(set(pool) | set(events))

    # Estimate each outcome, with placebo days drawn from the shared stream.
    rng     = np.random.default_rng(0)
    results = {"n_pool": len(pool), "n": len(events)}

    for outcome in OUTCOMES:
        design           = rd.RD(panel, outcome, sample, BANDWIDTH)
        stat             = design.tau(events)
        placebo          = np.array([design.tau(rng.choice(pool, len(events), replace=False))
                                     for _ in range(N_PLACEBO)])
        results[outcome] = dict(stat=stat, se=float(placebo.std()),
                                p = float((np.abs(placebo) >= abs(stat)).mean()),
                                n = len(events), n_obs=design.n_obs)
        print(outcome, f"{stat:+.4f} ({placebo.std():.4f}) p={results[outcome]['p']:.3f}", flush=True)

    # --- Write ---
    with open(config.output("circ_type_rd.json"), "w") as handle:
        json.dump(results, handle, indent=1)


if __name__ == "__main__":
    main()
