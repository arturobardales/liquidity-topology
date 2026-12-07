"""Hour-by-hour event-study coefficients around rate-only statements and minutes releases.

Inputs:  the hourly tables read by common/rd.py (bins60.csv, hourly_circ.csv, hourly_ph.csv,
         hourly_conv.csv)
Outputs: p_fomc_hourly.csv (coefficients and bands by hour)
         fig_fomc_hourly_rd.json (coefficient and placebo p by hour)
Usage:   python 07_fomc_hourly_event_study.py

Outcome is the circulating share, hours 08:00 to 19:00 New York, event days plus ordinary weekdays.
The model is y = day effect + weekday-by-hour effect + sum over k != 13 of beta_k Event 1[h=k].
Groups are the rate-only statements (meet) and the minutes releases (min), one random stream each.
"""
import json
import sys
import zlib
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config
from common import fomc_calendar as cal
from common import rd

# --- Constants ---

# New York clock hours 08 to 19
HOURS          = list(range(8, 20))
# hour whose coefficient is fixed at zero, the last hour before the 14:00 news
REFERENCE_HOUR = 13
OTHER_HOURS    = [h for h in HOURS if h != REFERENCE_HOUR]
# run order, which does not affect the streams
NETS           = ("wallet", "rule", "class99all")
# (column label, fomc_calendar group)
GROUPS         = (("meet", "rate_only"), ("min", "minutes"))
# random placebo day sets per net and group
DRAWS          = 2000


# --- Design ---

def cell_design(P, days, pool, group_key):
    """Return the event days and the stacked design (y, day index, weekday-hour index, hours, days) of one cell."""
    events    = [d for d in cal.GROUPS[group_key] if d in days]
    sample    = sorted(set(pool) | set(events))
    rows      = [(d, h) for d in sample for h in HOURS
                 if (d, h) in P and np.isfinite(P[(d, h)].get("circ_share", np.nan))]
    y         = np.array([P[r]["circ_share"] for r in rows])
    row_days  = np.array([r[0] for r in rows])
    row_hours = np.array([r[1] for r in rows])
    return events, y, row_days, row_hours


# --- Estimate ---

def make_beta(y, row_days, row_hours):
    """Return a function that maps a set of event days to the 12 hourly coefficients."""
    # Remove day and weekday-by-hour effects from the outcome once.
    day_index    = np.unique(row_days, return_inverse=True)[1]
    weekday_hour = np.unique([f"{date.fromisoformat(d).weekday()}|{x}" for d, x in zip(row_days, row_hours)],
                             return_inverse=True)[1]
    weights      = np.ones(len(y))
    y_tilde      = rd.wdemean(y[:, None], [day_index, weekday_hour], weights)[:, 0]

    # One dummy per hour other than the reference, interacted below with the event flag.
    dummies = np.column_stack([(row_hours == k).astype(float) for k in OTHER_HOURS])
    split   = REFERENCE_HOUR - HOURS[0]

    def beta(event_set):
        """Return the coefficients by hour for the given event days, zero at the reference hour."""
        flag = np.isin(row_days, list(event_set)).astype(float)
        X    = rd.wdemean(dummies * flag[:, None], [day_index, weekday_hour], weights)
        b    = np.linalg.lstsq(X, y_tilde, rcond=None)[0]
        return np.concatenate([b[:split], [0.0], b[split:]])

    return beta


# --- Main ---

def main():
    """Run all nets and groups, then write the CSV and the placebo JSON."""
    columns = {"hour": np.array(HOURS, float)}
    placebo = {}

    # Each net and group has its own random stream, seeded from the pair.
    # So the order does not matter.
    for net in NETS:
        P, days, pool = rd.panel(net)

        for label, group_key in GROUPS:
            rng = np.random.default_rng([0, zlib.crc32(f"{net}|{group_key}".encode())])
            events, y, row_days, row_hours = cell_design(P, days, pool, group_key)
            beta                           = make_beta(y, row_days, row_hours)
            b0                             = beta(events)

            # Placebo coefficients from random sets of ordinary weekdays.
            sims = np.array([beta(rng.choice(pool, len(events), replace=False)) for _ in range(DRAWS)])
            columns[f"{net}_{label}"]                                  = b0
            placebo.setdefault(net, {})[label]                         = {
                str(h): [float(b0[i]), float((np.abs(sims[:, i]) >= abs(b0[i])).mean())]
                for i, h in enumerate(HOURS) if h != REFERENCE_HOUR}
            columns[f"{net}_{label}_lo"], columns[f"{net}_{label}_hi"] = np.percentile(sims, [5, 95], 0)
            print(net, label, " ".join(f"{h}:{v:+.4f}" for h, v in zip(HOURS, b0)), flush=True)

    # --- Write ---
    with open(config.output("fig_fomc_hourly_rd.json"), "w") as handle:
        json.dump(placebo, handle, indent=1)
    names = list(columns)

    with open(config.output("p_fomc_hourly.csv"), "w") as handle:
        handle.write(",".join(names) + "\n")
        for i in range(len(HOURS)):
            handle.write(",".join(f"{columns[n][i]:.5g}" for n in names) + "\n")


if __name__ == "__main__":
    main()
