"""Regression discontinuity of the time filtration after Fed news.

Inputs:  time_filtration.csv (anchors 12, 14) and time_filtration_anchors.csv (anchors 11, 13,
         15, 16), intermediate, from 04_network_measures/07_time_filtration.py
Outputs: time_filt_rd.json keyed "<net>|<statistic>|<group>|<window>"
         with stat, se, p, n, n_obs, design
Usage:   python 04_time_filt_rd.py

Statistics are log(1 + b1), the circulating share C*(D)/W(D) and the closed share C*(D)/C*(240).
Each net and group has its own random stream. Window designs are described in docs/methods.md.
"""
import csv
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

# window lengths D in minutes
WINDOWS    = [5, 15, 30, 60, 120, 240]
NETS       = ["rule", "class99all"]
# output name -> fomc_calendar group
GROUPS     = {"statements": "rate_only", "minutes": "minutes"}
STATISTICS = ("log_b1", "share", "closed")
# hours on each side of 14:00 for the RD across anchors
BANDWIDTH  = 3
# random placebo day sets per net and group
N_PLACEBO  = 2000


# --- Load ---

def read_windows():
    """Return raw[(net, day, anchor, D)] -> (gross, b1, circ) from both input files."""
    raw = {}

    for name in ("time_filtration.csv", "time_filtration_anchors.csv"):
        with open(config.intermediate(name)) as handle:
            for row in csv.DictReader(handle):
                key      = (row["net"], row["day"], int(row["anchor"]), int(row["D"]))
                raw[key] = (float(row["gross"]), float(row["b1"]), float(row["circ"]))

    return raw


# --- Build the panels ---

def build_panel(raw, net):
    """Return P[(day, anchor)] -> log_b1_D, share_D and closed_D for one net."""
    # Log b1 and circulating share of each window.
    panel = {}

    for (n, day, anchor, window), (gross, b1, circ) in raw.items():
        if n != net:
            continue
        cell                     = panel.setdefault((day, anchor), {})
        cell[f"log_b1_{window}"] = np.log1p(b1)
        cell[f"share_{window}"]  = circ / gross if gross > 0 else np.nan

    # Closed share: circulation of the window relative to the 240-minute window.
    for (day, anchor), cell in panel.items():
        top = raw.get((net, day, anchor, 240))

        for window in WINDOWS:
            this = raw.get((net, day, anchor, window))
            if top and this and top[2] > 0:
                cell[f"closed_{window}"] = this[2] / top[2]

    return panel


# --- Estimate ---

def anchor14_tau(panel, sample, outcome):
    """Return (tau function, n_obs) for the 14:00 anchor design, or None without data."""
    kept = [d for d in sample if (d, 14) in panel and np.isfinite(panel[(d, 14)].get(outcome, np.nan))]
    if not kept:
        return None
    values = np.array([panel[(d, 14)][outcome] for d in kept])

    # Weekday and calendar week (Monday-based, counted from 2019-12-30) effects.
    weekday   = np.unique([date.fromisoformat(d).weekday() for d in kept], return_inverse=True)[1]
    week      = np.unique([(date.fromisoformat(d) - date(2019, 12, 30)).days // 7 for d in kept],
                          return_inverse=True)[1]
    ones      = np.ones(len(values))
    demeaned  = rd.wdemean(values[:, None], [weekday, week], ones)[:, 0]
    kept_days = np.array(kept)

    def tau(event_days):
        """Return the event coefficient of the 14:00 anchor regression."""
        event = rd.wdemean(np.isin(kept_days, list(event_days)).astype(float)[:, None],
                           [weekday, week], ones)[:, 0]
        return float(event @ demeaned / (event @ event))

    return tau, len(values)


def group_rng(net, group_key):
    """Return the random stream of one net and event group, seeded from their key."""
    return np.random.default_rng([0, zlib.crc32(f"{net}|{group_key}".encode())])


def estimate_net(raw, net, results):
    """Estimate every group, window and statistic for one net and add them to results."""
    panel = build_panel(raw, net)

    # Event days and ordinary weekdays as the comparison pool.
    days = sorted({d for d, _ in panel})
    pool = [d for d in days if cal.is_ordinary_weekday(d)]

    for group, group_key in GROUPS.items():
        events = [d for d in cal.GROUPS[group_key] if d in days]
        sample = sorted(set(pool) | set(events))

        # Placebo sets are drawn once per group and reused by every window and statistic.
        rng  = group_rng(net, group_key)
        sets = [rng.choice(pool, len(events), replace=False) for _ in range(N_PLACEBO)]

        for window in WINDOWS:
            for statistic in STATISTICS:
                outcome = f"{statistic}_{window}"

                # RD across anchors for short windows, 14:00 anchor design otherwise.
                if window <= 60 and statistic != "closed":
                    design  = rd.RD(panel, outcome, sample, BANDWIDTH)
                    stat    = design.tau(events)
                    placebo = np.array([design.tau(s) for s in sets])
                    kind    = "rd"
                    n_obs   = design.n_obs
                else:
                    fitted = anchor14_tau(panel, sample, outcome)
                    if fitted is None:
                        continue
                    tau, n_obs = fitted
                    stat       = tau(events)
                    placebo    = np.array([tau(s) for s in sets])
                    kind       = "anchor14"

                cell          = f"{net}|{statistic}|{group}|{window}"
                results[cell] = dict(stat=stat, se=float(placebo.std()),
                                    p = float((np.abs(placebo) >= abs(stat)).mean()),
                                    n = len(events), n_obs=n_obs, design=kind)
                print(net, group, window, statistic, kind,
                      f"{stat:+.4f} (p {results[cell]['p']:.3f})", flush=True)


# --- Main ---

def main():
    """Run both nets and write time_filt_rd.json."""
    raw     = read_windows()
    results = {}
    for net in NETS:
        estimate_net(raw, net, results)
    with open(config.output("time_filt_rd.json"), "w") as handle:
        json.dump(results, handle, indent=1)


if __name__ == "__main__":
    main()
