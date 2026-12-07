"""Regression discontinuity in time around 14:00 on the hourly networks.

Inputs:  cpp/bins60.csv, hourly_circ.csv, hourly_ph.csv and hourly_conv.csv via config.intermediate
Outputs: wdemean, RD, outcomes, panel and OUTCOMES
Usage:   from common import rd, then P, days, pool = rd.panel("rule")
         and rd.RD(P, "circ_share", S, 3).tau(events)

The unit is one network in one clock hour. The design and model are described in docs/methods.md.
tau is the jump at 14:00 on event days beyond the usual pattern of ordinary days.
"""
import csv
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np

from common import config
from common import fomc_calendar as cal

# --- Constants ---

NY         = ZoneInfo("America/New_York")
EVENT_HOUR = 14  # hour of the Fed news, the cutoff of the running variable

# Outcome names, in the order of the tables.
OUTCOMES = ["circ_share", "log_circ", "relay_share", "log_relay", "absorb_share", "log_absorb",
            "log_value", "log_payments", "log_b1", "b1_robust", "b1_birth_med",
            "circ_robust_share", "circ_surv4", "retained"]

# --- Load the hourly tables ---

# Input table name -> file under the intermediate folder.
_TABLE_FILES = {"bins": "cpp/bins60.csv", "circ": "hourly_circ.csv",
                "ph": "hourly_ph.csv", "conv": "hourly_conv.csv"}
_tables      = {}  # cache of the tables read so far


def _read_table(rel):
    """Read a CSV into a dict keyed by (network, bin_start)."""
    with open(config.intermediate(rel)) as handle:
        return {(row.get("network", ""), row["bin_start"]): row for row in csv.DictReader(handle)}


def _table(name):
    """Return the named input table, reading it once."""
    if name not in _tables:
        _tables[name] = _read_table(_TABLE_FILES[name])
    return _tables[name]


def _num(text):
    """Convert a CSV field to float, with empty and nan fields as NaN."""
    return float(text) if text not in ("", "nan") else np.nan


# --- Outcomes and panel ---

def outcomes(net, bin_start):
    """Return the outcome dict of one network-hour, or None when bins60 or circulation is missing."""
    bins_row = _table("bins").get((net, bin_start))
    circ_row = _table("circ").get((net, bin_start))
    if not (bins_row and circ_row):
        return None
    # Liquidity decomposition outcomes from hourly_circ and bins60.
    gross      = _num(circ_row["gross"])
    eta        = _num(circ_row["eta"])
    circ       = _num(circ_row["circ"])
    circ_share = circ / gross if gross > 0 else np.nan

    out        = {
        "log_value":    np.log(max(_num(bins_row["value"]), 1e-6)),
        "log_payments": np.log(max(_num(bins_row["payments"]), 1)),
        "circ_share":   circ_share,
        "relay_share":  eta - circ_share,
        "absorb_share": 1 - eta,
        "log_circ":     np.log1p(circ),
        "log_relay":    np.log1p(max((eta - circ_share) * gross, 0)),
        "log_absorb":   np.log1p(max((1 - eta) * gross, 0)),
    }

    # Cycle outcomes from hourly_ph, when the hour is there.
    ph_row = _table("ph").get((net, bin_start))

    if ph_row:
        ph_gross = _num(ph_row["gross"])
        ph_circ  = _num(ph_row["circ"])
        circ_q4  = _num(ph_row["circ_q4"])

        out.update(
            log_b1            = np.log1p(_num(ph_row["b1"])),
            b1_robust         = _num(ph_row["b1_robust"]),
            b1_birth_med      = _num(ph_row["b1_birth_med"]),
            circ_robust_share = circ_q4 / ph_gross if ph_gross > 0 else np.nan,
            circ_surv4        = circ_q4 / ph_circ if ph_circ > 0 else np.nan,
        )

    # Retention from hourly_conv, when the hour is there.
    conv_row = _table("conv").get((net, bin_start))
    if conv_row:
        out.update(retained=_num(conv_row["retained"]))
    return out


def panel(net):
    """Return (P, days, pool) with P[(date, hour)] -> outcomes for New York hours 8-19.

    pool is the list of ordinary weekdays that serve as comparison days.
    """
    # New York hours 8 to 19 of the chosen network.
    P = {}

    for (network, bin_start) in _table("circ"):
        if network != net:
            continue
        local = datetime.fromtimestamp(int(bin_start), timezone.utc).astimezone(NY)

        if 8 <= local.hour < 20:
            row = outcomes(net, bin_start)
            if row:
                P[(local.date().isoformat(), local.hour)] = row

    # Comparison days are the ordinary weekdays.
    days = sorted({day for day, _ in P})
    pool = [day for day in days if cal.is_ordinary_weekday(day)]
    return P, days, pool


# --- Regression discontinuity design ---

def wdemean(M, groups, w, tol=1e-11, maxit=1000):
    """Remove weighted group means from the columns of M by alternating projections."""
    M = np.array(M, float, copy=True)

    # Weight sum of each group value, floored to avoid division by zero.
    weight_sums = [np.maximum(np.bincount(g, w), 1e-300) for g in groups]

    for _ in range(maxit):
        largest_change = 0.0

        for g, sums in zip(groups, weight_sums):
            means = np.stack([np.bincount(g, w * M[:, j], len(sums)) / sums
                              for j in range(M.shape[1])], 1)[g]
            M -= means
            largest_change = max(largest_change, float(np.abs(means).max()))

        if largest_change < tol:
            break

    return M


class RD:
    """Design for one outcome y, bandwidth h and day sample S, with tau(evset) the RD coefficient."""

    def __init__(self, P, y, S, h):
        """Build the weighted, demeaned design from the panel P for the days in S."""
        # Rows are the day-hours inside the bandwidth with a finite outcome (NaN != NaN).
        hours = list(range(EVENT_HOUR - h, EVENT_HOUR + h))
        rows  = [(d, hr) for d in S for hr in hours
                 if (d, hr) in P and P[(d, hr)].get(y, np.nan) == P[(d, hr)].get(y, np.nan)]

        self.n_obs = len(rows)
        values     = np.array([P[r][y] for r in rows])
        self.dd    = np.array([r[0] for r in rows])
        hour       = np.array([r[1] for r in rows])

        # Running variable, post indicator and triangular weights.
        self.m    = hour + 0.5 - EVENT_HOUR
        self.post = (self.m > 0).astype(float)
        self.w    = 1 - np.abs(self.m) / h

        # Fixed effect indices, then the outcome net of them.
        self.di      = np.unique(self.dd, return_inverse=True)[1]
        weekday_hour = [f"{date.fromisoformat(d).weekday()}|{x}" for d, x in zip(self.dd, hour)]
        self.wh      = np.unique(weekday_hour, return_inverse=True)[1]
        self.yt      = wdemean(values[:, None], [self.di, self.wh], self.w)[:, 0]

    def tau(self, evset):
        """Return the jump coefficient for the event days in evset."""
        # Event-day regressors net of the fixed effects, then weighted least squares.
        event      = np.isin(self.dd, list(evset)).astype(float)
        regressors = np.column_stack([event * self.post, event * self.m, event * self.m * self.post])
        X          = wdemean(regressors, [self.di, self.wh], self.w)
        XtW        = X.T * self.w
        return float(np.linalg.solve(XtW @ X, XtW @ self.yt)[0])
