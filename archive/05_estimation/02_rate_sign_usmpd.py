"""Pooled RD with policy-surprise interactions on the rate-only FOMC days since 2021.

Inputs:  fred/DGS2.csv, surprises/usmpd/USMPD.xlsx and surprises/usmpd/mps_zip/mps.csv (raw data)
         and the tables read by common/rd.py
Outputs: rate_sign_usmpd.json keyed "<measure>|<net>|<outcome>"
         with n, tau, abs, signed, se_perm, p_perm, mean_abs_s
Usage:   python 02_rate_sign_usmpd.py

The RD design of common/rd.py (bandwidth 3) adds |s| and s on event days after 14:00.
The paper uses mps_me. The loop order (nets, then measures) fixes the random stream, so keep it.
See docs/methods.md.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config
from common import fomc_calendar as cal
from common import rd

# --- Constants ---

NETS      = ("rule", "class99all", "wallet")  # run order, which fixes the random stream
OUTCOMES  = ["log_b1", "circ_share", "log_circ", "b1_robust", "retained"]
BANDWIDTH = 3                                 # hours on each side of 14:00
N_PERM    = 2000                              # permutations of the surprises per measure and net


# --- Load the surprise measures, all in basis points ---

def read_two_year_yields():
    """Return the DGS2 series as a date -> percent dict and the sorted date list."""
    with open(config.raw("fred/DGS2.csv")) as handle:
        yields = {r["observation_date"]: float(r["DGS2"])
                  for r in csv.DictReader(handle) if r["DGS2"] not in ("", ".")}

    return yields, sorted(yields)


def make_d2y():
    """Return a function giving the change in the two-year yield since the previous day, in bp."""
    yields, dates = read_two_year_yields()

    def d2y(day):
        """Return the one-day change at day in bp, NaN for the first date or a missing day."""
        position = dates.index(day) if day in yields else None
        if not position:
            return np.nan
        return (yields[day] - yields[dates[position - 1]]) * 100

    return d2y


def sheet_lookup(frame, column):
    """Return a date -> bp getter for a column of a USMPD sheet."""
    values = {d.date().isoformat(): 100 * v
              for d, v in zip(pd.to_datetime(frame["Date"]), frame[column]) if np.isfinite(v)}
    return values.get


def mps_lookup(rows, column):
    """Return a date -> bp getter for a column of mps.csv."""
    return {r["Date"]: 100 * _to_float(r[column]) for r in rows}.get


def _to_float(text):
    """Convert an mps.csv field to float, NA and empty as NaN."""
    return float(text) if text not in ("NA", "") else np.nan


def make_measures():
    """Return the ordered dict of surprise measures, each a getter from date to bp or None.

    d2y         close-to-close two-year yield change
    mps_stmt    policy surprise, statement window
    ust2y_stmt  two-year Treasury yield change, statement window
    mps_me      policy surprise, statement and press conference
    ust2y_me    two-year Treasury yield change, statement and press conference
    The measures other than mps_me are kept so that the random stream of the permutations is unchanged.
    """
    usmpd      = config.raw("surprises/usmpd")
    statements = pd.read_excel(usmpd / "USMPD.xlsx", "Statements")
    events     = pd.read_excel(usmpd / "USMPD.xlsx", "Monetary Events")
    with open(usmpd / "mps_zip/mps.csv") as handle:
        mps_rows = list(csv.DictReader(handle))
    return {"d2y": make_d2y(),
            "mps_stmt":   mps_lookup(mps_rows, "STMT"),
            "ust2y_stmt": sheet_lookup(statements, "UST2Y"),
            "mps_me":     mps_lookup(mps_rows, "ME"),
            "ust2y_me":   sheet_lookup(events, "UST2Y")}


def report_missing(measures, sample_days):
    """Print the sample days each measure misses and its correlation with d2y."""
    d2y = measures["d2y"]

    for name, getter in measures.items():
        missing = [d for d in sample_days if getter(d) is None or not np.isfinite(getter(d))]
        kept    = [d for d in sample_days if d not in missing]
        corr    = np.corrcoef([getter(d) for d in kept], [d2y(d) for d in kept])[0, 1].round(2)
        print(name, "missing", missing, "corr with d2y", corr, flush=True)


# --- Estimate ---

def estimate(P, outcome, sample, events, surprises, perms):
    """Return the result dict of one cell: the RD jump, |s| and s terms and their permutation SEs."""
    # Base design: the RD regressors on event days.
    design         = rd.RD(P, outcome, sample, BANDWIDTH)
    m, post, w, dd = design.m, design.post, design.w, design.dd
    event          = np.isin(dd, events).astype(float)
    # Position of each design row's day in the event list, -1 for ordinary days.
    index          = {d: i for i, d in enumerate(events)}
    position       = np.array([index.get(d, -1) for d in dd])
    surprise_array = np.array([surprises[d] for d in events])

    def demean(M):
        """Weighted-demean the columns of M on the design's date and weekday-hour effects."""
        return rd.wdemean(M, [design.di, design.wh], w)

    base = demean(np.column_stack([event * post, event * m, event * m * post]))

    def fit(s):
        """Return the coefficients when event day i has surprise s[i]."""
        by_row = np.where(position >= 0, s[np.maximum(position, 0)], 0.0)
        X      = np.column_stack([base, demean(np.column_stack([event * post * np.abs(by_row),
                                                                event * post * by_row]))])
        XtW    = X.T * w
        return np.linalg.solve(XtW @ X, XtW @ design.yt)

    # Fit with the true surprises, then with permuted ones for the permutation SEs and p-values.
    coef     = fit(surprise_array)
    permuted = np.array([fit(surprise_array[p])[3:] for p in perms])
    p_perm   = [float((np.abs(permuted[:, j]) >= abs(coef[3 + j])).mean()) for j in range(2)]
    result   = dict(n=len(events), tau=float(coef[0]), abs=float(coef[3]), signed=float(coef[4]),
                    se_perm=list(map(float, permuted.std(0))), p_perm=p_perm,
                    mean_abs_s=float(np.abs(surprise_array).mean()))

    print(f"{outcome:11s} n={len(events)} |s| {10 * coef[3]:+.4f}/10bp "
          f"(se {10 * permuted[:, 0].std():.4f}, p {p_perm[0]:.3f})  s {10 * coef[4]:+.4f} "
          f"(p {p_perm[1]:.3f})", flush=True)

    return result


# --- Main ---

def main():
    """Run every net and measure in order and write rate_sign_usmpd.json."""
    measures    = make_measures()
    sample_days = cal.GROUPS["rate_only"]
    rng         = np.random.default_rng(0)
    results     = {}

    report_missing(measures, sample_days)

    # One permutation set per net and measure, shared by all outcomes.
    for net in NETS:
        P, days, pool = rd.panel(net)

        for name, getter in measures.items():
            surprises = {d: getter(d) for d in sample_days if d in days and getter(d) is not None}
            events    = sorted(d for d, v in surprises.items() if np.isfinite(v))
            sample    = sorted(set(pool) | set(events))
            perms     = [rng.permutation(len(events)) for _ in range(N_PERM)]

            for outcome in OUTCOMES:
                print(name, net, end=" ")
                results[f"{name}|{net}|{outcome}"] = estimate(P, outcome, sample, events,
                                                              surprises, perms)

    with open(config.output("rate_sign_usmpd.json"), "w") as handle:
        json.dump(results, handle, indent=1)


if __name__ == "__main__":
    main()
