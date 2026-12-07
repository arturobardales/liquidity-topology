"""Regression discontinuity at 14:00 on event days, estimated on the hourly networks.

Inputs:  the hourly network tables read by common/rd.py
Outputs: hourly_rd.json as results[net][outcome]["<group>|<bw>"] with stat, se, p, n, n_obs, n_days
         and results[net]["n_pool"], the number of ordinary weekdays in the comparison pool
Usage:   python 01_hourly_rd.py [outcomes] [nets]

Both arguments are comma-separated lists. By default all 12 outcomes and all three nets run.
TOPO_WORKERS sets the process count (default 8, 1 runs a single process).
Placebo inference and the one random stream per cell are described in docs/methods.md.
"""
import functools
import json
import multiprocessing
import os
import sys
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config
from common import fomc_calendar as cal
from common import rd

# --- Constants ---

NETS       = ["wallet", "rule", "class99all"]
BANDWIDTHS = (2, 3, 4, 6)  # hours on each side of 14:00, 3 is the main one
N_PLACEBO  = 2000          # random placebo day sets per cell


# --- Helpers ---

@functools.lru_cache(maxsize=None)
def cached_panel(net):
    """Return rd.panel(net), built once per process."""
    return rd.panel(net)


def draw_placebo_sets(rng, pool, n_events):
    """Draw N_PLACEBO random sets of n_events distinct ordinary weekdays."""
    return [rng.choice(pool, n_events, replace=False) for _ in range(N_PLACEBO)]


def cell_rng(net, outcome, bandwidth, group):
    """Return the random stream of one cell, seeded from the cell key."""
    return np.random.default_rng([0, zlib.crc32(f"{net}|{outcome}|{bandwidth}|{group}".encode())])


# --- Estimate ---

def estimate_cell(P, outcome, sample, bandwidth, events, pool, rng):
    """Return the stat, placebo p, placebo se and sample sizes for one cell."""
    # Estimate on the events, then on random sets of ordinary weekdays as the placebo distribution.
    design  = rd.RD(P, outcome, sample, bandwidth)
    stat    = design.tau(events)
    placebo = np.array([design.tau(s) for s in draw_placebo_sets(rng, pool, len(events))])
    return dict(stat=stat, p=float((np.abs(placebo) >= abs(stat)).mean()), se=float(placebo.std()),
                n=len(events), n_obs=design.n_obs, n_days=len(sample))


def run_unit(net, outcome):
    """Estimate one net and outcome over all bandwidths and groups."""
    P, days, pool    = cached_panel(net)
    cells_by_outcome = {}

    # Cells run in a fixed order, bandwidth then group, and each seeds its own stream.
    for bandwidth in BANDWIDTHS:
        for group, group_days in cal.GROUPS.items():
            # Events present in the panel, plus the ordinary weekdays as comparison days.
            events                                   = [d for d in group_days if d in days]
            sample                                   = sorted(set(pool) | set(events))
            cells_by_outcome[f"{group}|{bandwidth}"] = estimate_cell(
                P, outcome, sample, bandwidth, events, pool, cell_rng(net, outcome, bandwidth, group))

        # Progress line with the statistic and p of each group.
        line = " ".join(f"{g}: {cells_by_outcome[f'{g}|{bandwidth}']['stat']:+.4f} "
                        f"(p={cells_by_outcome[f'{g}|{bandwidth}']['p']:.3f})" for g in cal.GROUPS)
        print(net, outcome, bandwidth, line, flush=True)

    return cells_by_outcome


# --- Run and write ---

def run(nets, outcome_names, workers):
    """Run every net and outcome unit, in parallel when workers > 1, and return the result dict."""
    # One unit per net and outcome. Results do not depend on how units are scheduled.
    units = [(net, outcome) for net in nets for outcome in outcome_names]

    if workers > 1:
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            cells = pool.starmap(run_unit, units, chunksize=1)
    else:
        cells = [run_unit(*unit) for unit in units]

    # Collect the cells by net and outcome.
    results = {net: {"n_pool": len(cached_panel(net)[2])} for net in nets}
    for (net, outcome), unit_cells in zip(units, cells):
        results[net][outcome] = unit_cells
    return results


def main():
    """Parse the arguments, run the estimation and write hourly_rd.json."""
    outcome_names = sys.argv[1].split(",") if len(sys.argv) > 1 else rd.OUTCOMES
    nets          = sys.argv[2].split(",") if len(sys.argv) > 2 else NETS
    workers       = int(os.environ.get("TOPO_WORKERS", "8"))
    results       = run(nets, outcome_names, workers)
    with open(config.output("hourly_rd.json"), "w") as handle:
        json.dump(results, handle, indent=1)


if __name__ == "__main__":
    main()
