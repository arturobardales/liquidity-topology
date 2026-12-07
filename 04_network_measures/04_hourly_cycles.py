"""Directed cycle homology and persistent circulation of the hourly payment networks.

Inputs:  cpp/edges/<day>.bin, cpp/own.bin and cpp/user_c99all.bin
Outputs: hourly_ph.csv, columns network,bin_start,gross,b1,b1_robust,b1_birth_med,circ,circ_q4
Usage:   python 04_hourly_cycles.py [--days D1,D2] [--procs N]

Networks are wallet, rule owners and classifier owners, hours 08:00 to 19:00 New York time.
b1 is the directed Betti number, circ_q4 the circulation of edges of at least $10k.
An hour without transfers between distinct nodes gets NaN values. Definitions: docs/methods.md.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, edges, network

# --- Constants ---

HOURS = range(8, 20)  # New York clock hours 08 to 19
# Value thresholds q in dollars. A filtration step keeps the edges with w >= q.
BETTI_LEVELS = [0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6]
CIRC_LEVELS  = [0, 1e4]  # thresholds at which the circulation is computed
COLUMNS      = ["gross", "b1", "b1_robust", "b1_birth_med", "circ", "circ_q4"]


# --- Helpers ---

def half_level(levels, values):
    """Return the log10 level at which values fall to half of values[0].

    values decrease in level and values[0] belongs to q = 0, which is placed at log10 = 0.
    The level is interpolated linearly in log10 between grid points.
    """
    first = values[0]
    if not np.isfinite(first) or first <= 0:
        return np.nan
    logs = [0.0] + [np.log10(q) for q in levels[1:]]

    for k in range(1, len(values)):
        if not np.isfinite(values[k]):
            return np.nan

        if values[k] <= first / 2:
            before, after = values[k - 1], values[k]
            fraction      = (before - first / 2) / (before - after) if before > after else 1.0
            return logs[k - 1] + (logs[k] - logs[k - 1]) * fraction

    return logs[-1]


def kept_edges(w, level):
    """Return the indices of edges with value of at least level."""
    return np.flatnonzero(w >= level) if level else np.arange(len(w))


# --- Compute ---

def window_metrics(sender, receiver, amount):
    """Return the dict of COLUMNS for one hour's network."""
    out = {name: np.nan for name in COLUMNS}

    # Drop transfers inside a node.
    keep     = sender != receiver
    sender   = sender[keep]
    receiver = receiver[keep]
    amount   = amount[keep]
    if len(amount) == 0:
        return out

    # Sum the transfers by (sender, receiver) pair, w in dollars.
    pair_key              = sender.astype(np.int64) << 32 | receiver
    unique_pairs, inverse = np.unique(pair_key, return_inverse=True)
    w                     = np.bincount(inverse, amount / 1e6)
    pair_sender           = (unique_pairs >> 32).astype(np.int64)
    pair_receiver         = (unique_pairs & 0xffffffff).astype(np.int64)

    # Relabel the nodes 0..V-1.
    ids, local   = np.unique(np.concatenate([pair_sender, pair_receiver]), return_inverse=True)
    x            = local[:len(pair_sender)]
    y            = local[len(pair_sender):]
    V            = len(ids)
    out["gross"] = w.sum()

    # Betti number of the subgraph kept at each value level.
    betti = []

    for level in BETTI_LEVELS:
        _, _, b1 = network.scc_edges(x, y, V, kept_edges(w, level))
        betti.append(b1)

    out["b1"]           = betti[0]
    out["b1_robust"]    = betti[BETTI_LEVELS.index(1e4)] / betti[0] if betti[0] > 0 else np.nan
    out["b1_birth_med"] = half_level(BETTI_LEVELS, np.array(betti, float))

    # Maximum circulation of the SCC edges kept at each circulation level.
    circulation = []

    for level in CIRC_LEVELS:
        keep_index        = kept_edges(w, level)
        inside, labels, _ = network.scc_edges(x, y, V, keep_index)
        total, _, _       = network.max_circ(x, y, w, keep_index[inside], labels)
        circulation.append(total)

    out["circ"]    = circulation[0]
    out["circ_q4"] = circulation[1]
    return out


# --- Per-day driver ---

def one_day(day):
    """Return the CSV rows of all networks and hours of one day."""
    records = edges.load_edges(day)
    maps    = edges.owner_maps()
    rows    = []

    for hour in HOURS:
        start = edges.ny_hour_start(day, hour)
        # Select the edges of this New York hour.
        in_hour  = (records["ts"] >= start) & (records["ts"] < start + 3600)
        sender   = records["s"][in_hour]
        receiver = records["d"][in_hour]
        amount   = records["amt"][in_hour].astype(np.float64)

        # One row per network. A None owner map means every address is its own node.
        for name, owner in maps.items():
            if owner is None:
                nodes = (sender, receiver)
            else:
                nodes = (np.asarray(owner[sender]), np.asarray(owner[receiver]))

            result = window_metrics(np.asarray(nodes[0]), np.asarray(nodes[1]), amount)
            rows.append(",".join([name, str(start)] + [f"{result[c]:.6g}" for c in COLUMNS]))

    return rows


# --- Main ---

def main():
    """Compute the hourly table for the chosen days and write hourly_ph.csv."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", default="", help="comma-separated days, default all")
    parser.add_argument("--procs", type=int, default=16)
    args = parser.parse_args()

    # Days are processed in parallel and written in input order.
    days = args.days.split(",") if args.days else edges.edge_days()

    with Pool(args.procs) as pool, open(config.output("hourly_ph.csv"), "w") as handle:
        handle.write("network,bin_start," + ",".join(COLUMNS) + "\n")

        for done, rows in enumerate(pool.imap(one_day, days, chunksize=2)):
            handle.write("\n".join(rows) + "\n")
            if done % 100 == 0:
                print(done, flush=True)

    print("done", flush=True)


if __name__ == "__main__":
    main()
