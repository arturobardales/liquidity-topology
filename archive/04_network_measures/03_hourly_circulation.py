"""Hourly liquidity decomposition of the payment networks.

Inputs:  cpp/edges/<day>.bin, cpp/own.bin and cpp/user_c99all.bin
Outputs: hourly_circ.csv, columns network,bin_start,gross,eta,scc_value,circ,lp_failed
Usage:   python 03_hourly_circulation.py [--days D1,D2] [--procs N]

Networks are wallet, rule owners and classifier owners, hours 08:00 to 19:00 New York time.
gross is total value, eta = 1 - positive net inflows / gross, scc_value is the value inside SCCs.
circ is the exact maximum circulation, NaN with lp_failed > 0 if a component fails every attempt.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy.sparse.csgraph import connected_components

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, edges

# --- Constants ---

HOURS = range(8, 20)  # New York clock hours 08 to 19, the window of the study
# Retries of the linear program as (capacity scale, solver).
# They are $1,000 units, then $1m units, then interior point.
LP_ATTEMPTS = ((1e3, "highs"), (1e6, "highs"), (1e3, "highs-ipm"))
HEADER      = "network,bin_start,gross,eta,scc_value,circ,lp_failed"


# --- Compute ---

def component_circulation(x, y, w, edge_index):
    """Return (circulation, failed edge count) of one strongly connected component."""
    m = len(edge_index)

    # Node-edge incidence matrix of the component: +1 at the sender, -1 at the receiver.
    nodes, node_index = np.unique(np.concatenate([x[edge_index], y[edge_index]]), return_inverse=True)
    n                 = len(nodes)
    rows              = np.r_[node_index[:m], node_index[m:]]
    cols              = np.r_[np.arange(m), np.arange(m)]
    incidence = sp.coo_matrix((np.r_[np.ones(m), -np.ones(m)], (rows, cols)), shape=(n, m)).tocsr()

    # Maximise the flow subject to conservation at every node and flow <= value on every edge.
    for scale, method in LP_ATTEMPTS:
        bounds = np.c_[np.zeros(m), w[edge_index] / scale]
        result = linprog(-np.ones(m), A_eq=incidence, b_eq=np.zeros(n), bounds=bounds, method=method)
        if result.status == 0:
            return -result.fun * scale, 0

    return 0.0, m


def measure(sender, receiver, amount):
    """Return (gross, eta, scc_value, circ, lp_failed) of one hour's network."""
    # Drop transfers inside a node.
    keep     = sender != receiver
    sender   = sender[keep]
    receiver = receiver[keep]
    amount   = amount[keep]
    if len(amount) == 0:
        return 0.0, np.nan, 0.0, 0.0, 0

    # Sum the transfers by (sender, receiver) pair, w in dollars.
    pair_key              = sender.astype(np.int64) << 32 | receiver
    unique_pairs, inverse = np.unique(pair_key, return_inverse=True)
    w                     = np.bincount(inverse, amount / 1e6)
    pair_sender           = (unique_pairs >> 32).astype(np.int64)
    pair_receiver         = (unique_pairs & 0xffffffff).astype(np.int64)

    # Relabel the nodes 0..V-1.
    ids, local = np.unique(np.concatenate([pair_sender, pair_receiver]), return_inverse=True)
    x          = local[:len(pair_sender)]
    y          = local[len(pair_sender):]
    V          = len(ids)

    # Gross value and eta from the net inflow of each node.
    gross = w.sum()
    net   = np.bincount(y, w, V) - np.bincount(x, w, V)
    eta   = 1 - net[net > 0].sum() / gross

    # Edges inside strongly connected components carry the circulation.
    adjacency = sp.coo_matrix((np.ones(len(x)), (x, y)), shape=(V, V)).tocsr()
    _, labels = connected_components(adjacency, directed=True, connection="strong")
    inside    = labels[x] == labels[y]

    circ   = 0.0
    failed = 0

    if inside.any():
        # Group the inside edges by component.
        # Solve one program per component of two or more edges.
        edge_index = np.flatnonzero(inside)
        component  = labels[x[edge_index]]
        order      = np.argsort(component, kind="stable")
        edge_index = edge_index[order]
        component  = component[order]
        starts     = np.flatnonzero(np.r_[True, component[1:] != component[:-1]])
        ends       = np.r_[starts[1:], len(edge_index)]

        for first, last in zip(starts, ends):
            members = edge_index[first:last]
            if len(members) < 2:
                continue
            value, lost = component_circulation(x, y, w, members)
            circ += value
            failed += lost

    return gross, eta, w[inside].sum(), (circ if failed == 0 else np.nan), failed


# --- Per-day driver ---

def one_day(day):
    """Return the CSV rows of all networks and hours of one day."""
    records = edges.load_edges(day)
    maps    = edges.owner_maps()
    rows    = []

    for hour in HOURS:
        # Select the edges of this New York hour.
        start   = edges.ny_hour_start(day, hour)
        in_hour = (records["ts"] >= start) & (records["ts"] < start + 3600)
        if not in_hour.any():
            continue
        sender   = records["s"][in_hour]
        receiver = records["d"][in_hour]
        amount   = records["amt"][in_hour].astype(np.float64)

        # One row per network. A None owner map means every address is its own node.
        for network, owner in maps.items():
            if owner is None:
                nodes = (sender, receiver)
            else:
                nodes = (owner[sender], owner[receiver])

            gross, eta, scc, circ, failed = measure(np.asarray(nodes[0]), np.asarray(nodes[1]), amount)
            rows.append(f"{network},{start},{gross:.6g},{eta:.6g},{scc:.6g},{circ:.6g},{failed}")

    return rows


# --- Main ---

def main():
    """Compute the hourly table for the chosen days and write hourly_circ.csv."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", default="", help="comma-separated days, default all")
    parser.add_argument("--procs", type=int, default=16)
    args = parser.parse_args()

    # Days are processed in parallel and written in input order.
    days = args.days.split(",") if args.days else edges.edge_days()

    with Pool(args.procs) as pool, open(config.output("hourly_circ.csv"), "w") as handle:
        handle.write(HEADER + "\n")

        for done, rows in enumerate(pool.imap(one_day, days, chunksize=4)):
            if rows:
                handle.write("\n".join(rows) + "\n")
            if done % 200 == 0:
                print(done, flush=True)

    print("done", flush=True)


if __name__ == "__main__":
    main()
