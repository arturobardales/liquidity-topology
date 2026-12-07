"""Circulation split by the type of the edge's two endpoints.

Inputs:  cpp/edges/<day>.bin and fedwire/custodial.bin
Outputs: circ_by_type.csv, columns day,hour,G,circ,circ_cc,circ_cs,circ_ss,circ_hh,circ_ho,circ_oo
Usage:   python 06_circ_by_type.py [--days D1,D2] [--procs N]

Weekdays from 2021-01-01, hours 08:00 to 19:00 New York time, wallet network, values in dollars.
G is gross value and circ the maximum circulation, split by endpoint type.
Types are custodial or self-custody (c, s) and hub or other (h, o). Definitions: docs/methods.md.
"""
import argparse
import sys
from datetime import date
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, edges, network

# --- Constants ---

HOURS     = range(8, 20)  # New York clock hours 08 to 19
FIRST_DAY = "2021-01-01"  # start of the comparison pool
HUB_COUNT = 100           # number of largest nodes by gross value that count as hubs
# cc/cs/ss are custodial-custodial, mixed and self-self. hh/ho/oo are the same for hubs and others.
COLUMNS        = ["G", "circ", "circ_cc", "circ_cs", "circ_ss", "circ_hh", "circ_ho", "circ_oo"]
custodial_flag = None  # per-process memory map of fedwire/custodial.bin, opened on first use


# --- Compute ---


def hour_row(sender, receiver, amount, custodial):
    """Return the COLUMNS values of one hour's wallet network."""
    # Sum the transfers by (sender, receiver) pair.
    pair_key              = sender.astype(np.int64) << 32 | receiver
    unique_pairs, inverse = np.unique(pair_key, return_inverse=True)
    w                     = np.bincount(inverse, amount)
    pair_sender           = (unique_pairs >> 32).astype(np.int64)
    pair_receiver         = (unique_pairs & 0xffffffff).astype(np.int64)

    # Relabel the nodes 0..V-1.
    ids, local = np.unique(np.concatenate([pair_sender, pair_receiver]), return_inverse=True)
    x          = local[:len(pair_sender)]
    y          = local[len(pair_sender):]
    V          = len(ids)

    # Endpoint types: custodial flag from the file, hubs from the gross value of each node.
    sender_custodial                            = np.asarray(custodial[pair_sender]).astype(bool)
    receiver_custodial                          = np.asarray(custodial[pair_receiver]).astype(bool)
    gross_by_node                               = np.bincount(x, w, V) + np.bincount(y, w, V)
    hub                                         = np.zeros(V, bool)
    hub[np.argsort(-gross_by_node)[:HUB_COUNT]] = True
    sender_hub                                  = hub[x]
    receiver_hub                                = hub[y]

    # Circulation flow on the edges inside SCCs, zero elsewhere.
    inside, labels, _ = network.scc_edges(x, y, V, np.arange(len(w)))
    _, inside_flow, _ = network.max_circ(x, y, w, inside, labels)
    flow              = np.zeros(len(w))
    flow[inside]      = np.nan_to_num(inside_flow)

    # Sum the flow by endpoint type. XOR picks the mixed edges.
    return [
        w.sum(),
        flow.sum(),
        flow[sender_custodial & receiver_custodial].sum(),
        flow[sender_custodial ^ receiver_custodial].sum(),
        flow[~sender_custodial & ~receiver_custodial].sum(),
        flow[sender_hub & receiver_hub].sum(),
        flow[sender_hub ^ receiver_hub].sum(),
        flow[~sender_hub & ~receiver_hub].sum(),
    ]


# --- Per-day driver ---

def one_day(day):
    """Return the CSV rows of all hours of one day."""
    global custodial_flag
    # Open the flag file once per worker process.
    if custodial_flag is None:
        custodial_flag = np.memmap(config.intermediate("fedwire/custodial.bin"), np.uint8, "r")

    # Weekdays from FIRST_DAY only.
    if date.fromisoformat(day).weekday() >= 5 or day < FIRST_DAY:
        return []
    records = edges.load_edges(day)
    rows    = []

    for hour in HOURS:
        start = edges.ny_hour_start(day, hour)
        # Edges of this New York hour, self transfers dropped.
        keep = (records["ts"] >= start) & (records["ts"] < start + 3600) & (records["s"] != records["d"])
        if not keep.any():
            continue
        values = hour_row(records["s"][keep], records["d"][keep], records["amt"][keep] / 1e6, custodial_flag)
        rows.append(",".join([day, str(hour)] + [f"{value:.6g}" for value in values]))

    return rows


# --- Main ---

def main():
    """Compute the circulation split of the chosen days and write circ_by_type.csv."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", default="", help="comma-separated days, default all")
    parser.add_argument("--procs", type=int, default=16)
    args = parser.parse_args()

    # Days are processed in parallel and written in input order.
    days = args.days.split(",") if args.days else edges.edge_days()

    with Pool(args.procs) as pool, open(config.output("circ_by_type.csv"), "w") as handle:
        handle.write("day,hour," + ",".join(COLUMNS) + "\n")

        for rows in pool.imap(one_day, days, chunksize=4):
            if rows:
                handle.write("\n".join(rows) + "\n")

    print("done", flush=True)


if __name__ == "__main__":
    main()
