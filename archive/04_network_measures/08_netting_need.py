"""Liquidity need under netting windows.

Inputs:  cpp/edges/<day>.bin, cpp/own.bin and cpp/user_c99all.bin
Outputs: netting_need.csv, columns day,network,gross and need_W for W = 1, 60, 300, 3600, 14400,
         86400
Usage:   python 08_netting_need.py [--days D1,D2] [--procs N]

Per UTC day and network (wallet, rule owners, classifier owners), values in dollars.
gross is the need if every payment were prefunded. need_W is the need with batches of W seconds.
W = 1 is real-time settlement and W = 86400 is end-of-day netting. Definitions: docs/methods.md.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, edges

# --- Constants ---

# Netting batch lengths in seconds, one second to one day.
WINDOWS         = [1, 60, 300, 3600, 14400, 86400]
SECONDS_PER_DAY = 86400


# --- Compute ---

def need(V, a, b, raw, sec):
    """Return the liquidity need of every node in integer micro-dollars.

    Payment i goes from node a[i] to node b[i] with amount raw[i] at batch number sec[i].
    The need of a node is the largest cumulative net debit at the end of any batch.
    With no payments every node needs nothing.
    """
    if len(a) == 0:
        return np.zeros(V, np.int64)
    # Two signed entries per payment: a debit at the sender and a credit at the receiver.
    node  = np.concatenate([a, b])
    batch = np.concatenate([sec, sec])
    delta = np.concatenate([-raw, raw])

    # Sort by node, then batch.
    order = np.lexsort((batch, node))
    node  = node[order]
    batch = batch[order]
    delta = delta[order]

    # Net the entries of each (node, batch) group.
    new_group    = np.empty(len(node), bool)
    new_group[0] = True
    np.not_equal(node[1:], node[:-1], out=new_group[1:])
    new_group[1:] |= batch[1:] != batch[:-1]
    group_id  = np.cumsum(new_group) - 1
    group_sum = np.zeros(group_id[-1] + 1, np.int64)
    np.add.at(group_sum, group_id, delta)
    group_node = node[new_group]

    # Running balance within each node, restarting at its first batch.
    # The need is the deepest debit.
    cumulative  = np.cumsum(group_sum)
    new_node    = np.empty(len(group_node), bool)
    new_node[0] = True
    np.not_equal(group_node[1:], group_node[:-1], out=new_node[1:])
    node_start = np.flatnonzero(new_node)
    counts     = np.diff(np.append(node_start, len(group_node)))
    running = cumulative - np.repeat((cumulative - group_sum)[node_start], counts)
    lowest                         = np.minimum.reduceat(running, node_start)
    result                         = np.zeros(V, np.int64)
    result[group_node[node_start]] = np.maximum(0, -lowest)
    return result


# --- Per-day driver ---

def one_day(day):
    """Return the CSV rows of the three networks of one day."""
    records = edges.load_edges(day)
    rows    = []
    if len(records) == 0:
        return rows
    # Batches are counted from the start of the UTC day.
    day_start = int(records["ts"].min()) // SECONDS_PER_DAY * SECONDS_PER_DAY

    for network, owner in edges.owner_maps().items():
        if owner is None:
            sender, receiver = records["s"], records["d"]
        else:
            sender   = np.asarray(owner[records["s"]])
            receiver = np.asarray(owner[records["d"]])

        # Drop transfers inside a node.
        keep     = sender != receiver
        sender   = sender[keep]
        receiver = receiver[keep]
        raw      = records["amt"][keep]
        seconds  = records["ts"][keep].astype(np.int64) - day_start

        # Relabel the nodes 0..V-1.
        ids, local = np.unique(np.concatenate([sender, receiver]), return_inverse=True)
        count      = len(sender)
        fields     = [day, network, f"{raw.sum() / 1e6:.6g}"]

        # Timestamps are floored to the window, so transfers in one batch settle together.
        for window in WINDOWS:
            total = need(len(ids), local[:count], local[count:], raw, seconds // window).sum()
            fields.append(f"{total / 1e6:.6g}")

        rows.append(",".join(fields))

    return rows


# --- Main ---

def main():
    """Compute the netting need of the chosen days and write netting_need.csv."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", default="", help="comma-separated days, default all")
    parser.add_argument("--procs", type=int, default=16)
    args = parser.parse_args()
    days = args.days.split(",") if args.days else edges.edge_days()

    # Days are processed in parallel and written in input order.
    header = "day,network,gross," + ",".join(f"need_{window}" for window in WINDOWS)

    with Pool(args.procs) as pool, open(config.output("netting_need.csv"), "w") as handle:
        handle.write(header + "\n")

        for done, rows in enumerate(pool.imap(one_day, days, chunksize=2)):
            if rows:
                handle.write("\n".join(rows) + "\n")
            if done % 200 == 0:
                print(done, flush=True)

    print("done", flush=True)


if __name__ == "__main__":
    main()
