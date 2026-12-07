"""Retention of absorbed value in the hourly payment networks.

Inputs:  cpp/edges/<day>.bin, cpp/own.bin and cpp/user_c99all.bin
Outputs: hourly_conv.csv, columns network,bin_start,gross,retained (historical file name)
Usage:   python 05_hourly_retention.py [--days D1,D2] [--procs N]

Networks are wallet, rule owners and classifier owners, hours 08:00 to 19:00 New York time.
retained = 1 - re-released / absorbed, with the outflow taken from the next hour.
retained is NaN with no net receiver or no next hour. Definitions: docs/methods.md.
"""
import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, edges

# --- Constants ---

OUT_HOURS = range(8, 20)  # hours that get a row, hour 20 is read only as the "next" hour of 19
COLUMNS   = ["gross", "retained"]


# --- Helpers ---

def gross_value(sender, receiver, amount):
    """Return the total value in dollars summed over node pairs, or None if no distinct-node transfer."""
    keep     = sender != receiver
    sender   = sender[keep]
    receiver = receiver[keep]
    amount   = amount[keep]
    if len(amount) == 0:
        return None
    pair_key   = sender.astype(np.int64) << 32 | receiver
    _, inverse = np.unique(pair_key, return_inverse=True)
    return np.bincount(inverse, amount / 1e6).sum()


def net_flow(sender, receiver, amount):
    """Return (sorted node ids, net inflow in dollars of each node), transfers inside a node dropped."""
    keep     = sender != receiver
    sender   = sender[keep]
    receiver = receiver[keep]
    amount   = amount[keep] / 1e6
    # Net inflow of a node is its received minus its sent value.
    ids, local = np.unique(np.r_[sender, receiver], return_inverse=True)
    n          = len(sender)
    inflow     = np.bincount(local[n:], amount, len(ids))
    outflow    = np.bincount(local[:n], amount, len(ids))
    return ids, inflow - outflow


# --- Compute ---

def retained(current, following):
    """Return the share of the absorbed value of this hour that is not paid out in the next.

    current and following are (ids, net inflow) from net_flow, following is None if unobserved.
    """
    ids, net = current

    # Net receivers of this hour and the value they absorbed.
    receivers = net > 0
    if not receivers.any():
        return np.nan
    total = net[receivers].sum()
    if following is None:
        return np.nan
    next_ids, next_net = following

    # Match each receiver to its position in the next hour, if it appears there.
    position = np.searchsorted(next_ids, ids[receivers])
    if len(next_ids):
        position = np.minimum(position, len(next_ids) - 1)

    # Released value is the net outflow of the node in the next hour, capped by what it absorbed.
    released = np.zeros(receivers.sum())

    if len(next_ids):
        hit           = next_ids[position] == ids[receivers]
        released[hit] = np.maximum(-next_net[position[hit]], 0)

    return float(1 - np.minimum(net[receivers], released).sum() / total)


# --- Per-day driver ---

def hour_nodes(records, in_hour, owner):
    """Return (sender nodes, receiver nodes, amount) of the transfers in one hour, or None if empty."""
    if not in_hour.any():
        return None
    sender   = records["s"][in_hour]
    receiver = records["d"][in_hour]

    if owner is not None:
        sender   = np.asarray(owner[sender])
        receiver = np.asarray(owner[receiver])

    return sender, receiver, records["amt"][in_hour].astype(np.float64)


def one_day(day):
    """Return the CSV rows of all networks and hours 8 to 19 of one day."""
    records = edges.load_edges(day)
    maps    = edges.owner_maps()
    # One window per hour from 08:00 to 20:00, so hour 19 sees its next hour.
    starts = [edges.ny_hour_start(day, hour) for hour in range(OUT_HOURS.start, OUT_HOURS.stop + 1)]
    windows = [(records["ts"] >= t) & (records["ts"] < t + 3600) for t in starts]
    rows    = []

    for name, owner in maps.items():
        # Nodes of every hour window, None when the hour has no transfers.
        hours = [hour_nodes(records, window, owner) for window in windows]

        for i in range(len(OUT_HOURS)):
            if hours[i] is None:
                continue
            following = net_flow(*hours[i + 1]) if hours[i + 1] is not None else None
            gross     = gross_value(*hours[i])

            if gross is None:
                gross = np.nan
                share = np.nan
            else:
                share = retained(net_flow(*hours[i]), following)

            rows.append(",".join([name, str(starts[i]), f"{gross:.6g}", f"{share:.6g}"]))

    return rows


# --- Main ---

def main():
    """Compute the retention table for the chosen days and write hourly_conv.csv."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", default="", help="comma-separated days, default all")
    parser.add_argument("--procs", type=int, default=16)
    args = parser.parse_args()

    # Days are processed in parallel and written in input order.
    days = args.days.split(",") if args.days else edges.edge_days()

    with Pool(args.procs) as pool, open(config.output("hourly_conv.csv"), "w") as handle:
        handle.write("network,bin_start," + ",".join(COLUMNS) + "\n")

        for done, rows in enumerate(pool.imap(one_day, days, chunksize=2)):
            if rows:
                handle.write("\n".join(rows) + "\n")
            if done % 100 == 0:
                print(done, flush=True)

    print("done", flush=True)


if __name__ == "__main__":
    main()
