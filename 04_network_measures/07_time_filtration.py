"""Time filtration of directed cycles.

Inputs:  cpp/edges/<day>.bin, cpp/own.bin and cpp/user_c99all.bin
Outputs: time_filtration.csv, columns day,net,anchor,D,gross,b1,circ,lp_failed
Usage:   python 07_time_filtration.py [--days D1,D2] [--procs N] [--anchors 12,14]
             [--windows 5,15,30,60,120,240] [--out time_filtration.csv]

G(D) holds every transfer in [anchor, anchor + D minutes), New York time, so windows are nested.
Weekdays from 2021 only, values in dollars, networks rule and classifier owners.
The anchor check uses --anchors 11,13,15,16 --windows 5,15,30,60 --out time_filtration_anchors.csv.
"""
import argparse
import csv
import sys
from datetime import date
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, edges, network

# --- Constants ---

FIRST_DAY       = "2021-01-01"          # start of the comparison pool
DEFAULT_ANCHORS = "12,14"               # New York anchor hours
DEFAULT_WINDOWS = "5,15,30,60,120,240"  # window lengths D in minutes
HEADER          = ["day", "net", "anchor", "D", "gross", "b1", "circ", "lp_failed"]
settings        = {}                    # anchors and windows, set once per worker process


# --- Helpers ---


def init_worker(anchors, windows):
    """Store the anchors and windows in the worker process."""
    settings["anchors"] = anchors
    settings["windows"] = windows


# --- Compute ---

def window_row(day, net, anchor, window, sender, receiver, amount):
    """Return the output row of one window of one network."""
    if len(amount) == 0:
        return [day, net, anchor, window, 0, 0, 0, 0]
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

    # Cycles live inside strongly connected components.
    inside, labels, b1 = network.scc_edges(x, y, len(ids), np.arange(len(w)))
    circ, _, failed    = network.max_circ(x, y, w, inside, labels)
    return [day, net, anchor, window, w.sum(), b1, circ, failed]


# --- Per-day driver ---

def one_day(day):
    """Return the rows of both owner networks, all anchors and all windows of one day."""
    if date.fromisoformat(day).weekday() >= 5 or day < FIRST_DAY:
        return []
    records = edges.load_edges(day)
    rows    = []

    # Map addresses to owners, one network at a time.
    for net, owner in edges.owner_maps(include_wallet=False).items():
        sender_owner   = np.asarray(owner[records["s"]])
        receiver_owner = np.asarray(owner[records["d"]])

        for anchor in settings["anchors"]:
            start = edges.ny_hour_start(day, anchor)

            for window in settings["windows"]:
                # Transfers inside the window between distinct owners.
                keep = (records["ts"] >= start) & (records["ts"] < start + 60 * window) & (sender_owner != receiver_owner)
                rows.append(window_row(day, net, anchor, window, sender_owner[keep], receiver_owner[keep], records["amt"][keep]))

    return rows


# --- Main ---

def main():
    """Compute the time filtration of the chosen days and write the CSV."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", default="", help="comma-separated days, default all")
    parser.add_argument("--procs", type=int, default=8)
    parser.add_argument("--anchors", default=DEFAULT_ANCHORS, help="comma-separated anchor hours in New York time")
    parser.add_argument("--windows", default=DEFAULT_WINDOWS, help="comma-separated window lengths in minutes")
    parser.add_argument("--out", default="time_filtration.csv", help="output file name")
    args = parser.parse_args()

    # Days are processed in parallel and written in input order.
    days    = args.days.split(",") if args.days else edges.edge_days()
    anchors = [int(item) for item in args.anchors.split(",")]
    windows = [int(item) for item in args.windows.split(",")]

    with Pool(args.procs, initializer=init_worker, initargs=(anchors, windows)) as pool:
        with open(config.output(args.out), "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(HEADER)

            for done, rows in enumerate(pool.imap(one_day, days, chunksize=1)):
                writer.writerows(rows)
                handle.flush()
                if done % 50 == 0:
                    print(done, len(days), flush=True)

    print("done", flush=True)


if __name__ == "__main__":
    main()
