"""Size of the five-minute sample quoted in the paper's design footnote.

Inputs:  cpp/bins5.csv (columns network and bin_start are read)
Outputs: five_minute_sample.json, keys n_obs and n_days
Usage:   python 09_five_minute_sample.py

An observation is a five-minute bin of the wallet network whose bin one day and one week
earlier also hold transfers. Bins are placed on the New York clock.
The owner networks have the same bins, because bins writes a row for every bin with a transfer.
"""
import csv
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config

# --- Constants ---

SECONDS  = 300                              # bin width of 02_time_bins_cpp.sh's second run
NETWORK  = "wallet"                         # every network has the same bins
NEW_YORK = ZoneInfo("America/New_York")


# --- Compute ---

def wall_clock(start):
    """Return the New York date and the bin number of the day of a bin start in unix seconds."""
    t = datetime.fromtimestamp(start, timezone.utc).astimezone(NEW_YORK)
    return t.date(), (t.hour * 3600 + t.minute * 60 + t.second) // SECONDS


def count_sample(starts):
    """Return the number of bins with both lags and the number of their days."""
    bins = [wall_clock(start) for start in starts]
    seen = set(bins)
    kept = [(day, b) for day, b in bins
            if (day - timedelta(days=1), b) in seen and (day - timedelta(days=7), b) in seen]

    return len(kept), len({day for day, _ in kept})


# --- Load ---

def bin_starts(path):
    """Return the bin starts of the wallet network."""
    with open(path, newline="") as handle:
        return [int(row["bin_start"]) for row in csv.DictReader(handle) if row["network"] == NETWORK]


# --- Main ---

def main():
    """Count the five-minute sample and write five_minute_sample.json."""
    n_obs, n_days = count_sample(bin_starts(config.intermediate("cpp/bins5.csv")))

    with open(config.output("five_minute_sample.json"), "w") as handle:
        json.dump({"n_obs": n_obs, "n_days": n_days}, handle, indent=1)
    print(f"five-minute sample: {n_obs:,} observations on {n_days:,} days")


if __name__ == "__main__":
    main()
