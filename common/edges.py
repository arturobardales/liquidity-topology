"""Readers for the binary edge files and owner maps.

Inputs:  cpp/edges/<day>.bin, cpp/own.bin and cpp/user_c99all.bin under the daily folder
Outputs: EDGE_DTYPE, edge_days, load_edges, owner_maps and ny_hour_start
Usage:   from common import edges, then edges.load_edges("2024-09-18")

An owner map gives one node id per address id. The network "wallet" has no map.
Each address is then its own node.
"""
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np

from common import config

# --- Constants ---

NY = ZoneInfo("America/New_York")
# One edge record: sender id, receiver id, unix time, padding,
# amount in micro-units (dollars x 1e6).
EDGE_DTYPE = np.dtype([("s", "<u4"), ("d", "<u4"), ("ts", "<u4"), ("pad", "<u4"), ("amt", "<i8")])
# Network name -> owner map file under the daily folder.
OWNER_FILES = {"rule": "cpp/own.bin", "class99all": "cpp/user_c99all.bin"}


# --- Readers ---

def edge_days():
    """Return the sorted list of days that have an edge file."""
    folder = config.intermediate("cpp/edges")
    return sorted(path.stem for path in folder.glob("*.bin"))


def load_edges(day):
    """Return the edge records of one UTC day as a structured array."""
    path = config.intermediate(f"cpp/edges/{day}.bin")
    return np.fromfile(path, dtype=EDGE_DTYPE)


def owner_maps(include_wallet=True):
    """Return network name -> memory-mapped owner map, with None for wallet nodes."""
    maps = {}
    if include_wallet:
        maps["wallet"] = None
    for name, rel in OWNER_FILES.items():
        maps[name] = np.memmap(config.intermediate(rel), np.uint32, "r")
    return maps


# --- Time ---

def ny_hour_start(day, hour):
    """Return the unix second at which the given New York hour of a calendar day starts."""
    date  = datetime.fromisoformat(day).date()
    start = datetime(date.year, date.month, date.day, hour, tzinfo=NY)
    return int(start.astimezone(timezone.utc).timestamp())
