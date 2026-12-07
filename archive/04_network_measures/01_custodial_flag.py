"""Custodial flag per address.

Inputs:  cpp/own.bin, the rule owner id of every address id
Outputs: fedwire/custodial.bin, one uint8 per address id, 1 if the owner has at least two addresses
Usage:   python 01_custodial_flag.py [--days D1,D2] [--procs N]

The folder name fedwire is historical and later steps look for the file there.
--days and --procs are accepted for a uniform interface and have no effect.
The file is written under a temporary name and renamed, so a reader never sees a partial file.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config


# --- Compute ---

def custodial_flag(owner):
    """Return a uint8 array that is 1 where the address's owner holds at least two addresses."""
    # size[o] is the number of addresses owned by owner o.
    size = np.bincount(owner)
    return (size[owner] >= 2).astype(np.uint8)


# --- Main ---

def main():
    """Write the custodial flag file and print the share of flagged addresses."""
    # Options exist only so every stage 04 script takes the same arguments.
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--days", default="", help="ignored")
    parser.add_argument("--procs", type=int, default=1, help="ignored")
    parser.parse_args()

    # Load: one owner id per address id.
    owner = np.memmap(config.intermediate("cpp/own.bin"), np.uint32, "r")

    # Compute: flag every address whose owner holds two or more addresses.
    flag = custodial_flag(owner)

    # Write: to a temporary name first and then rename, so a reader never sees a partial file.
    target    = config.output("fedwire/custodial.bin")
    temporary = target.with_name(target.name + ".tmp")
    flag.tofile(temporary)
    os.replace(temporary, target)
    print("custodial share of addresses", float(flag.mean()), flush=True)


if __name__ == "__main__":
    main()
