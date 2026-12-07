"""Path configuration shared by all release scripts.

Inputs:  environment variables TOPO_DATA_DIR, TOPO_OUT_DIR, TOPO_PAPER_DIR, TOPO_OVERWRITE
Outputs: the path constants and the helpers raw, intermediate, output and exhibit
Usage:   from common import config, then config.intermediate("hourly_rd.json")

Defaults are DATA_DIR = <release>/../data, OUT_DIR = DATA_DIR/daily and PAPER_DIR = <release>/paper.
Readers use intermediate(), which prefers OUT_DIR. Writers use output().
output() refuses to replace a file unless TOPO_OVERWRITE=1.
"""
import os
from pathlib import Path

# --- Constants ---

CODE_DIR  = Path(__file__).resolve().parents[1]
DATA_DIR  = Path(os.environ.get("TOPO_DATA_DIR") or CODE_DIR.parent / "data")
OUT_DIR   = Path(os.environ.get("TOPO_OUT_DIR") or DATA_DIR / "daily")
PAPER_DIR = Path(os.environ.get("TOPO_PAPER_DIR") or CODE_DIR / "paper")


# --- Path helpers ---

def raw(rel):
    """Return the path of a raw input under DATA_DIR."""
    return DATA_DIR / rel


def intermediate(rel):
    """Return the overlay read path, OUT_DIR first and DATA_DIR/daily second."""
    primary = OUT_DIR / rel
    if primary.exists():
        return primary
    return DATA_DIR / "daily" / rel


def output(rel):
    """Return a write path under OUT_DIR and create parents.

    Raises FileExistsError if the file exists and TOPO_OVERWRITE is not 1.
    """
    path = OUT_DIR / rel
    if path.exists() and os.environ.get("TOPO_OVERWRITE") != "1":
        raise FileExistsError(f"{path} exists, set TOPO_OVERWRITE=1 to replace it")
    path.parent.mkdir(parents=True, exist_ok=True)

    return path


def exhibit(rel):
    """Return a write path under PAPER_DIR and create parents. May overwrite."""
    path = PAPER_DIR / rel
    path.parent.mkdir(parents=True, exist_ok=True)

    return path
