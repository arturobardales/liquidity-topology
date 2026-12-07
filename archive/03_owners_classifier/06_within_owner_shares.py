"""Share of transfers and of value that move between addresses of the same owner.

Inputs:  owner/day=*/*.parquet (columns amt, internal) from 04_rule_owner_transfers.py
         owner_c99all/_stats.csv from 05_classifier_score_cluster_cpp.sh
Outputs: $OUT_DIR/within_owner_shares.json, {"rule": {"transfers", "value"}, "class99all": {...}}
Usage:   python 06_within_owner_shares.py

Shares are fractions in [0, 1] over all days from 2020-01-01 to 2026-07-18.
The stats file has no header and the columns day, rows, internal_rows, value, internal_value.
A repeated day keeps its last line.
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, duck


# --- Constants ---

FIRST_DAY     = "2020-01-01"  # first and last day of the analysis window, both included
LAST_DAY      = "2026-07-18"
STATS_COLUMNS = ["day", "rows", "internal_rows", "value", "internal_value"]


# --- Classifier owner shares ---

def load_stats(path):
    """Read the headerless stats file, keep the last line of every day and sort by day."""
    table = pd.read_csv(path, header=None, names=STATS_COLUMNS, dtype={"day": str})
    return table.drop_duplicates("day", keep="last").sort_values("day").reset_index(drop=True)


def class_shares(path):
    """Return the within-owner shares of transfers and value from the stats file."""
    table = load_stats(path)
    table = table[(table.day >= FIRST_DAY) & (table.day <= LAST_DAY)]
    return {"transfers": float(table.internal_rows.sum() / table.rows.sum()),
            "value": float(table.internal_value.sum() / table.value.sum())}


# --- Rule owner shares ---

def day_files(owner_dir):
    """Return the parquet files of the owner transfers between the first and last day."""
    files = []

    for folder in sorted(Path(owner_dir).glob("day=*")):
        if FIRST_DAY <= folder.name[4:] <= LAST_DAY:
            files.extend(sorted(str(name) for name in folder.glob("*.parquet")))

    return files


def rule_shares(owner_dir, temp_dir):
    """Return the within-owner shares of transfers and value from the owner transfer files."""
    # DuckDB scan with memory_limit 40GB and 8 threads, spilling under the output directory.
    Path(temp_dir).mkdir(parents=True, exist_ok=True)
    con = duck.connect(temp_dir, "40GB", 8, preserve_insertion_order=True)

    rows, internal_rows, value, internal_value = con.execute(
        "SELECT count(*), count(*) FILTER (WHERE internal), sum(amt), "
        "sum(amt) FILTER (WHERE internal) FROM read_parquet(?)",
        [day_files(owner_dir)]).fetchone()

    return {"transfers": float(internal_rows / rows), "value": float(internal_value / value)}


# --- Main ---

def main():
    """Compute both share pairs and write within_owner_shares.json."""
    result = {"rule": rule_shares(config.intermediate("owner"), config.OUT_DIR / "duck_tmp_shares"),
              "class99all": class_shares(config.intermediate("owner_c99all/_stats.csv"))}
    with open(config.output("within_owner_shares.json"), "w") as handle:
        json.dump(result, handle, indent=1)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
