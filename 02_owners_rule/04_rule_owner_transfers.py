"""Owner-level daily transfers for the deposit-address owner map.

Inputs:  transfers/day=YYYY-MM-DD/part.parquet (01_extract/02_consolidate_days.py)
         owner_map.parquet (01_rule_owner_map.py)
Outputs: $OUT_DIR/owner/day=D/*.parquet  amt, internal (both ends have the same owner)
         $OUT_DIR/done/apply_YYYY-MM  marker written last: transfers, internal
Usage:   python 04_rule_owner_transfers.py [month prefix ...]

A prefix such as 2024 or 2024-03 selects months, no argument runs all. A done marker skips a month.
06_within_owner_shares.py sums amt with and without internal.
"""
import glob
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, duck


# --- Constants ---

# DuckDB resources. It streams the 154 million row map and spills joins to disk.
DUCK_MEM     = "40GB"
DUCK_THREADS = 8


# --- Helpers ---

def connect(map_file, temp_dir):
    """Return a DuckDB connection with settings applied and a view map(addr, owner).

    Addresses not in the map are their own owner, see the coalesce in apply_month().
    """
    con = duck.connect(temp_dir, DUCK_MEM, DUCK_THREADS)
    con.execute(f"CREATE VIEW map AS SELECT addr, owner FROM read_parquet('{map_file}')")

    return con


def copy_partitioned(con, select_sql, out_dir, month):
    """Write a query's rows to out_dir/day=D/m<month>_<i>.parquet."""
    con.execute(f"""
        COPY ({select_sql})
        TO '{out_dir}' (FORMAT parquet, COMPRESSION zstd, PARTITION_BY (day),
                        OVERWRITE_OR_IGNORE, FILENAME_PATTERN 'm{month}_{{i}}')
    """)


# --- One month ---

def apply_month(con, transfers_dir, owner_dir, month):
    """Write the owner transfers of one month.

    Return (transfers, internal), the counts for the done marker.
    """
    # Remove files of an interrupted earlier attempt.
    # They would duplicate rows in the rewrite.
    for path in glob.glob(f"{owner_dir}/day=*/m{month}_*"):
        os.remove(path)

    # Owner transfers.
    # Each end takes its owner from the map, or is its own owner when unmapped.
    con.execute(f"""
        CREATE OR REPLACE TABLE o AS
        SELECT t.amt,
               coalesce(ms.owner, t.src) = coalesce(md.owner, t.dst) AS internal,
               CAST(t.ts AS DATE) AS day
        FROM read_parquet('{transfers_dir}/day={month}-*/part.parquet') t
        LEFT JOIN map ms ON t.src = ms.addr
        LEFT JOIN map md ON t.dst = md.addr
    """)

    copy_partitioned(con, "SELECT amt, internal, day FROM o", owner_dir, month)

    # Counts for the done marker.
    transfers, internal = con.execute(
        "SELECT count(*), sum(CASE WHEN internal THEN 1 ELSE 0 END) FROM o").fetchone()
    return transfers, internal


# --- Main ---

def main():
    """Run the owner transfer step for the selected months."""
    transfers_dir = config.intermediate("transfers")
    map_file      = config.intermediate("owner_map.parquet")
    owner_dir     = config.OUT_DIR / "owner"
    done_dir      = config.OUT_DIR / "done"
    done_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = str(config.OUT_DIR / "duck_tmp")
    con      = connect(map_file, temp_dir)

    # Months present, as YYYY-MM (folder names are day=YYYY-MM-DD).
    months = sorted({os.path.basename(path)[4:11] for path in glob.glob(f"{transfers_dir}/day=*")})
    if len(sys.argv) > 1:
        months = [month for month in months if any(month.startswith(prefix) for prefix in sys.argv[1:])]

    for month in months:
        marker = done_dir / f"apply_{month}"
        if marker.exists():
            continue
        start_time          = time.time()
        transfers, internal = apply_month(con, transfers_dir, owner_dir, month)
        # The done marker is written last.
        marker.write_text(f"{transfers} {internal}\n")
        print(f"{month}: {transfers:,} transfers, {internal:,} internal, "
              f"{time.time() - start_time:.0f}s", flush=True)


if __name__ == "__main__":
    main()
