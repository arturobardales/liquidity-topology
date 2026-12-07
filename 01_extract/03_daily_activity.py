"""Daily activity table from the daily transfers, one parquet file per month.

Inputs:  $OUT_DIR/transfers/day=YYYY-MM-DD/part.parquet from 02_consolidate_days.py
Outputs: $OUT_DIR/metrics/activity/month=YYYY-MM.parquet, one row per UTC day
         columns day, payments, value_usd
Usage:   python 03_daily_activity.py [--month YYYY or YYYY-MM]

Without --month every month is built. A month whose output exists is skipped.
"""
import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, duck


# --- Constants ---

MEMORY_LIMIT = "40GB"  # DuckDB memory cap, a month has about 70 million rows
THREADS      = 8       # DuckDB worker threads

# Reads the view t (one month of transfers).
ACTIVITY_SQL = """
    -- Payments and value per day.
    SELECT day, count(*) AS payments, sum(amt) / 1e6 AS value_usd
    FROM t GROUP BY day ORDER BY day"""


# --- Helpers ---

def months_available(transfers_dir):
    """Return the sorted YYYY-MM strings that have at least one day folder."""
    return sorted({folder.name[4:11] for folder in Path(transfers_dir).glob("day=*")})


# --- Build and write ---

def build_month(con, transfers_dir, month, out_dir):
    """Write the activity file of one month unless it exists. Return True if it was written."""
    target = Path(out_dir) / f"month={month}.parquet"
    if target.exists():
        return False
    start_time = time.time()

    # Expose the month as the view t, then write the aggregate to a temporary file first.
    con.execute(f"""CREATE OR REPLACE VIEW t AS
        SELECT amt, CAST(ts AS DATE) AS day
        FROM read_parquet('{transfers_dir}/day={month}-*/part.parquet')""")
    con.execute(f"COPY ({ACTIVITY_SQL}) TO '{target}.tmp' (FORMAT parquet, COMPRESSION zstd)")
    os.replace(f"{target}.tmp", target)
    print(f"{month} activity: {time.time() - start_time:.0f}s", flush=True)

    return True


def main():
    """Build the activity table for the requested months."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--month", default="", help="year or month prefix such as 2021 or 2021-03")
    options = parser.parse_args()

    transfers_dir = config.intermediate("transfers")
    out_dir       = config.OUT_DIR / "metrics" / "activity"
    out_dir.mkdir(parents=True, exist_ok=True)

    temp_dir = config.OUT_DIR / "duck_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duck.connect(temp_dir, MEMORY_LIMIT, THREADS)

    # One month at a time.
    for month in months_available(transfers_dir):
        if month.startswith(options.month):
            build_month(con, transfers_dir, month, out_dir)


if __name__ == "__main__":
    main()
