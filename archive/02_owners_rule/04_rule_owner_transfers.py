"""Owner-level daily transfers and merged payments for the deposit-address owner map.

Inputs:  transfers/day=YYYY-MM-DD/part.parquet (01_extract/02_consolidate_days.py)
         owner_map.parquet (01_rule_owner_map.py)
Outputs: $OUT_DIR/owner/day=D/*.parquet  tid, ts, src, dst, src_owner, dst_owner, amt, usdc,
         internal
         $OUT_DIR/payments/day=D/*.parquet  pid, ts_first, ts_last, src_owner, dst_owner, amt,
         n_transfers
         $OUT_DIR/payment_map/day=D/*.parquet  tid, pid (internal transfers get pid = -1)
         $OUT_DIR/done/apply_YYYY-MM  marker written last: transfers, internal, payments
Usage:   python 04_rule_owner_transfers.py [month prefix ...]

A prefix such as 2024 or 2024-03 selects months, no argument runs all. A done marker skips a month.
APPLY_MEM, APPLY_THREADS and APPLY_TMP override DuckDB. Parallel runs need separate APPLY_TMP.
Payment rules are in docs/methods.md.
"""
import glob
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, duck


# --- Constants ---

# Payment merging: consecutive transfers of one (src_owner, dst_owner) pair less than this far
# apart are one payment. Bursts are split at month boundaries.
GAP_MINUTES = 10
GAP_US      = GAP_MINUTES * 60 * 1_000_000

# Payment ids: pid = (months since PID_BASE_YEAR-01) * PID_MONTH_STRIDE + rank of the payment in
# the month, so pids are unique across months.
PID_BASE_YEAR    = 2020
PID_MONTH_STRIDE = 10_000_000_000

# DuckDB resources. It streams the 154 million row map and spills joins to disk.
DUCK_MEM     = os.environ.get("APPLY_MEM", "40GB")
DUCK_THREADS = int(os.environ.get("APPLY_THREADS", "8"))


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

def apply_month(con, transfers_dir, directories, month):
    """Write the owner transfers, payments and payment map of one month.

    Return (transfers, internal, payments), the counts for the done marker.
    """
    owner_dir, payments_dir, payment_map_dir = directories

    # Remove files of an interrupted earlier attempt.
    # They would duplicate rows in the rewrite.
    for folder in directories:
        for path in glob.glob(f"{folder}/day=*/m{month}_*"):
            os.remove(path)

    month_index = (int(month[:4]) - PID_BASE_YEAR) * 12 + int(month[5:7]) - 1

    # Owner transfers.
    # Each end takes its owner from the map, or is its own owner when unmapped.
    con.execute(f"""
        CREATE OR REPLACE TABLE o AS
        SELECT t.tid, t.ts, t.src, t.dst,
               coalesce(ms.owner, t.src) AS src_owner,
               coalesce(md.owner, t.dst) AS dst_owner,
               t.amt, t.usdc,
               CAST(t.ts AS DATE) AS day
        FROM read_parquet('{transfers_dir}/day={month}-*/part.parquet') t
        LEFT JOIN map ms ON t.src = ms.addr
        LEFT JOIN map md ON t.dst = md.addr
    """)

    con.execute("""
        ALTER TABLE o ADD COLUMN internal BOOLEAN;
        UPDATE o SET internal = (src_owner = dst_owner)
    """)

    copy_partitioned(
        con, "SELECT tid, ts, src, dst, src_owner, dst_owner, amt, usdc, internal, day FROM o",
        owner_dir, month)

    # Merged payments.
    # A new payment starts at the first transfer of an owner pair or after a
    # gap longer than GAP_US. grp numbers the payments within each pair.
    con.execute(f"""
        CREATE OR REPLACE TABLE g AS
        SELECT tid, ts, src_owner, dst_owner, amt,
               sum(new) OVER (PARTITION BY src_owner, dst_owner
                              ORDER BY ts, tid ROWS UNBOUNDED PRECEDING) AS grp
        FROM (
            SELECT tid, ts, src_owner, dst_owner, amt,
                   CASE WHEN lag(ts) OVER w IS NULL
                          OR epoch_us(ts) - epoch_us(lag(ts) OVER w) > {GAP_US}
                        THEN 1 ELSE 0 END AS new
            FROM o
            WHERE NOT internal
            WINDOW w AS (PARTITION BY src_owner, dst_owner ORDER BY ts, tid)
        )
    """)

    con.execute(f"""
        CREATE OR REPLACE TABLE p AS
        SELECT {month_index}::BIGINT * {PID_MONTH_STRIDE}
                   + row_number() OVER (ORDER BY min(ts), src_owner, dst_owner) AS pid,
               src_owner, dst_owner, grp,
               min(ts) AS ts_first,
               max(ts) AS ts_last,
               CAST(sum(amt) AS BIGINT) AS amt,
               count(*) AS n_transfers,
               CAST(min(ts) AS DATE) AS day
        FROM g
        GROUP BY src_owner, dst_owner, grp
    """)

    copy_partitioned(
        con, "SELECT pid, ts_first, ts_last, src_owner, dst_owner, amt, n_transfers, day FROM p",
        payments_dir, month)

    # Transfer to payment map. Internal transfers get pid = -1.
    copy_partitioned(
        con, """SELECT g.tid, p.pid, CAST(g.ts AS DATE) AS day
                FROM g JOIN p USING (src_owner, dst_owner, grp)
                UNION ALL
                SELECT tid, -1 AS pid, day FROM o WHERE internal""",
        payment_map_dir, month)

    # Counts for the done marker.
    transfers, internal = con.execute(
        "SELECT count(*), sum(CASE WHEN internal THEN 1 ELSE 0 END) FROM o").fetchone()
    payments            = con.execute("SELECT count(*) FROM p").fetchone()[0]
    return transfers, internal, payments


# --- Main ---

def main():
    """Run the owner transfer step for the selected months."""
    transfers_dir = config.intermediate("transfers")
    map_file      = config.intermediate("owner_map.parquet")
    directories   = [config.OUT_DIR / name for name in ("owner", "payments", "payment_map")]
    done_dir      = config.OUT_DIR / "done"
    done_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = os.environ.get("APPLY_TMP", str(config.OUT_DIR / "duck_tmp"))
    con      = connect(map_file, temp_dir)

    # Months present, as YYYY-MM (folder names are day=YYYY-MM-DD).
    months = sorted({os.path.basename(path)[4:11] for path in glob.glob(f"{transfers_dir}/day=*")})
    if len(sys.argv) > 1:
        months = [month for month in months if any(month.startswith(prefix) for prefix in sys.argv[1:])]

    for month in months:
        marker = done_dir / f"apply_{month}"
        if marker.exists():
            continue
        start_time                    = time.time()
        transfers, internal, payments = apply_month(con, transfers_dir, directories, month)
        # The done marker is written last.
        marker.write_text(f"{transfers} {internal} {payments}\n")
        print(f"{month}: {transfers:,} transfers, {internal:,} internal, {payments:,} payments, "
              f"{time.time() - start_time:.0f}s", flush=True)


if __name__ == "__main__":
    main()
