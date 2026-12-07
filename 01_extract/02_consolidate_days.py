"""Split the month partitions into time-sorted day files and compute monthly address features.

Inputs:  $OUT_DIR/stage/month=YYYY-MM/*.parquet from 01_extract_days.py
Outputs: $OUT_DIR/transfers/day=YYYY-MM-DD/part.parquet  tid, ts, block, src, dst, amt, usdc
         $OUT_DIR/feat/b=<h>/month=YYYY-MM.parquet  one row per address active that month,
         h is the last hex character of the address, columns in build_features()
Usage:   python 02_consolidate_days.py [month ...]

Without arguments every month under stage/ runs, one at a time. Finished months are skipped.
Ties inside a block follow the stage file listing order, so tid reproduces the stored day files.
Memory, spill and tie-break details are in docs/methods.md.
"""
import glob
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, duck


# --- Constants ---

# DuckDB memory cap, the largest months spill to $OUT_DIR/duck_tmp
MEMORY_LIMIT  = "40GB"
# DuckDB worker threads
THREADS       = 16
# a day forwards when the sender paid out this share of its receipts
FORWARD_SHARE = 0.9
# feature bucket names, the last hex character of the address
HEX           = "0123456789abcdef"

# SQL fragments for the activity counts: transfers by hour of day (UTC) and by weekday
# (Monday is 0), both directions.
HOUR_COUNTS          = ",\n".join(f"count_if(hour(ts) = {hour})::INTEGER AS h{hour:02d}"
                                  for hour in range(24))
WEEKDAY_COUNTS       = ",\n".join(f"count_if(isodow(ts) = {weekday + 1})::INTEGER AS w{weekday}"
                                  for weekday in range(7))
HOUR_WEEKDAY_COLUMNS = ", ".join([f"h{hour:02d}" for hour in range(24)] + [f"w{weekday}" for weekday in range(7)])

# Column order of the feature files.
FEATURE_COLUMNS = f"""addr, sent, recv, n_out, n_in, days_active, first_ts, last_ts,
    {HOUR_WEEKDAY_COLUMNS},
    first_in_ts, first_in_src, days_sent, days_single, days_fwd, dmin, dmax"""


# --- Load ---

def stage_files(month):
    """Return the stage files of a month in folder listing order, the order that breaks ties."""
    return glob.glob(f"{config.intermediate('stage')}/month={month}/*.parquet")


def load_month(con, files):
    """Read the stage files of one month into the table month_transfers with tid and day.

    The files must be given in listing order. Rows are numbered within each day by
    (ts, block, position of the file in the list, row number within the file).
    """
    ranks     = ", ".join(f"('{path}', {rank})" for rank, path in enumerate(files))
    file_list = ", ".join(f"'{path}'" for path in files)

    con.execute(f"""
        CREATE OR REPLACE TABLE month_transfers AS
        WITH stage_order (filename, file_rank) AS (
            VALUES {ranks}
        ),
        stage_rows AS (
            SELECT stage.*, CAST(stage.ts AS DATE) AS day, stage_order.file_rank
            FROM read_parquet([{file_list}], filename = true, file_row_number = true) AS stage
            JOIN stage_order USING (filename)
        )
        SELECT
            -- tid = days since 1970 * 1e9 + row number within the day, counted from 0.
            date_diff('day', DATE '1970-01-01', day) * 1000000000
                + row_number() OVER (PARTITION BY day ORDER BY ts, block, file_rank, file_row_number)
                - 1 AS tid,
            day, ts, block, src, dst, amt, usdc
        FROM stage_rows
        ORDER BY tid
    """)


# --- Write day files ---

def write_day_files(con, transfers_dir):
    """Write one file per day of month_transfers, sorted by tid. Return the day strings.

    Day files that exist are kept.
    """
    days = [day.isoformat() for (day,) in con.execute(
        "SELECT DISTINCT day FROM month_transfers ORDER BY day").fetchall()]

    for day in days:
        path = Path(transfers_dir) / f"day={day}" / "part.parquet"
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)

        con.execute(f"""
            COPY (
                SELECT tid, ts, block, src, dst, amt, usdc
                FROM month_transfers
                WHERE day = DATE '{day}'
                ORDER BY tid
            ) TO '{path}.tmp' (FORMAT parquet, COMPRESSION zstd)
        """)

        os.replace(f"{path}.tmp", path)

    return days


# --- Features ---

def encode_addresses(con):
    """Number the addresses of month_transfers and build transfer_ids, the transfers on those numbers.

    Addresses are numbered by first appearance: every sender in order of its first sending
    transfer, then every pure recipient in order of its first incoming one. This is the
    dictionary order of the senders column followed by the recipients column.
    dmin and dmax are taken in this numbering, and it orders the feature rows.
    The features are computed on the integer numbers because group-bys on the address strings
    of a large month need far more memory.
    """
    con.execute("""
        CREATE OR REPLACE TABLE addresses AS
        WITH appearances AS (
            SELECT src AS addr, min(tid) AS first_sent_tid, NULL::BIGINT AS first_received_tid
            FROM month_transfers GROUP BY src
            UNION ALL
            SELECT dst AS addr, NULL, min(tid)
            FROM month_transfers GROUP BY dst
        ),
        per_address AS (
            SELECT addr, min(first_sent_tid) AS first_sent_tid, min(first_received_tid) AS first_received_tid
            FROM appearances GROUP BY addr
        )
        SELECT addr,
               (row_number() OVER (ORDER BY first_sent_tid NULLS LAST, first_received_tid) - 1)::INTEGER
                   AS addr_id
        FROM per_address
    """)

    con.execute("""
        CREATE OR REPLACE TABLE transfer_ids AS
        SELECT t.tid, t.ts, t.day, sender.addr_id AS src_id, recipient.addr_id AS dst_id, t.amt
        FROM month_transfers AS t
        JOIN addresses AS sender ON sender.addr = t.src
        JOIN addresses AS recipient ON recipient.addr = t.dst
    """)


def build_features(con):
    """Build the table features, one row per address, from transfer_ids and addresses.

    tid orders the transfers in time, so "first" below means smallest tid.
    Columns of the table, besides addr_id:
      addr, sent, recv          address and dollars sent and received
      n_out, n_in               transfer counts
      days_active               distinct days with any transfer
      first_ts, last_ts         first and last transfer of the month
      h00..h23, w0..w6          transfers by hour of day and weekday, both directions
      first_in_ts, first_in_src first incoming transfer of the month and its sender
      days_sent                 days on which the address sent anything
      days_single               of those, days with exactly one recipient
      days_fwd                  single-recipient days on which it sent at least FORWARD_SHARE
                                of that day's receipts
      dmin, dmax                first and last recipient over all its sending days in the numbering
                                of encode_addresses (dmin == dmax and days_single == days_sent
                                means one recipient ever)
    """
    # Deposit evidence. A sending day is a (day, sender) pair. It is single when the sender
    # paid one recipient that day, and forwarding when it is single and the sender paid out at
    # least FORWARD_SHARE of what it received that day. Sums are exact integer micro-dollars.
    con.execute(f"""
        CREATE OR REPLACE TABLE deposit_evidence AS
        WITH pair_days AS (
            SELECT day, src_id, dst_id, sum(amt) AS pair_amt
            FROM transfer_ids GROUP BY day, src_id, dst_id
        ),
        sending_days AS (
            SELECT day, src_id AS addr_id,
                   count(*) AS recipients,
                   sum(pair_amt) AS sent_amt,
                   min(dst_id) AS first_recipient_id,
                   max(dst_id) AS last_recipient_id
            FROM pair_days GROUP BY day, src_id
        ),
        receiving_days AS (
            SELECT day, dst_id AS addr_id, sum(pair_amt) AS received_amt
            FROM pair_days GROUP BY day, dst_id
        ),
        classified_days AS (
            SELECT s.addr_id,
                   s.first_recipient_id,
                   s.last_recipient_id,
                   s.recipients = 1 AS single,
                   s.recipients = 1
                       AND coalesce(r.received_amt, 0) > 0
                       AND s.sent_amt::DOUBLE >= {FORWARD_SHARE} * r.received_amt::DOUBLE AS forwarded
            FROM sending_days AS s
            LEFT JOIN receiving_days AS r USING (day, addr_id)
        )
        SELECT addr_id,
               count(*)::INTEGER AS days_sent,
               count_if(single)::INTEGER AS days_single,
               count_if(forwarded)::INTEGER AS days_fwd,
               min(first_recipient_id) AS dmin_id,
               max(last_recipient_id) AS dmax_id
        FROM classified_days GROUP BY addr_id
    """)

    # Activity in both directions: first and last time, active days, hour and weekday counts.
    con.execute(f"""
        CREATE OR REPLACE TABLE activity AS
        WITH endpoints AS (
            SELECT src_id AS addr_id, ts, day FROM transfer_ids
            UNION ALL
            SELECT dst_id AS addr_id, ts, day FROM transfer_ids
        ),
        active_days AS (
            SELECT addr_id, count(*)::SMALLINT AS days_active
            FROM (SELECT DISTINCT addr_id, day FROM endpoints) GROUP BY addr_id
        ),
        times AS (
            SELECT addr_id,
                   min(ts) AS first_ts,
                   max(ts) AS last_ts,
                   {HOUR_COUNTS},
                   {WEEKDAY_COUNTS}
            FROM endpoints GROUP BY addr_id
        )
        SELECT * FROM active_days JOIN times USING (addr_id)
    """)

    # Flows by direction. Dollar sums add amt / 1e6 in time order, the order of a running total.
    con.execute("""
        CREATE OR REPLACE TABLE outgoing AS
        SELECT src_id AS addr_id,
               sum(amt / 1e6 ORDER BY tid) AS sent,
               count(*)::INTEGER AS n_out
        FROM transfer_ids GROUP BY src_id
    """)

    con.execute("""
        CREATE OR REPLACE TABLE incoming AS
        SELECT dst_id AS addr_id,
               sum(amt / 1e6 ORDER BY tid) AS recv,
               count(*)::INTEGER AS n_in,
               arg_min(ts, tid) AS first_in_ts,
               arg_min(src_id, tid) AS first_in_src_id
        FROM transfer_ids GROUP BY dst_id
    """)

    # One row per address, with the address numbers turned back into strings.
    con.execute(f"""
        CREATE OR REPLACE TABLE features AS
        SELECT a.addr_id,
               a.addr,
               coalesce(o.sent, 0.0) AS sent,
               coalesce(i.recv, 0.0) AS recv,
               coalesce(o.n_out, 0)::INTEGER AS n_out,
               coalesce(i.n_in, 0)::INTEGER AS n_in,
               v.days_active,
               v.first_ts,
               v.last_ts,
               {HOUR_WEEKDAY_COLUMNS},
               i.first_in_ts,
               funder.addr AS first_in_src,
               coalesce(e.days_sent, 0)::INTEGER AS days_sent,
               coalesce(e.days_single, 0)::INTEGER AS days_single,
               coalesce(e.days_fwd, 0)::INTEGER AS days_fwd,
               first_recipient.addr AS dmin,
               last_recipient.addr AS dmax
        FROM addresses AS a
        JOIN activity AS v USING (addr_id)
        LEFT JOIN outgoing AS o USING (addr_id)
        LEFT JOIN incoming AS i USING (addr_id)
        LEFT JOIN deposit_evidence AS e USING (addr_id)
        LEFT JOIN addresses AS funder ON funder.addr_id = i.first_in_src_id
        LEFT JOIN addresses AS first_recipient ON first_recipient.addr_id = e.dmin_id
        LEFT JOIN addresses AS last_recipient ON last_recipient.addr_id = e.dmax_id
        ORDER BY a.addr_id
    """)

    # The helper tables are only needed to build features.
    for helper in ("deposit_evidence", "activity", "outgoing", "incoming"):
        con.execute(f"DROP TABLE {helper}")


# --- Write feature files ---

def write_feature_buckets(con, feature_dir, month):
    """Write the features as 16 bucket files by the last hex character of the address."""
    for bucket in HEX:
        path = Path(feature_dir) / f"b={bucket}" / f"month={month}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)

        con.execute(f"""
            COPY (
                SELECT {FEATURE_COLUMNS}
                FROM features
                WHERE right(addr, 1) = '{bucket}'
                ORDER BY addr_id
            ) TO '{path}.tmp' (FORMAT parquet, COMPRESSION zstd)
        """)

        os.replace(f"{path}.tmp", path)


# --- Run order ---

def consolidate_month(con, month):
    """Consolidate one month. Return a status message."""
    start_time  = time.time()
    feature_dir = config.OUT_DIR / "feat"

    # Skip a month that is finished, report one that has no stage files.
    if all((feature_dir / f"b={bucket}" / f"month={month}.parquet").exists() for bucket in HEX):
        return "done earlier"
    files = stage_files(month)
    if not files:
        return "missing"

    # Day files first, then the features on integer address numbers.
    load_month(con, files)
    days = write_day_files(con, config.OUT_DIR / "transfers")
    encode_addresses(con)
    # The day files are written, so the string copy of the transfers can go.
    con.execute("DROP TABLE month_transfers")
    build_features(con)
    write_feature_buckets(con, feature_dir, month)

    transfers = con.execute("SELECT count(*) FROM transfer_ids").fetchone()[0]
    addresses = con.execute("SELECT count(*) FROM features").fetchone()[0]
    return (f"{transfers:,} transfers, {len(days)} days, {addresses:,} addresses, "
            f"{time.time() - start_time:.0f}s")


def main():
    """Consolidate the requested months, one at a time."""
    # Months come from the command line, or from the stage folders.
    months = sys.argv[1:] or sorted(path.split("month=")[1]
                                    for path in glob.glob(f"{config.intermediate('stage')}/month=*"))

    temp_dir = config.OUT_DIR / "duck_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duck.connect(temp_dir, MEMORY_LIMIT, THREADS, preserve_insertion_order=True)
    for month in months:
        print(month, consolidate_month(con, month), flush=True)


if __name__ == "__main__":
    main()
