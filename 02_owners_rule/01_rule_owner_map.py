"""Lifetime address features and the deposit-address owner map, in DuckDB.

Inputs:  feat/b=<h>/month=*.parquet from 01_extract/02_consolidate_days.py
Outputs: $OUT_DIR/addr_features/b=<h>.parquet   lifetime features per address
         $OUT_DIR/owner_map.parquet             addr, owner
Usage:   python 01_rule_owner_map.py

Step 1 reduces the monthly features to lifetime features per bucket and skips finished buckets.
Step 2 applies the deposit rule (adapted from Victor 2020) and follows chains to the owner.
See docs/methods.md.
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, duck


# --- Constants ---

# Deposit rule thresholds.
MIN_FWD_DAYS    = 1   # forwarding days needed
MIN_DEP         = 10  # deposit addresses a collector needs
MAX_CHAIN_STEPS = 30  # longest chain followed, addresses still moving after this sit on a cycle

# DuckDB resources. Grouping about 55 million rows per bucket by address string is why DuckDB is
# used, it spills to disk.
DUCK_MEM     = "40GB"
DUCK_THREADS = 8
HEX          = "0123456789abcdef"  # bucket names, the last hex character of the address

# SQL fragment: lifetime sums of the hour-of-day and weekday transfer counts.
HOUR_WEEK_SUMS = ", ".join(
    [f"sum(h{hour:02d}) AS h{hour:02d}" for hour in range(24)]
    + [f"sum(w{weekday}) AS w{weekday}" for weekday in range(7)]
)


# --- Helpers ---

def connect(temp_dir):
    """Return a DuckDB connection with the memory, thread and spill settings."""
    return duck.connect(temp_dir, DUCK_MEM, DUCK_THREADS)


# --- Step 1: lifetime features ---

def build_address_features(con, feature_dir, address_features_dir):
    """Reduce the monthly features to lifetime features, one bucket file at a time.

    first_funded_ts and first_funder are the earliest incoming transfer and its sender.
    activity_rate is days_active over the span from first to last transfer in days, plus 1.
    """
    address_features_dir.mkdir(parents=True, exist_ok=True)

    for bucket in HEX:
        out = address_features_dir / f"b={bucket}.parquet"
        if out.exists():
            continue
        start_time = time.time()

        con.execute(f"""
            COPY (
                SELECT
                    addr,
                    min(first_ts) AS first_ts,
                    max(last_ts)  AS last_ts,
                    count(*)         AS months_active,
                    sum(days_active) AS days_active,
                    sum(days_active)
                        / (date_diff('second', min(first_ts), max(last_ts)) / 86400.0 + 1)
                        AS activity_rate,
                    sum(sent)  AS sent,
                    sum(recv)  AS recv,
                    sum(n_out) AS n_out,
                    sum(n_in)  AS n_in,
                    {HOUR_WEEK_SUMS},
                    min(first_in_ts)                      AS first_funded_ts,
                    arg_min(first_in_src, first_in_ts)    AS first_funder,
                    sum(days_sent)   AS days_sent,
                    sum(days_single) AS days_single,
                    sum(days_fwd)    AS days_fwd,
                    min(dmin) AS dmin,
                    max(dmax) AS dmax
                FROM read_parquet('{feature_dir}/b={bucket}/month=*.parquet')
                GROUP BY addr
            ) TO '{out}.tmp' (FORMAT parquet, COMPRESSION zstd)
        """)

        os.replace(f"{out}.tmp", out)
        print(f"bucket {bucket}: {time.time() - start_time:.0f}s", flush=True)


# --- Step 2: deposit rule ---

def apply_deposit_rule(con, address_features):
    """Build the table m (addr, owner) from the deposit rule and the chain following.

    An address is a deposit address of collector C when it sent on at least one day, only ever
    sent to C, forwarded most of a day's receipts on at least MIN_FWD_DAYS days, and C has at
    least MIN_DEP such addresses. A forwarding day is defined in 02_consolidate_days.py.
    """
    # Candidates have one recipient ever and enough forwarding days.
    con.execute(f"""
        CREATE TABLE cand AS
        SELECT addr, dmin AS coll
        FROM {address_features}
        WHERE days_sent > 0
          AND days_single = days_sent
          AND dmin = dmax
          AND days_fwd >= {MIN_FWD_DAYS}
    """)

    # Collectors need at least MIN_DEP candidates.
    con.execute(f"""
        CREATE TABLE good AS
        SELECT coll FROM cand GROUP BY coll HAVING count(*) >= {MIN_DEP}
    """)

    # First-level map: deposit address to collector.
    con.execute("""
        CREATE TABLE m AS
        SELECT c.addr, c.coll AS owner
        FROM cand c JOIN good g USING (coll)
    """)

    # Follow chains: replace each owner by its own owner until nothing moves.
    for step in range(MAX_CHAIN_STEPS):
        con.execute("""
            CREATE OR REPLACE TABLE m2 AS
            SELECT a.addr,
                   coalesce(b.owner, a.owner) AS owner,
                   b.owner IS NOT NULL AS moved
            FROM m a LEFT JOIN m b ON a.owner = b.addr
        """)

        moved = con.execute("SELECT count(*) FROM m2 WHERE moved").fetchone()[0]
        con.execute("CREATE OR REPLACE TABLE m AS SELECT addr, owner FROM m2")
        print(f"resolve step {step}: {moved:,} moved", flush=True)
        if moved == 0:
            break

    # Anything still pointing at a mapped address sits on a cycle, so drop it.
    con.execute("""
        CREATE OR REPLACE TABLE m AS
        SELECT * FROM m WHERE owner NOT IN (SELECT addr FROM m)
    """)


# --- Write ---

def write_map(con, map_file):
    """Write the (addr, owner) map to a temporary file, move it into place and print its size."""
    con.execute(f"""
        COPY (
            SELECT addr, owner FROM m
        ) TO '{map_file}.tmp' (FORMAT parquet, COMPRESSION zstd)
    """)

    os.replace(f"{map_file}.tmp", map_file)
    print(con.execute(f"SELECT count(*), count(DISTINCT owner) FROM read_parquet('{map_file}')").fetchone(),
          "mapped addresses and owners", flush=True)


def main():
    """Run the lifetime reduction, the deposit rule and the output step."""
    map_file             = config.output("owner_map.parquet")
    address_features_dir = config.OUT_DIR / "addr_features"
    temp_dir             = str(config.OUT_DIR / "duck_tmp")
    con                  = connect(temp_dir)

    build_address_features(con, config.intermediate("feat"), address_features_dir)
    address_features = f"read_parquet('{address_features_dir}/b=*.parquet')"
    apply_deposit_rule(con, address_features)
    write_map(con, map_file)


if __name__ == "__main__":
    main()
