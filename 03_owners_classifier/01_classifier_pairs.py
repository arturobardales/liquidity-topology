"""Payers into sampled deposit addresses, the raw material of the same-owner classifier's pairs.

Inputs:  transfers/day=*/part.parquet, owner_map.parquet
Outputs: $OUT_DIR/ownermodel/dep_senders.parquet   src, dep, collector, n, first_ts
Usage:   python 01_classifier_pairs.py

Samples 1 in DEPOSIT_SAMPLE deposit addresses and collects the addresses that paid into them.
Runs per month and resumes.
"""
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, duck


# --- Parameters ---

TRANSFERS_DIR = config.intermediate("transfers")
MAP_FILE      = config.intermediate("owner_map.parquet")
MODEL_DIR     = config.OUT_DIR / "ownermodel"

# The deposit sample is deterministic: DuckDB's hash(addr) modulo DEPOSIT_SAMPLE equals 0.
# The hash belongs to the DuckDB version, so another version can draw another sample.
DEPOSIT_SAMPLE = 200  # keep 1 in this many deposit addresses

# DuckDB resources.
DUCK_MEM     = "30GB"
DUCK_THREADS = 16
DUCK_TMP     = str(MODEL_DIR / "tmp")


# --- Setup ---

con = duck.connect(DUCK_TMP, DUCK_MEM, DUCK_THREADS)

months = sorted({p.split("day=")[1][:7] for p in glob.glob(f"{TRANSFERS_DIR}/day=*")})


def month_files(m):
    """Return the DuckDB table expression reading one month's daily transfer files."""
    return f"read_parquet('{TRANSFERS_DIR}/day={m}-*/part.parquet')"


# --- Payers into sampled deposit addresses ---

dep_senders = config.output("ownermodel/dep_senders.parquet")

# Sampled deposit addresses are the addresses the owner map merges into an owner.
con.execute(f"""
    CREATE TABLE dep AS
    SELECT addr AS dep, owner AS collector
    FROM read_parquet('{MAP_FILE}')
    WHERE hash(addr) % {DEPOSIT_SAMPLE} = 0
""")
print("sampled deposits", con.execute("SELECT count(*) FROM dep").fetchone()[0], flush=True)

# Per month: payers into each sampled deposit (not the collector itself).
os.makedirs(MODEL_DIR / "p1", exist_ok=True)
for m in months:
    f = MODEL_DIR / "p1" / f"{m}.parquet"
    if f.exists():
        continue

    con.execute(f"""
        COPY (
            SELECT t.src, t.dst AS dep, d.collector,
                   count(*) AS n, min(t.ts) AS first_ts
            FROM {month_files(m)} t
            JOIN dep d ON t.dst = d.dep
            WHERE t.src <> d.collector
            GROUP BY 1, 2, 3
        ) TO '{f}.tmp' (FORMAT parquet)
    """)
    os.replace(f"{f}.tmp", f)
    print(m, flush=True)

# Over all months. Payers that belong to the deposit's own owner (the collector itself, or
# another address the map merges into it) are dropped.
con.execute(f"""
    COPY (
        SELECT p.src, p.dep, p.collector,
               sum(p.n) AS n, min(p.first_ts) AS first_ts
        FROM read_parquet('{MODEL_DIR}/p1/*.parquet') p
        LEFT JOIN read_parquet('{MAP_FILE}') m ON m.addr = p.src
        WHERE m.owner IS NULL OR m.owner <> p.collector
        GROUP BY 1, 2, 3
    ) TO '{dep_senders}' (FORMAT parquet)
""")
print(con.execute(f"""
    SELECT count(*), count(DISTINCT dep), count(DISTINCT src) FROM '{dep_senders}'
""").fetchone())
