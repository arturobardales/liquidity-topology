"""Payers into sampled deposit addresses and counterparty sets, for the same-owner classifier.

Inputs:  transfers/day=*/part.parquet, owner_map.parquet, addr_features/b=*.parquet
         persistence/ofac_entity_addrs.json (raw input, see 00_download/PROVENANCE.md)
Outputs: $OUT_DIR/ownermodel/dep_senders.parquet   src, dep, collector, n, first_ts   (pass 1)
         $OUT_DIR/ownermodel/nbrs.parquet          a, v                               (pass 2)
Usage:   python 01_classifier_pairs.py 1     (pass 1)
         python 01_classifier_pairs.py 2     (pass 2)

Pass 1 samples 1 in DEPOSIT_SAMPLE deposit addresses and collects the addresses that paid into them.
Pass 2 builds counterparty sets for the training payers and the OFAC Tron addresses.
Both passes run per month and resume. EDGES_MEM, EDGES_THREADS and EDGES_TMP override DuckDB.
"""
import glob
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, duck
from common.tron import b58hex


# --- Parameters ---

TRANSFERS_DIR = config.intermediate("transfers")
MAP_FILE      = config.intermediate("owner_map.parquet")
ADDR_FEATURES = config.intermediate("addr_features") / "b=*.parquet"
OFAC_FILE     = config.raw("persistence/ofac_entity_addrs.json")
MODEL_DIR     = config.OUT_DIR / "ownermodel"

# Sampling and filters. The deposit sample is deterministic: DuckDB's hash(addr) modulo
# DEPOSIT_SAMPLE equals 0. The hash belongs to the DuckDB version, so another version can draw
# another sample.
DEPOSIT_SAMPLE         = 200      # keep 1 in this many deposit addresses
MIN_PAYERS, MAX_PAYERS = 1, 5     # distinct payers of a deposit kept for training
MAX_TRANSFERS          = 200_000  # lifetime transfers (in + out) of a payer, above it a hot wallet
MAX_COUNTERPARTIES     = 20_000   # lifetime counterparties of a payer, above it a hot wallet

# DuckDB resources.
DUCK_MEM     = os.environ.get("EDGES_MEM", "30GB")
DUCK_THREADS = int(os.environ.get("EDGES_THREADS", "16"))
DUCK_TMP     = os.environ.get("EDGES_TMP", str(MODEL_DIR / "tmp"))


# --- Setup ---

con = duck.connect(DUCK_TMP, DUCK_MEM, DUCK_THREADS)

months = sorted({p.split("day=")[1][:7] for p in glob.glob(f"{TRANSFERS_DIR}/day=*")})


def month_files(m):
    """Return the DuckDB table expression reading one month's daily transfer files."""
    return f"read_parquet('{TRANSFERS_DIR}/day={m}-*/part.parquet')"


step = sys.argv[1]


# --- Pass 1: payers into sampled deposit addresses ---

if step == "1":
    dep_senders_out = config.output("ownermodel/dep_senders.parquet")
    dep_senders     = dep_senders_out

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
        ) TO '{dep_senders_out}' (FORMAT parquet)
    """)
    print(con.execute(f"""
        SELECT count(*), count(DISTINCT dep), count(DISTINCT src) FROM '{dep_senders}'
    """).fetchone())


# --- Pass 2: counterparty sets of training payers and OFAC addresses ---

else:
    dep_senders = config.intermediate("ownermodel/dep_senders.parquet")
    nbrs_out    = config.output("ownermodel/nbrs.parquet")

    # OFAC Tron addresses are base58 strings starting with T and 34 characters long. They are
    # converted to the 32-byte hex form used in the transfers.
    entities = json.load(open(OFAC_FILE))
    ofac     = [b58hex(a) for addrs in entities.values() for a in addrs
                if a.startswith("T") and len(a) == 34]

    con.execute("CREATE TABLE ofac(a VARCHAR)")
    con.executemany("INSERT INTO ofac VALUES (?)", [(a,) for a in ofac])

    # Payers of deposits with MIN_PAYERS..MAX_PAYERS payers, plus OFAC addresses.
    con.execute(f"""
        CREATE TABLE u AS
        WITH ds AS (
            SELECT dep FROM '{dep_senders}'
            GROUP BY dep
            HAVING count(DISTINCT src) BETWEEN {MIN_PAYERS} AND {MAX_PAYERS}
        )
        SELECT DISTINCT s.src AS a FROM '{dep_senders}' s JOIN ds USING (dep)
        UNION
        SELECT a FROM ofac
    """)

    # Drop hot wallets by transfer count.
    con.execute(f"""
        CREATE TABLE uu AS
        SELECT u.a
        FROM u JOIN read_parquet('{ADDR_FEATURES}') f ON f.addr = u.a
        WHERE f.n_out + f.n_in <= {MAX_TRANSFERS}
    """)
    print("addresses for neighbour sets", con.execute("SELECT count(*) FROM uu").fetchone()[0], flush=True)

    # Per month: counterparties in both directions.
    os.makedirs(MODEL_DIR / "p2", exist_ok=True)
    for m in months:
        f = MODEL_DIR / "p2" / f"{m}.parquet"
        if f.exists():
            continue

        con.execute(f"""
            COPY (
                SELECT DISTINCT a, v FROM (
                    SELECT t.src AS a, t.dst AS v
                    FROM {month_files(m)} t SEMI JOIN uu ON t.src = uu.a
                    UNION ALL
                    SELECT t.dst AS a, t.src AS v
                    FROM {month_files(m)} t SEMI JOIN uu ON t.dst = uu.a
                )
            ) TO '{f}.tmp' (FORMAT parquet)
        """)
        os.replace(f"{f}.tmp", f)
        print(m, flush=True)

    # Over all months, dropping addresses with too many counterparties.
    con.execute(f"""
        COPY (
            WITH n AS (SELECT DISTINCT a, v FROM read_parquet('{MODEL_DIR}/p2/*.parquet')),
                 d AS (SELECT a FROM n GROUP BY a HAVING count(*) <= {MAX_COUNTERPARTIES})
            SELECT n.a, n.v FROM n SEMI JOIN d ON n.a = d.a
        ) TO '{nbrs_out}' (FORMAT parquet)
    """)
    print(con.execute(f"SELECT count(*), count(DISTINCT a) FROM '{nbrs_out}'").fetchone())
