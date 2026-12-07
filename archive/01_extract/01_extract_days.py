"""Decode the raw Tron USDT and USDC Transfer events into month-partitioned transfer files.

Inputs:  googl/tron/tron_usdt_usdc_*.parquet under the data root (the BigQuery export)
Outputs: $OUT_DIR/stage/month=YYYY-MM/batch<b>_<i>.parquet
         columns ts, block, src, dst, amt (integer micro-dollars), usdc (True for USDC)
Usage:   python 01_extract_days.py [--files-per-batch 100] [--max-files N]

Raw files are read in name order, one batch per COPY, so a batch writes at most one file per month.
The script refuses to run when stage/ holds files. TOPO_OVERWRITE=1 clears it.
Kept rows: positive amount, sender differs from recipient, 2020-01-01 to the end of July 2026.
"""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, duck


# --- Constants ---

MEMORY_LIMIT = "40GB"  # DuckDB memory cap, the batch COPY spills to $OUT_DIR/duck_tmp above it
THREADS      = 16      # DuckDB worker threads

# Rows outside this window are dropped. The export ends in July 2026.
WINDOW_START = "2020-01-01"
WINDOW_END   = "2026-08-01"  # exclusive


# --- Query ---

def decoded_transfers_sql(raw_source):
    """Return a query that decodes raw export rows into (month, ts, block, src, dst, amt, usdc).

    raw_source is anything that can follow FROM, such as a table name or a read_parquet call.
    It needs the export columns block_number, block_timestamp, token_symbol, raw_from_address,
    raw_to_address and raw_amount.
    """
    return f"""
    WITH well_formed AS (
        -- The amount must be a 0x-prefixed 32-byte hex word (66 characters) and both
        -- address topics must be present.
        SELECT *
        FROM {raw_source}
        WHERE length(raw_amount) = 66
          AND starts_with(raw_amount, '0x')
          AND raw_from_address IS NOT NULL
          AND raw_to_address IS NOT NULL
    ),
    decoded AS (
        -- Characters 51 to 66 are the low 64 bits of the amount. TRY_CAST gives NULL
        -- when they are not hex digits. Characters 3 to 50 are the high bits.
        -- Addresses keep the padded topic form, lower-case 0x + 24 zeros + 20-byte hex.
        SELECT
            block_timestamp AS ts,
            block_number AS block,
            lower(raw_from_address) AS src,
            lower(raw_to_address) AS dst,
            TRY_CAST('0x' || substr(raw_amount, 51, 16) AS UBIGINT) AS low_bits,
            substr(raw_amount, 3, 48) = repeat('0', 48) AS high_bits_zero,
            token_symbol = 'USDC' AS usdc
        FROM well_formed
    )
    SELECT
        strftime(ts, '%Y-%m') AS month,
        ts,
        block,
        src,
        dst,
        CAST(low_bits AS BIGINT) AS amt,
        usdc
    FROM decoded
    -- Rows with non-zero high bits are dropped. Zero-value transfers are dropped too,
    -- they are largely address-poisoning spam.
    -- An amount of 2^63 micro-dollars or more would exceed the token supply many times
    -- over. The bound keeps the cast to BIGINT safe. No stored transfer comes near it.
    WHERE high_bits_zero
      AND low_bits > 0
      AND low_bits < 9223372036854775808
      AND src <> dst
      AND ts >= TIMESTAMP '{WINDOW_START}'
      AND ts < TIMESTAMP '{WINDOW_END}'
    """


# --- Setup ---

def raw_files(max_files=None):
    """Return the raw export files in name order, the first max_files of them if given."""
    files = sorted(config.raw("googl/tron").glob("*.parquet"))
    return files[:max_files] if max_files else files


def prepare_stage(stage_dir):
    """Create an empty stage folder, or exit with a message if it holds files and TOPO_OVERWRITE is not 1.

    With TOPO_OVERWRITE=1 the old stage folder is removed first. It must lie under OUT_DIR.
    """
    if stage_dir.exists() and any(stage_dir.iterdir()):
        if os.environ.get("TOPO_OVERWRITE") != "1":
            sys.exit(f"{stage_dir} is not empty, set TOPO_OVERWRITE=1 to clear it and extract again")
        if config.OUT_DIR.resolve() not in stage_dir.resolve().parents:
            sys.exit(f"refusing to clear {stage_dir}, it is not under OUT_DIR")
        shutil.rmtree(stage_dir)

    stage_dir.mkdir(parents=True, exist_ok=True)


# --- Decode and write ---

def extract_batch(con, files, batch_number, stage_dir):
    """Decode one batch of raw files and write its rows into the month partitions."""
    file_list = ", ".join(f"'{path}'" for path in files)
    query     = decoded_transfers_sql(f"read_parquet([{file_list}])")

    # Every raw file spans all dates, so the rows go into month partitions.
    con.execute(f"""
        COPY ({query}) TO '{stage_dir}' (
            FORMAT parquet,
            COMPRESSION zstd,
            PARTITION_BY (month),
            FILENAME_PATTERN 'batch{batch_number:04d}_{{i}}',
            OVERWRITE_OR_IGNORE
        )""")


def main():
    """Decode every raw file, one batch at a time."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--files-per-batch", type=int, default=100, help="raw files read per COPY")
    parser.add_argument("--max-files", type=int, default=None, help="only the first N raw files")
    options = parser.parse_args()

    # Choose the inputs and an empty output folder.
    files     = raw_files(options.max_files)
    stage_dir = config.OUT_DIR / "stage"
    prepare_stage(stage_dir)

    # Open DuckDB with its spill folder under OUT_DIR.
    temp_dir = config.OUT_DIR / "duck_tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    con = duck.connect(temp_dir, MEMORY_LIMIT, THREADS)

    # Decode batch by batch, in file name order.
    start_time = time.time()

    for batch_number, first in enumerate(range(0, len(files), options.files_per_batch)):
        batch = files[first:first + options.files_per_batch]
        extract_batch(con, batch, batch_number, stage_dir)
        print(f"batch {batch_number}: {first + len(batch)}/{len(files)} files, "
              f"{time.time() - start_time:.0f}s", flush=True)


if __name__ == "__main__":
    main()
