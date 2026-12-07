"""Tests for the Transfer-event decoding of 01_extract/01_extract_days.py.

Inputs: none (synthetic raw rows built in memory).
Outputs: unittest results.
Usage: python -m unittest discover -s tests -v
"""
import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from common import duck

SCRIPT              = CODE_DIR / "01_extract" / "01_extract_days.py"
spec                = importlib.util.spec_from_file_location("extract_days_script", SCRIPT)
extract_days_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(extract_days_script)

PADDING        = "0" * 24
ALICE          = "0x" + PADDING + "aa" * 20
BOB            = "0x" + PADDING + "bb" * 20
HIGH_BITS_WORD = "0x" + "0" * 47 + "1" + "0" * 16
INSIDE_WINDOW  = datetime(2023, 8, 12, 17, 44, 12)
FIRST_INSTANT  = datetime(2020, 1, 1)
LAST_INSTANT   = datetime(2026, 7, 31, 23, 59, 59, 999999)
BEFORE_WINDOW  = datetime(2019, 12, 31, 23, 59, 59, 999999)
AFTER_WINDOW   = datetime(2026, 8, 1)


def amount_word(value):
    """Return a 32-byte hex word holding the integer value."""
    return "0x" + format(value, "064x")


def raw_table(rows):
    """Build a raw export table from (src, dst, amount word, symbol, timestamp) tuples."""
    return pa.table({
        "block_number":     pa.array(list(range(1, len(rows) + 1)), pa.int64()),
        "block_timestamp":  pa.array([row[4] for row in rows], pa.timestamp("us")),
        "token_symbol":     [row[3] for row in rows],
        "raw_from_address": [row[0] for row in rows],
        "raw_to_address":   [row[1] for row in rows],
        "raw_amount":       [row[2] for row in rows],
    })


def decode(rows):
    """Decode raw rows with the script's SQL and return the kept rows as dicts in block order."""
    con = duck.connect(preserve_insertion_order=True)
    con.register("raw_rows", raw_table(rows))
    query = extract_days_script.decoded_transfers_sql("raw_rows")
    return con.sql(f"SELECT * FROM ({query}) ORDER BY block").to_arrow_table().to_pylist()


def kept_amounts(rows):
    """Return the decoded amounts of the rows that survive decoding."""
    return [row["amt"] for row in decode(rows)]


class DecodeTransferTest(unittest.TestCase):
    """Check which raw Transfer rows survive decoding and what they decode to."""

    def test_padded_topics_decode_to_lower_case_addresses_and_amount(self):
        """A padded-topic row decodes to lower-case (src, dst), the amount, the month and the token flag."""
        decoded = decode([
            (ALICE, BOB, amount_word(110_000_000), "USDT", INSIDE_WINDOW),
            (BOB.upper().replace("0X", "0x"), ALICE, amount_word(7), "USDC", INSIDE_WINDOW),
        ])

        self.assertEqual([(row["src"], row["dst"], row["amt"]) for row in decoded],
                         [(ALICE, BOB, 110_000_000), (BOB, ALICE, 7)])
        self.assertEqual([row["usdc"] for row in decoded], [False, True])
        self.assertEqual([row["month"] for row in decoded], ["2023-08", "2023-08"])
        self.assertEqual(decoded[0]["ts"], INSIDE_WINDOW)
        self.assertEqual(decoded[0]["block"], 1)

    def test_upper_case_hex_amount_is_read(self):
        """Hex digits A to F in upper case decode like lower case ones."""
        self.assertEqual(kept_amounts([(ALICE, BOB, amount_word(0xABCDEF).upper().replace("0X", "0x"),
                                        "USDT", INSIDE_WINDOW)]), [0xABCDEF])

    def test_largest_low_word_below_two_to_the_63_is_kept(self):
        """The amount is the low 64 bits read as an integer."""
        self.assertEqual(kept_amounts([(ALICE, BOB, amount_word(2**63 - 1), "USDT", INSIDE_WINDOW)]),
                         [2**63 - 1])

    def test_amount_of_two_to_the_63_or_more_is_dropped(self):
        """Low words that do not fit a signed 64-bit integer are dropped."""
        self.assertEqual(kept_amounts([(ALICE, BOB, amount_word(2**63), "USDT", INSIDE_WINDOW)]), [])

    def test_zero_amount_is_dropped(self):
        """Zero-value transfers are dropped."""
        self.assertEqual(kept_amounts([(ALICE, BOB, amount_word(0), "USDT", INSIDE_WINDOW)]), [])

    def test_self_transfer_is_dropped_in_any_letter_case(self):
        """A transfer between the same address is dropped, also when the cases differ."""
        alice_upper = ALICE.upper().replace("0X", "0x")

        self.assertEqual(kept_amounts([
            (ALICE, ALICE, amount_word(5), "USDT", INSIDE_WINDOW),
            (alice_upper, ALICE, amount_word(6), "USDT", INSIDE_WINDOW),
        ]), [])

    def test_non_zero_high_bits_are_dropped(self):
        """An amount with any bit set above the low 64 bits is dropped."""
        self.assertEqual(kept_amounts([(ALICE, BOB, HIGH_BITS_WORD, "USDT", INSIDE_WINDOW)]), [])

    def test_malformed_rows_are_dropped(self):
        """Amounts that are not a 0x-prefixed 32-byte hex word, and missing topics, are dropped."""
        self.assertEqual(kept_amounts([
            (ALICE, BOB, amount_word(9)[:-1], "USDT", INSIDE_WINDOW),
            (ALICE, BOB, "1x" + amount_word(9)[2:], "USDT", INSIDE_WINDOW),
            (ALICE, BOB, amount_word(9)[:-1] + "g", "USDT", INSIDE_WINDOW),
            (None, BOB, amount_word(9), "USDT", INSIDE_WINDOW),
            (ALICE, None, amount_word(9), "USDT", INSIDE_WINDOW),
            (ALICE, BOB, None, "USDT", INSIDE_WINDOW),
        ]), [])

    def test_window_bounds(self):
        """The window runs from 2020-01-01 inclusive to 2026-08-01 exclusive."""
        decoded = decode([
            (ALICE, BOB, amount_word(1), "USDT", BEFORE_WINDOW),
            (ALICE, BOB, amount_word(2), "USDT", FIRST_INSTANT),
            (ALICE, BOB, amount_word(3), "USDT", LAST_INSTANT),
            (ALICE, BOB, amount_word(4), "USDT", AFTER_WINDOW),
        ])

        self.assertEqual([(row["amt"], row["month"]) for row in decoded], [(2, "2020-01"), (3, "2026-07")])


class StageRerunTest(unittest.TestCase):
    """Run the script on a few tiny raw files and rerun it into the same output folder."""

    def setUp(self):
        """Write four raw files into a temporary data tree."""
        self.folder = tempfile.TemporaryDirectory()
        self.root   = Path(self.folder.name)
        raw_dir     = self.root / "data" / "googl" / "tron"
        raw_dir.mkdir(parents=True)

        for index in range(4):
            rows = [(ALICE, BOB, amount_word(10 + index), "USDT", INSIDE_WINDOW),
                    (BOB, ALICE, amount_word(20 + index), "USDC", datetime(2023, 9, 1))]
            pq.write_table(raw_table(rows), raw_dir / f"tron_usdt_usdc_{index:04d}.parquet")

    def tearDown(self):
        """Remove the temporary tree."""
        self.folder.cleanup()

    def run_script(self, *args, overwrite=False):
        """Run the extractor with the given arguments and return the finished process."""
        env = dict(os.environ, TOPO_DATA_DIR=str(self.root / "data"), TOPO_OUT_DIR=str(self.root / "out"))
        env.pop("TOPO_OVERWRITE", None)
        if overwrite:
            env["TOPO_OVERWRITE"] = "1"
        return subprocess.run([sys.executable, str(SCRIPT), *args], env=env, capture_output=True, text=True)

    def stage_rows(self):
        """Return the number of rows under the stage folder."""
        pattern = str(self.root / "out" / "stage" / "*" / "*.parquet")
        return duckdb.sql(f"SELECT count(*) FROM read_parquet('{pattern}')").fetchone()[0]

    def test_rerun_into_non_empty_stage_is_refused(self):
        """A second run without TOPO_OVERWRITE exits non-zero, says why and leaves the stage alone."""
        self.assertEqual(self.run_script().returncode, 0)
        self.assertEqual(self.stage_rows(), 8)
        second = self.run_script("--max-files", "1")
        self.assertNotEqual(second.returncode, 0)
        self.assertIn("TOPO_OVERWRITE=1", second.stderr)
        self.assertEqual(self.stage_rows(), 8)

    def test_overwrite_clears_the_stage(self):
        """With TOPO_OVERWRITE=1 old stage files are removed before the new rows are written."""
        self.assertEqual(self.run_script().returncode, 0)
        stale = next((self.root / "out" / "stage").glob("*/*.parquet"))
        stale.rename(stale.with_name("stale.parquet"))
        second = self.run_script("--max-files", "2", overwrite=True)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertFalse(list((self.root / "out" / "stage").glob("*/stale.parquet")))
        self.assertEqual(self.stage_rows(), 4)

if __name__ == "__main__":
    unittest.main()
