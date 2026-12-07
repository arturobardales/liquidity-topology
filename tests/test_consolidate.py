"""Tests for the day split and the monthly address features of 01_extract/02_consolidate_days.py.

Inputs: none (a small synthetic month written to a temporary stage folder).
Outputs: unittest results.
Usage: python -m unittest discover -s tests -v
"""
import importlib.util
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from common import duck

SCRIPT                  = CODE_DIR / "01_extract" / "02_consolidate_days.py"
spec                    = importlib.util.spec_from_file_location("consolidate_days_script", SCRIPT)
consolidate_days_script = importlib.util.module_from_spec(spec)
spec.loader.exec_module(consolidate_days_script)


def address(tag):
    """Return a padded-topic address whose last 40 hex characters repeat the two-character tag."""
    return "0x" + "0" * 24 + tag * 20


DEPOSIT_EXACT = address("d1")
DEPOSIT_SHORT = address("d2")
DEPOSIT_DRY   = address("d3")
DEPOSIT_SPLIT = address("d4")
DEPOSIT_LATE  = address("d5")
COLLECTOR     = address("ff")
SIDE          = address("11")
FUNDER        = address("aa")
SUMMER        = address("cc")
MONDAY        = datetime(2024, 3, 4, 10)
TUESDAY       = datetime(2024, 3, 5, 15)

# (ts, block, src, dst, amt) in time order. Amounts are micro-dollars.
MONTH_ROWS = [
    (MONDAY, 1, COLLECTOR, SUMMER, 5),
    (MONDAY, 1, FUNDER, DEPOSIT_EXACT, 1_000),
    (MONDAY, 2, DEPOSIT_EXACT, COLLECTOR, 900),
    (MONDAY, 2, FUNDER, DEPOSIT_SHORT, 1_000),
    (MONDAY, 3, DEPOSIT_SHORT, COLLECTOR, 899),
    (MONDAY, 3, DEPOSIT_DRY, COLLECTOR, 50),
    (MONDAY, 4, FUNDER, DEPOSIT_SPLIT, 100),
    (MONDAY, 4, DEPOSIT_SPLIT, COLLECTOR, 50),
    (MONDAY, 5, DEPOSIT_SPLIT, SIDE, 50),
    (MONDAY, 5, FUNDER, DEPOSIT_LATE, 70),
    (TUESDAY, 6, FUNDER, DEPOSIT_SPLIT, 100),
    (TUESDAY, 6, DEPOSIT_SPLIT, COLLECTOR, 95),
    (TUESDAY, 7, DEPOSIT_LATE, COLLECTOR, 70),
    (TUESDAY, 7, SUMMER, FUNDER, 100_000),
    (TUESDAY, 8, SUMMER, FUNDER, 200_000),
    (TUESDAY, 8, SUMMER, FUNDER, 300_000),
]

FEATURE_SCHEMA = pa.schema(
    [("addr", pa.string()), ("sent", pa.float64()), ("recv", pa.float64()),
     ("n_out", pa.int32()), ("n_in", pa.int32()), ("days_active", pa.int16()),
     ("first_ts", pa.timestamp("us")), ("last_ts", pa.timestamp("us"))]
    + [(f"h{hour:02d}", pa.int32()) for hour in range(24)]
    + [(f"w{weekday}", pa.int32()) for weekday in range(7)]
    + [("first_in_ts", pa.timestamp("us")), ("first_in_src", pa.string()),
       ("days_sent", pa.int32()), ("days_single", pa.int32()), ("days_fwd", pa.int32()),
       ("dmin", pa.string()), ("dmax", pa.string())])

DAY_SCHEMA = pa.schema([("tid", pa.int64()), ("ts", pa.timestamp("us")), ("block", pa.int64()),
                        ("src", pa.string()), ("dst", pa.string()), ("amt", pa.int64()),
                        ("usdc", pa.bool_())])


def stage_table(rows):
    """Build a stage table from (ts, block, src, dst, amt) tuples. Every row is USDT."""
    return pa.table({
        "ts":    pa.array([row[0] for row in rows], pa.timestamp("us")),
        "block": pa.array([row[1] for row in rows], pa.int64()),
        "src":   [row[2] for row in rows],
        "dst":   [row[3] for row in rows],
        "amt":   pa.array([row[4] for row in rows], pa.int64()),
        "usdc":  [False] * len(rows),
    })


class SyntheticMonth:
    """A temporary stage folder with a DuckDB connection and the month loaded from given files."""

    def __init__(self, files_rows, row_group_size=None):
        """Write one stage file per entry of files_rows, in that listing order, and load them.

        row_group_size splits each file into several row groups so that DuckDB reads it in parallel.
        """
        self.folder = tempfile.TemporaryDirectory()
        self.root   = Path(self.folder.name)
        stage       = self.root / "stage" / "month=2024-03"
        stage.mkdir(parents=True)
        files = []

        for name, rows in files_rows:
            path = stage / name
            pq.write_table(stage_table(rows), path, row_group_size=row_group_size)
            files.append(path)

        self.con = duck.connect(preserve_insertion_order=True)
        consolidate_days_script.load_month(self.con, files)

    def close(self):
        """Remove the temporary folder."""
        self.con.close()
        self.folder.cleanup()


class DepositEvidenceTest(unittest.TestCase):
    """Check days_sent, days_single, days_fwd, dmin and dmax on the synthetic month."""

    @classmethod
    def setUpClass(cls):
        """Load the month split over two stage files and build the features."""
        cls.month = SyntheticMonth([("b.parquet", MONTH_ROWS[:9]), ("a.parquet", MONTH_ROWS[9:])])
        consolidate_days_script.encode_addresses(cls.month.con)
        consolidate_days_script.build_features(cls.month.con)
        table    = cls.month.con.sql("SELECT * FROM features").to_arrow_table()
        cls.rows = {row["addr"]: row for row in table.to_pylist()}

    @classmethod
    def tearDownClass(cls):
        """Remove the temporary folder."""
        cls.month.close()

    def evidence(self, addr):
        """Return (days_sent, days_single, days_fwd) of an address."""
        row = self.rows[addr]
        return row["days_sent"], row["days_single"], row["days_fwd"]

    def test_forwarding_exactly_the_share_counts(self):
        """Sending 90 percent of the day's receipts to one recipient is a forwarding day."""
        self.assertEqual(self.evidence(DEPOSIT_EXACT), (1, 1, 1))

    def test_forwarding_below_the_share_does_not_count(self):
        """Sending 89.9 percent is a single-recipient day but not a forwarding day."""
        self.assertEqual(self.evidence(DEPOSIT_SHORT), (1, 1, 0))

    def test_sending_without_receipts_is_not_forwarding(self):
        """A day without receipts is not a forwarding day."""
        self.assertEqual(self.evidence(DEPOSIT_DRY), (1, 1, 0))

    def test_receipts_of_another_day_do_not_count(self):
        """Receipts on Monday do not make Tuesday's sending a forwarding day."""
        self.assertEqual(self.evidence(DEPOSIT_LATE), (1, 1, 0))

    def test_two_recipient_day_is_not_single(self):
        """A day with two recipients is a sending day only, the next single day forwards."""
        self.assertEqual(self.evidence(DEPOSIT_SPLIT), (2, 1, 1))

    def test_dmin_and_dmax_follow_first_appearance_not_letters(self):
        """Recipients are ranked by first appearance in the month, senders before recipients."""
        row = self.rows[DEPOSIT_SPLIT]
        self.assertEqual((row["dmin"], row["dmax"]), (COLLECTOR, SIDE))

    def test_one_recipient_ever_gives_equal_dmin_and_dmax(self):
        """An address that only sent to the collector has dmin = dmax = the collector."""
        row = self.rows[DEPOSIT_EXACT]
        self.assertEqual((row["dmin"], row["dmax"]), (COLLECTOR, COLLECTOR))

    def test_address_that_never_sent_has_no_evidence(self):
        """An address that only received has zero days and null dmin and dmax."""
        row = self.rows[SIDE]
        self.assertEqual((row["days_sent"], row["days_single"], row["days_fwd"]), (0, 0, 0))
        self.assertIsNone(row["dmin"])
        self.assertIsNone(row["dmax"])


class ActivityFeatureTest(unittest.TestCase):
    """Check the activity columns, the row order and the types of the feature table."""

    @classmethod
    def setUpClass(cls):
        """Load the month from one stage file, build the features and write the buckets."""
        cls.month = SyntheticMonth([("only.parquet", MONTH_ROWS)])
        consolidate_days_script.encode_addresses(cls.month.con)
        consolidate_days_script.build_features(cls.month.con)
        feature_dir = cls.month.root / "feat"
        consolidate_days_script.write_feature_buckets(cls.month.con, feature_dir, "2024-03")
        cls.buckets = {path.parent.name: pq.read_table(path)
                       for path in feature_dir.glob("b=*/month=2024-03.parquet")}
        cls.rows = {row["addr"]: row for table in cls.buckets.values() for row in table.to_pylist()}

    @classmethod
    def tearDownClass(cls):
        """Remove the temporary folder."""
        cls.month.close()

    def test_sixteen_buckets_by_last_hex_character(self):
        """Every bucket file exists and holds the addresses ending in its character."""
        self.assertEqual(sorted(self.buckets), [f"b={character}" for character in "0123456789abcdef"])

        for name, table in self.buckets.items():
            for addr in table.column("addr").to_pylist():
                self.assertEqual(addr[-1], name[-1])

    def test_bucket_schema(self):
        """The bucket files have the stored column names and types."""
        for table in self.buckets.values():
            self.assertEqual(table.schema, FEATURE_SCHEMA)

    def test_rows_follow_first_appearance(self):
        """Within a bucket, addresses come in order of first appearance, senders first."""
        self.assertEqual(self.buckets["b=1"].column("addr").to_pylist(), [DEPOSIT_EXACT, SIDE])

    def test_dollar_sums_add_in_time_order(self):
        """sent is the float sum of amt / 1e6 taken in time order, as a running total would give."""
        self.assertEqual(self.rows[SUMMER]["sent"], (0.1 + 0.2) + 0.3)
        self.assertEqual(self.rows[FUNDER]["recv"], (0.1 + 0.2) + 0.3)

    def test_counts_days_and_times(self):
        """Counts, active days, first and last times, hour and weekday counts of one address."""
        row = self.rows[DEPOSIT_SPLIT]
        self.assertEqual((row["n_out"], row["n_in"], row["days_active"]), (3, 2, 2))
        self.assertEqual((row["first_ts"], row["last_ts"]), (MONDAY, TUESDAY))
        self.assertEqual((row["h10"], row["h15"], row["h00"]), (3, 2, 0))
        self.assertEqual((row["w0"], row["w1"], row["w2"]), (3, 2, 0))

    def test_first_incoming_transfer(self):
        """first_in_ts and first_in_src describe the earliest incoming transfer, null without one."""
        self.assertEqual((self.rows[COLLECTOR]["first_in_ts"], self.rows[COLLECTOR]["first_in_src"]),
                         (MONDAY, DEPOSIT_EXACT))
        self.assertIsNone(self.rows[DEPOSIT_DRY]["first_in_ts"])
        self.assertIsNone(self.rows[DEPOSIT_DRY]["first_in_src"])


class DayFileTest(unittest.TestCase):
    """Check the tie order, the transfer ids and the layout of the day files."""

    @classmethod
    def setUpClass(cls):
        """Load two stage files whose rows tie on (ts, block) and write the day files."""
        first_listed  = [(MONDAY, 1, FUNDER, SIDE, 1), (TUESDAY, 9, FUNDER, SIDE, 2)]
        second_listed = [(MONDAY, 1, FUNDER, SIDE, 3), (MONDAY, 0, FUNDER, SIDE, 4),
                         (MONDAY, 1, FUNDER, SIDE, 5)]
        cls.month = SyntheticMonth([("z.parquet", first_listed), ("a.parquet", second_listed)])
        cls.transfers_dir = cls.month.root / "transfers"
        cls.days = consolidate_days_script.write_day_files(cls.month.con, cls.transfers_dir)

    @classmethod
    def tearDownClass(cls):
        """Remove the temporary folder."""
        cls.month.close()

    def day_table(self, day):
        """Read the day file of one day."""
        return pq.read_table(self.transfers_dir / f"day={day}" / "part.parquet")

    def test_one_file_per_day(self):
        """Each day gets day=YYYY-MM-DD/part.parquet."""
        self.assertEqual(self.days, ["2024-03-04", "2024-03-05"])
        self.assertEqual(sorted(path.parent.name for path in self.transfers_dir.glob("day=*/part.parquet")),
                         ["day=2024-03-04", "day=2024-03-05"])

    def test_ties_follow_listing_order_then_file_row(self):
        """Rows with equal (ts, block) keep the listing order of the stage files and their row order."""
        self.assertEqual(self.day_table("2024-03-04").column("amt").to_pylist(), [4, 1, 3, 5])

    def test_transfer_ids_count_rows_within_the_day(self):
        """tid is days since 1970 times 1e9 plus the row number within the day."""
        monday_number = (datetime(2024, 3, 4) - datetime(1970, 1, 1)).days
        self.assertEqual(self.day_table("2024-03-04").column("tid").to_pylist(),
                         [monday_number * 1_000_000_000 + row for row in range(4)])
        self.assertEqual(self.day_table("2024-03-05").column("tid").to_pylist(),
                         [(monday_number + 1) * 1_000_000_000])

    def test_day_schema(self):
        """The day files have the stored column names and types."""
        self.assertEqual(self.day_table("2024-03-04").schema, DAY_SCHEMA)


BIG_ROWS      = 300_000
BIG_ROW_GROUP = 5_000


class LargeMonthOrderTest(unittest.TestCase):
    """Check that the order of ties and of the float sums survives a parallel scan of many row groups."""

    def test_ties_in_one_big_file_keep_the_file_row_order(self):
        """Rows with equal (ts, block) in a many-row-group file come out in file order."""
        ties  = [(MONDAY, 1, FUNDER, SIDE, number + 1) for number in range(BIG_ROWS)]
        month = SyntheticMonth([("only.parquet", ties)], row_group_size=BIG_ROW_GROUP)
        self.addCleanup(month.close)
        transfers_dir = month.root / "transfers"
        consolidate_days_script.write_day_files(month.con, transfers_dir)
        table   = pq.read_table(transfers_dir / "day=2024-03-04" / "part.parquet")
        amounts = table.column("amt").to_pylist()
        # A plain comparison, because assertEqual would diff two lists of 300,000 numbers.
        in_file_order = amounts == list(range(1, BIG_ROWS + 1))
        self.assertTrue(in_file_order, f"first amounts out of order: {amounts[:5]}")

    def test_float_sums_follow_time_order_in_a_big_month(self):
        """Tiny amounts then a huge one then tiny ones: only the time-ordered sum gives the expected value."""
        huge    = 9_000_000_000_000_000_000
        amounts = [1] * (BIG_ROWS // 2) + [huge] + [1] * (BIG_ROWS // 2)
        rows    = [(datetime(2024, 3, 4, 0, 0, 0, number), 1, SUMMER, FUNDER, amount)
                   for number, amount in enumerate(amounts)]
        month   = SyntheticMonth([("only.parquet", rows)], row_group_size=BIG_ROW_GROUP)
        self.addCleanup(month.close)
        consolidate_days_script.write_day_files(month.con, month.root / "transfers")
        consolidate_days_script.encode_addresses(month.con)
        consolidate_days_script.build_features(month.con)
        running = 0.0
        for amount in amounts:
            running += amount / 1e6
        feature = {row["addr"]: row for row in month.con.sql("SELECT * FROM features").to_arrow_table().to_pylist()}
        self.assertEqual(feature[SUMMER]["sent"], running)
        self.assertEqual(feature[FUNDER]["recv"], running)


if __name__ == "__main__":
    unittest.main()
