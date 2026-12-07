"""Tests for the synthetic end-to-end example in example/.

Inputs:  none, a small synthetic data root is built in a temporary folder
Outputs: unittest results
Usage:   python -m unittest discover -s tests -v

The full pipeline run takes a few minutes and is skipped unless RUN_EXAMPLE=1.
"""
import csv
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

CODE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE_DIR))
from common import duck, fomc_calendar, tron


def load_script(name, path):
    """Import a script file as a module."""
    spec   = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


synthetic = load_script("make_synthetic_script", CODE_DIR / "example" / "make_synthetic.py")
summarize = load_script("summarize_script", CODE_DIR / "example" / "summarize.py")
extract   = load_script("extract_days_script_example", CODE_DIR / "01_extract" / "01_extract_days.py")

# The column names and types of the BigQuery export, in file order.
EXPORT_SCHEMA = pa.schema([
    ("block_number", pa.int64()),
    ("transaction_hash", pa.string()),
    ("block_timestamp", pa.timestamp("us")),
    ("token_symbol", pa.string()),
    ("raw_from_address", pa.string()),
    ("raw_to_address", pa.string()),
    ("raw_amount", pa.string()),
])

# A short window with one rate-only statement (2024-07-31), so the test runs in seconds.
SHORT_FIRST = "2024-07-29"
SHORT_LAST  = "2024-08-02"


class ExampleDaysTest(unittest.TestCase):
    """The default window has the event days the estimation needs."""

    def test_default_window_is_weekdays_with_events_and_pool(self):
        days = synthetic.example_days(synthetic.FIRST_DAY, synthetic.LAST_DAY)
        self.assertTrue(all(date.fromisoformat(d).weekday() < 5 for d in days))

        # 02_rate_sign_usmpd.py fits |s| and s, so it needs three rate-only statements.
        statements = [d for d in fomc_calendar.GROUPS["rate_only"] if d in days]
        minutes    = [d for d in fomc_calendar.GROUPS["minutes"] if d in days]
        pool       = [d for d in days if fomc_calendar.is_ordinary_weekday(d)]
        self.assertGreaterEqual(len(statements), 3)
        self.assertGreaterEqual(len(minutes), 1)
        self.assertGreaterEqual(len(pool), 40)


class SyntheticDataTest(unittest.TestCase):
    """A small synthetic data root has the layout and schema of the real raw inputs."""

    @classmethod
    def setUpClass(cls):
        cls.tmp  = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        subprocess.run([sys.executable, str(CODE_DIR / "example" / "make_synthetic.py"), str(cls.root),
                        "--first", SHORT_FIRST, "--last", SHORT_LAST, "--deposits", "400"],
                       check=True, capture_output=True, text=True)
        cls.files = sorted((cls.root / "googl" / "tron").glob("tron_usdt_usdc_*.parquet"))
        cls.raw   = pa.concat_tables([pq.read_table(path) for path in cls.files])
        cls.truth = json.loads((cls.root / "example_truth.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_raw_files_have_the_export_schema(self):
        self.assertGreater(len(self.files), 1)
        for path in self.files:
            self.assertEqual(pq.read_schema(path).remove_metadata(), EXPORT_SCHEMA)

    def test_decoder_keeps_every_row_except_the_zero_amount_spam(self):
        con = duck.connect(preserve_insertion_order=True)
        con.register("raw_rows", self.raw)
        kept = con.sql(f"SELECT count(*) FROM ({extract.decoded_transfers_sql('raw_rows')})").fetchone()[0]

        zero = sum(1 for word in self.raw.column("raw_amount").to_pylist() if int(word, 16) == 0)
        self.assertGreater(zero, 0)
        self.assertEqual(kept, self.raw.num_rows - zero)

    def test_transfers_fall_on_the_chosen_weekdays(self):
        days = {ts.date().isoformat() for ts in self.raw.column("block_timestamp").to_pylist()}
        self.assertEqual(days, set(synthetic.example_days(SHORT_FIRST, SHORT_LAST)))

    def test_planted_collectors_have_enough_deposit_addresses(self):
        # 02_owners_rule/01_rule_owner_map.py needs at least 10 deposit addresses per collector.
        per_collector = {}
        for collector in self.truth["deposits"].values():
            per_collector[collector] = per_collector.get(collector, 0) + 1
        self.assertEqual(set(per_collector), set(self.truth["collectors"]))
        self.assertGreaterEqual(min(per_collector.values()), 10)

    def test_deposit_addresses_pay_only_their_collector(self):
        deposits = self.truth["deposits"]
        senders  = self.raw.column("raw_from_address").to_pylist()
        targets  = self.raw.column("raw_to_address").to_pylist()
        paid     = [(s, t) for s, t in zip(senders, targets) if s in deposits]
        self.assertGreater(len(paid), 0)
        self.assertTrue(all(deposits[s] == t for s, t in paid))

    def test_event_days_are_the_rate_only_statements_in_the_window(self):
        self.assertEqual(self.truth["event_days"], ["2024-07-31"])

    def test_other_raw_inputs_parse(self):
        with open(self.root / "fred" / "DGS2.csv") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(list(rows[0]), ["observation_date", "DGS2"])

        # USMPD sheets and the surprise file.
        usmpd = self.root / "surprises" / "usmpd"
        for sheet in ("Statements", "Monetary Events"):
            frame = pd.read_excel(usmpd / "USMPD.xlsx", sheet)
            self.assertIn("2024-07-31", set(pd.to_datetime(frame["Date"]).dt.date.astype(str)))
            self.assertIn("UST2Y", frame.columns)
        with open(usmpd / "mps_zip" / "mps.csv") as handle:
            mps = {row["Date"]: row for row in csv.DictReader(handle)}
        self.assertEqual(set(mps["2024-07-31"]), {"Date", "STMT", "PC", "ME"})

        # OFAC parties: Tron base58 addresses that are active in the transfers.
        parties   = json.loads((self.root / "persistence" / "ofac_entity_addrs.json").read_text())
        addresses = {tron.b58hex(a) for listed in parties.values() for a in listed}
        active    = set(self.raw.column("raw_from_address").to_pylist())
        self.assertGreaterEqual(len(parties), 2)
        self.assertTrue(addresses <= active)

    def test_same_seed_gives_the_same_files(self):
        with tempfile.TemporaryDirectory() as other:
            subprocess.run([sys.executable, str(CODE_DIR / "example" / "make_synthetic.py"), other,
                            "--first", SHORT_FIRST, "--last", SHORT_LAST, "--deposits", "400"],
                           check=True, capture_output=True, text=True)
            again = pa.concat_tables([pq.read_table(path) for path in
                                      sorted((Path(other) / "googl" / "tron").glob("*.parquet"))])
        self.assertTrue(again.equals(self.raw))


class SummaryTest(unittest.TestCase):
    """The summary compares the owner map with the planted deposits."""

    def test_rule_owners_counts_correct_wrong_and_other_addresses(self):
        truth     = {"collectors": ["c1", "c2"], "deposits": {"d1": "c1", "d2": "c1", "d3": "c2"}}
        owner_map = pa.table({"addr": ["d1", "d2", "x9"], "owner": ["c1", "c2", "c1"]})

        self.assertEqual(summarize.rule_owners(owner_map, truth), {
            "collectors_planted": 2, "collectors_found": 2, "deposits_planted": 3,
            "deposits_correct": 1, "deposits_wrong": 1, "other_mapped": 1})

    def test_zero_placebo_share_prints_as_a_bound(self):
        self.assertEqual(summarize.p_text(0.0), "p < 0.001")
        self.assertEqual(summarize.p_text(0.1875), "p = 0.188")


@unittest.skipUnless(os.environ.get("RUN_EXAMPLE") == "1", "set RUN_EXAMPLE=1 to run the full example")
class FullExampleTest(unittest.TestCase):
    """The whole example recovers the planted structure."""

    def test_run_recovers_planted_owners_and_jump(self):
        with tempfile.TemporaryDirectory() as root:
            env  = dict(os.environ, EXAMPLE_DIR=root)
            done = subprocess.run(["bash", str(CODE_DIR / "example" / "run_example.sh")],
                                  env=env, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stdout[-3000:] + done.stderr[-3000:])
            summary = json.loads((Path(root) / "summary.json").read_text())

        owners = summary["rule_owners"]
        self.assertEqual(owners["collectors_found"], owners["collectors_planted"])
        self.assertEqual(owners["deposits_correct"], owners["deposits_planted"])
        self.assertEqual(owners["deposits_wrong"], 0)

        jump = summary["rd"]["rule"]["rate_only"]
        self.assertGreater(jump["stat"], 0)
        self.assertLess(jump["p"], 0.05)


if __name__ == "__main__":
    unittest.main()
