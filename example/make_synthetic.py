"""Write a small seeded synthetic data root in the layout of the real raw inputs.

Inputs:  none
Outputs: <root>/googl/tron/tron_usdt_usdc_*.parquet  transfers in the BigQuery export format
         <root>/fred/DGS2.csv, <root>/surprises/usmpd/USMPD.xlsx and mps_zip/mps.csv
         <root>/persistence/ofac_entity_addrs.json and <root>/example_truth.json (the planted structure)
Usage:   python make_synthetic.py <root> [--first YYYY-MM-DD] [--last YYYY-MM-DD] [--deposits N] [--seed S]

The default window has three rate-only FOMC statements, two minutes releases and 70 ordinary weekdays.
Planted: deposit addresses that forward to collectors, cycles among large participants and
extra cycles from 14:00 to 17:00 New York time on the statement days.
"""
import argparse
import csv
import hashlib
import json
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import fomc_calendar


# --- Constants ---

# Window: 2024-06-12, 07-31 and 09-18 are rate-only statements, 07-03 and 08-21 minutes releases.
FIRST_DAY = "2024-06-10"
LAST_DAY  = "2024-09-20"
SEED      = 0

# Participants.
N_COLLECTORS    = 20     # exchange hot wallets, each collects from its deposit addresses
N_DEPOSITS      = 12000  # deposit addresses, one per customer. 01_classifier_pairs.py samples 1 in 200
N_MARKET_MAKERS = 30     # large participants that trade in cycles with each other and the collectors
N_SOURCES       = 5      # treasury addresses that only send, so their flows never close a cycle
N_SINKS         = 10     # cold wallets that only receive
N_MERCHANTS     = 100    # receive retail payments and sweep half of each day's takings
N_OFAC_PARTIES  = 10     # sanctioned parties for the OFAC check of the classifier
OFAC_ADDRESSES  = 15     # addresses per party, all first funded by one party funder

# Activity rates. Per-hour counts are Poisson draws. The large-flow counts are high enough that
# the hourly circulating share varies by about 0.05, so three event days show the jump clearly.
CYCLES_PER_HOUR   = 30   # ordinary cycles among the large participants
BURST_PER_HOUR    = 90   # extra cycles in each burst hour of a statement day
BURST_HOURS_NY    = (14, 15, 16)  # New York hours of the burst, right after the 14:00 statement
ONE_WAY_PER_HOUR  = 90   # source-to-hub and hub-to-sink transfers each
BUSY_HOURS_NY     = range(7, 21)  # New York hours in which the large flows run at full rate
QUIET_RATE        = 0.25          # their rate in the other hours, as a share of the full rate
RETAIL_PER_DAY    = 600  # retail payments from customers to merchants
DEPOSITS_PER_DAY  = 0.03 # extra deposit events per deposit address and day of the window
FUNDINGS_PER_DAY  = 0.01 # extra withdrawals per customer address and day of the window
SPAM_SHARE        = 0.01 # zero-amount rows (address poisoning), dropped by the decoder
N_POISONERS       = 5    # addresses that send the spam
USDC_SHARE        = 0.1  # rows emitted by the USDC contract

# Median dollar amounts, lognormal. The large flows vary less, which also steadies the share.
SIGMA       = 0.8     # log spread of the retail, deposit and OFAC amounts
HUB_SIGMA   = 0.3     # log spread of the cycle and one-way amounts
CYCLE_USD   = 40_000  # first leg of a cycle
ONE_WAY_USD = 50_000  # source-to-hub and hub-to-sink transfer
DEPOSIT_USD = 300     # customer payment into a deposit address
FUNDING_USD = 500     # withdrawal from a collector to a customer address
RETAIL_USD  = 50      # retail payment to a merchant
OFAC_USD    = 2_000   # payment of a party address, its first funding is five times this

# Raw file layout. Tron makes a block every 3 seconds.
N_FILES    = 4           # export files, the rows are shuffled across them as in the real export
BASE_BLOCK = 62_000_000  # block number at BASE_TS
BASE_TS    = int(datetime(2024, 6, 1, tzinfo=timezone.utc).timestamp())

NY          = ZoneInfo("America/New_York")
BASE58      = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"  # Tron address alphabet
PADDING     = "0" * 24  # topics carry the 20-byte address left-padded to 32 bytes
DAY_SECONDS = 86400


# --- Helpers ---

def example_days(first, last):
    """Return the weekdays from first to last, both included, as YYYY-MM-DD strings."""
    day, end, days = date.fromisoformat(first), date.fromisoformat(last), []
    while day <= end:
        if day.weekday() < 5:
            days.append(day.isoformat())
        day += timedelta(days=1)
    return days


def day_start(day):
    """Return the unix second of UTC midnight of a day."""
    return int(datetime.fromisoformat(day).replace(tzinfo=timezone.utc).timestamp())


def ny_hour_start(day, hour):
    """Return the unix second at which a New York clock hour of a day starts."""
    local = datetime.fromisoformat(day).replace(hour=hour, tzinfo=NY)
    return int(local.timestamp())


def tron_base58(address_hex):
    """Return the Tron base58 form (prefix 0x41, 4-byte double-SHA256 checksum) of a 20-byte hex address."""
    payload  = b"\x41" + bytes.fromhex(address_hex)
    checksum = hashlib.sha256(hashlib.sha256(payload).digest()).digest()[:4]
    value    = int.from_bytes(payload + checksum, "big")
    text     = ""
    while value:
        value, digit = divmod(value, 58)
        text = BASE58[digit] + text
    return text


class Generator:
    """Seeded draws of addresses, amounts and times, and the list of transfers built so far."""

    def __init__(self, seed):
        self.rng  = np.random.default_rng(seed)
        self.seen = set()
        self.rows = []  # (unix second, src, dst, micro-dollars)

    def addresses(self, n):
        """Return n new distinct addresses as 20-byte lower-case hex."""
        out = []
        while len(out) < n:
            text = self.rng.bytes(20).hex()
            if text not in self.seen:
                self.seen.add(text)
                out.append(text)
        return out

    def pick(self, items):
        """Return one item of a sequence, drawn uniformly. Faster than rng.choice on long lists."""
        return items[int(self.rng.integers(len(items)))]

    def usd(self, median, sigma=SIGMA):
        """Return one lognormal dollar amount with the given median and log spread."""
        return float(median * np.exp(sigma * self.rng.standard_normal()))

    def pay(self, ts, src, dst, dollars):
        """Record one transfer at unix second ts."""
        self.rows.append((int(ts), src, dst, max(1, int(round(dollars * 1e6)))))


# --- Participants ---

def make_participants(gen, n_deposits):
    """Return a dict of address lists and the customer structure."""
    p = {
        "collectors":    gen.addresses(N_COLLECTORS),
        "market_makers": gen.addresses(N_MARKET_MAKERS),
        "sources":       gen.addresses(N_SOURCES),
        "sinks":         gen.addresses(N_SINKS),
        "merchants":     gen.addresses(N_MERCHANTS),
    }
    p["hubs"] = p["collectors"] + p["market_makers"]

    # Customers: one deposit address each, at collector number (customer mod N_COLLECTORS),
    # and one to three addresses of their own that pay into it.
    p["deposits"]  = gen.addresses(n_deposits)
    p["home"]      = [p["collectors"][u % N_COLLECTORS] for u in range(n_deposits)]
    p["customers"] = [gen.addresses(1 + int(gen.rng.integers(0, 3))) for _ in range(n_deposits)]
    p["retail"]    = [a for owned in p["customers"] for a in owned]

    # Sanctioned parties: a funder each and addresses that share counterparties.
    p["ofac"] = [{"funder": gen.addresses(1)[0], "addresses": gen.addresses(OFAC_ADDRESSES),
                  "counterparties": gen.addresses(3)} for _ in range(N_OFAC_PARTIES)]
    return p


# --- Transfers ---

def cycles(gen, hubs, start, count):
    """Add count cycles of 3 to 5 hubs in the hour that begins at start."""
    for _ in range(count):
        k       = int(gen.rng.integers(3, 6))
        members = gen.rng.choice(len(hubs), k, replace=False)
        amount  = gen.usd(CYCLE_USD, HUB_SIGMA)
        ts      = start + int(gen.rng.integers(0, 3000))
        for j in range(k):
            # Each leg is a little larger than the last, so the cycle carries the first amount.
            gen.pay(ts, hubs[members[j]], hubs[members[(j + 1) % k]], amount * (1 + 0.02 * j))
            ts += int(gen.rng.integers(5, 120))


def hourly_flows(gen, p, day, burst):
    """Add the cycles and the one-way hub flows of every UTC hour of a day."""
    burst_starts = {ny_hour_start(day, hour) for hour in BURST_HOURS_NY} if burst else set()
    for hour in range(24):
        start = day_start(day) + 3600 * hour
        local = datetime.fromtimestamp(start, NY).hour
        rate  = 1.0 if local in BUSY_HOURS_NY else QUIET_RATE
        cycles(gen, p["hubs"], start, int(gen.rng.poisson(rate * CYCLES_PER_HOUR)))
        if start in burst_starts:
            cycles(gen, p["hubs"], start, int(gen.rng.poisson(BURST_PER_HOUR)))

        # One-way flows into the hubs from sources and out of the hubs to sinks.
        for _ in range(int(gen.rng.poisson(rate * ONE_WAY_PER_HOUR))):
            gen.pay(start + gen.rng.integers(0, 3600), gen.pick(p["sources"]),
                    gen.pick(p["hubs"]), gen.usd(ONE_WAY_USD, HUB_SIGMA))
        for _ in range(int(gen.rng.poisson(rate * ONE_WAY_PER_HOUR))):
            gen.pay(start + gen.rng.integers(0, 3600), gen.pick(p["hubs"]),
                    gen.pick(p["sinks"]), gen.usd(ONE_WAY_USD, HUB_SIGMA))


def retail(gen, p, day):
    """Add the retail payments of a day and the merchants' sweeps of half their takings."""
    takings = {}
    for _ in range(int(gen.rng.poisson(RETAIL_PER_DAY))):
        merchant = int(gen.rng.integers(N_MERCHANTS))
        amount   = gen.usd(RETAIL_USD)
        gen.pay(day_start(day) + gen.rng.integers(0, 79200), gen.pick(p["retail"]),
                p["merchants"][merchant], amount)
        takings[merchant] = takings.get(merchant, 0.0) + amount

    # A sweep of half keeps merchants from looking like deposit addresses.
    for merchant, amount in sorted(takings.items()):
        gen.pay(day_start(day) + 79200 + merchant, p["merchants"][merchant],
                p["collectors"][merchant % N_COLLECTORS], amount / 2)


def deposit_flows(gen, p, days):
    """Add customer payments into deposit addresses, their forwards and the customers' withdrawals."""
    for u, deposit in enumerate(p["deposits"]):
        collector = p["home"][u]

        # Each deposit event: a customer address pays in, the deposit forwards it all minutes later.
        for _ in range(1 + int(gen.rng.poisson(DEPOSITS_PER_DAY * len(days)))):
            ts     = day_start(gen.pick(days)) + int(gen.rng.integers(0, 82800))
            amount = gen.usd(DEPOSIT_USD)
            gen.pay(ts, gen.pick(p["customers"][u]), deposit, amount)
            gen.pay(ts + int(gen.rng.integers(60, 1800)), deposit, collector, amount)

        # Withdrawals from the home collector fund the customer's addresses.
        for address in p["customers"][u]:
            for _ in range(1 + int(gen.rng.poisson(FUNDINGS_PER_DAY * len(days)))):
                ts = day_start(gen.pick(days)) + int(gen.rng.integers(0, DAY_SECONDS))
                gen.pay(ts, collector, address, gen.usd(FUNDING_USD))


def ofac_flows(gen, p, days):
    """Add the funding of every party address on the first day and its payments to party counterparties."""
    for party in p["ofac"]:
        for address in party["addresses"]:
            gen.pay(day_start(days[0]) + int(gen.rng.integers(0, 3600)), party["funder"], address,
                    gen.usd(OFAC_USD) * 5)
            for _ in range(3):
                ts = day_start(gen.pick(days)) + int(gen.rng.integers(3600, DAY_SECONDS))
                gen.pay(ts, address, gen.pick(party["counterparties"]), gen.usd(OFAC_USD))


# --- Write ---

def topic(address_hex):
    """Return the 32-byte topic form of an address."""
    return "0x" + PADDING + address_hex


def write_transfers(gen, root):
    """Shuffle the transfers, add zero-amount spam rows and write them as N_FILES export files."""
    rows = list(gen.rows)

    # Address-poisoning spam: zero amounts from a few poisoners to recent recipients.
    poisoners = gen.addresses(N_POISONERS)
    real      = len(rows)
    for i in gen.rng.choice(real, int(SPAM_SHARE * real), replace=False):
        ts, _, dst, _ = rows[i]
        rows.append((ts + 1, poisoners[i % N_POISONERS], dst, 0))

    order   = gen.rng.permutation(len(rows))
    rows    = [rows[i] for i in order]
    symbols = np.where(gen.rng.random(len(rows)) < USDC_SHARE, "USDC", "USDT")

    table = pa.table({
        "block_number":     pa.array([BASE_BLOCK + (r[0] - BASE_TS) // 3 for r in rows], pa.int64()),
        "transaction_hash": pa.array(["0x" + gen.rng.bytes(32).hex() for _ in rows], pa.string()),
        "block_timestamp":  pa.array([r[0] * 1_000_000 for r in rows], pa.timestamp("us")),
        "token_symbol":     pa.array(symbols.tolist(), pa.string()),
        "raw_from_address": pa.array([topic(r[1]) for r in rows], pa.string()),
        "raw_to_address":   pa.array([topic(r[2]) for r in rows], pa.string()),
        "raw_amount":       pa.array(["0x" + format(r[3], "064x") for r in rows], pa.string()),
    })

    folder = root / "googl" / "tron"
    folder.mkdir(parents=True, exist_ok=True)
    size = -(-len(rows) // N_FILES)
    for k in range(N_FILES):
        pq.write_table(table.slice(k * size, size), folder / f"tron_usdt_usdc_{k:012d}.parquet")
    return len(rows)


def write_rates(gen, root, days, events):
    """Write the two-year yield and the policy surprises of every FOMC day in the window."""
    # FRED DGS2: a random walk in percent on every weekday from two weeks before the window.
    weekdays = example_days((date.fromisoformat(days[0]) - timedelta(days=14)).isoformat(), days[-1])
    level    = 4.70 + np.cumsum(gen.rng.normal(0, 0.04, len(weekdays)))
    (root / "fred").mkdir(parents=True, exist_ok=True)
    with open(root / "fred" / "DGS2.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["observation_date", "DGS2"])
        writer.writerows([d, f"{v:.2f}"] for d, v in zip(weekdays, level))

    # Surprises in percent, which the code turns into basis points. Distinct sizes and both
    # signs, so |s| and s are separately identified with three statements.
    fomc_days = [d for d in fomc_calendar.FOMC if days[0] <= d <= days[-1]]
    surprise  = {d: float(gen.pick([-1, 1]) * gen.rng.uniform(0.02, 0.12)) for d in fomc_days}
    if len(events) >= 2:
        surprise[events[0]], surprise[events[1]] = abs(surprise[events[0]]), -abs(surprise[events[1]])

    usmpd = root / "surprises" / "usmpd"
    (usmpd / "mps_zip").mkdir(parents=True, exist_ok=True)
    with open(usmpd / "mps_zip" / "mps.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["Date", "STMT", "PC", "ME"])
        for d in fomc_days:
            writer.writerow([d, surprise[d] * 0.8, "NA", surprise[d]])

    sheet = pd.DataFrame({"Date": pd.to_datetime(fomc_days),
                          "UST2Y": [surprise[d] * 1.5 for d in fomc_days]})
    with pd.ExcelWriter(usmpd / "USMPD.xlsx") as writer:
        sheet.to_excel(writer, sheet_name="Statements", index=False)
        sheet.to_excel(writer, sheet_name="Monetary Events", index=False)


def write_ofac(root, p):
    """Write the sanctioned parties and their Tron addresses."""
    parties = {str(1000 + k): sorted(tron_base58(a) for a in party["addresses"])
               for k, party in enumerate(p["ofac"])}
    (root / "persistence").mkdir(parents=True, exist_ok=True)
    (root / "persistence" / "ofac_entity_addrs.json").write_text(json.dumps(parties, indent=1))


def write_truth(root, p, days, events, first, last, seed):
    """Write the planted structure that the summary compares the pipeline results with."""
    truth = {
        "seed": seed, "first_day": first, "last_day": last, "days": len(days),
        "event_days": events, "burst_hours_ny": list(BURST_HOURS_NY),
        "collectors": [topic(a) for a in p["collectors"]],
        "deposits": {topic(d): topic(c) for d, c in zip(p["deposits"], p["home"])},
        "market_makers": [topic(a) for a in p["market_makers"]],
    }
    (root / "example_truth.json").write_text(json.dumps(truth, indent=1))


def main():
    """Build the synthetic data root."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="data root to write, used as TOPO_DATA_DIR")
    parser.add_argument("--first", default=FIRST_DAY)
    parser.add_argument("--last", default=LAST_DAY)
    parser.add_argument("--deposits", type=int, default=N_DEPOSITS)
    parser.add_argument("--seed", type=int, default=SEED)
    options = parser.parse_args()

    gen    = Generator(options.seed)
    days   = example_days(options.first, options.last)
    events = [d for d in fomc_calendar.GROUPS["rate_only"] if d in days]

    # Transfers, in a fixed order so the seed fixes every draw.
    p = make_participants(gen, options.deposits)
    for day in days:
        hourly_flows(gen, p, day, burst=day in events)
        retail(gen, p, day)
    deposit_flows(gen, p, days)
    ofac_flows(gen, p, days)

    # Raw files and the planted structure.
    options.root.mkdir(parents=True, exist_ok=True)
    n_rows = write_transfers(gen, options.root)
    write_rates(gen, options.root, days, events)
    write_ofac(options.root, p)
    write_truth(options.root, p, days, events, options.first, options.last, options.seed)
    print(f"synthetic data: {n_rows:,} raw rows on {len(days)} weekdays, statement days {', '.join(events)}")


if __name__ == "__main__":
    main()
