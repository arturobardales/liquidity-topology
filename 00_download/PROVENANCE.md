# Provenance of the raw inputs

This file cites the source of each of the raw inputs.
However, nothing in this repository actually downloads data itself. The paths below are relative to the data root (`TOPO_DATA_DIR`).

## Tron transfers: `googl/tron/tron_usdt_usdc_*.parquet`

Every Transfer event of the Tron USDT and USDC contracts.
`tron_usdt_usdc_export.sql` is the query and `01_export_bq.sh` wraps it in `EXPORT DATA`.
The export is 5,000 parquet files from July 2026.

### Vintage of the run

The query was run on 18 July 2026, shortly after 16:52 New York time (EDT).
The latest block in the export is 2026-07-18 20:51:57 UTC and the first file reached the analysis machine no later than 19 July 01:20 EDT.
That arrival bound is loose.
USDT moves on Tron every few seconds, so the latest block marks the run time more closely.
The earliest block is 2019-07-17 19:56:42 UTC.

### Sample

The analysis keeps 2020-01-01 through 2026-07-18.
The query has no date filter and does not remove logs flagged `removed`.
A rerun covers everything up to its own run date, so it does not reproduce the July files exactly.
BigQuery also chooses the number of output files itself.

### The Google data

The query reads the dataset `bigquery-public-data.goog_blockchain_tron_mainnet_us`, called "Tron Blockchain - Preview", through its view `logs`.
Google maintains it, publishes it through Analytics Hub and keeps its location in the US.
Anyone with a Google Cloud project can query it, and the project that runs the query pays for the bytes scanned.
The dataset is made of views over tables that Google keeps private.
The views follow the chain, so the same query returns more rows the later it runs.
The dataset has the views `blocks`, `transactions`, `logs`, `receipts`, `decoded_events` and `tron_internal_transactions` (checked 2026-10-26).

The view `logs` has one row per event log emitted by a contract.
Its columns are `block_hash`, `block_number`, `block_timestamp`, `transaction_hash`, `transaction_index`, `log_index`, `address`, `data`, `topics` and `removed`.
- `address` is the contract that emitted the log. Tron addresses appear in Ethereum form, as 0x plus 20 bytes, without Tron's leading 41 byte.
- `topics` holds 0 to 4 indexed arguments of 32 bytes in hex. For a Transfer event, topic 0 is the event signature, topic 1 the sender and topic 2 the recipient.
- `data` holds the non-indexed arguments. For a Transfer event that is the amount.

### What the export holds

The raw columns are the undecoded Transfer event.
`raw_from_address` and `raw_to_address` are topics 1 and 2, padded to 32 bytes.
`raw_amount` is the data field with 6 decimals.
`01_extract/01_extract_days.py` decodes them and drops zero amounts, self-transfers and amounts of 2^63 micro-dollars or more (none occur).

## Other raw inputs

| Path | What it is | Used by |
|---|---|---|
| `fred/DGS2.csv` | FRED series DGS2, the two-year Treasury constant-maturity yield, daily (columns observation_date, DGS2) | `05_estimation/02_rate_sign_usmpd.py` |
| `surprises/usmpd/USMPD.xlsx` | US Monetary Policy Event-Study Database, sheets Statements and Monetary Events | `05_estimation/02_rate_sign_usmpd.py` |
| `surprises/usmpd/mps_zip/mps.csv` | Monetary policy surprises (columns STMT, PC, ME) computed from `USMPD.xlsx` by the `mps.R` script that the database authors publish at sffed.us/usmpd. The code reads the ME column | `05_estimation/02_rate_sign_usmpd.py` |
| `SDN_ADVANCED.XML` | OFAC Specially Designated Nationals list, advanced XML format | `00_download/02_ofac_addresses.py` |
| `persistence/ofac_entity_addrs.json` | Sanctioned parties and their listed addresses, used for the OFAC pairs of the classifier | `03_owners_classifier/02_classifier_labels.py` |

### OFAC addresses

`SDN_ADVANCED.XML` is the SDN list of the US Treasury's Office of Foreign Assets Control.
It is downloaded from https://sanctionslistservice.ofac.treas.gov/api/PublicationPreview/exports/SDN_ADVANCED.XML.
The copy used for the paper has the date of issue 2026-08-20 and was saved on the analysis machine the same day.
Its SHA-256 is `458e792207c48a21dfca0bcce8a5af19bd780e3a99e7c378793ca15cffd145de`.
The address always serves the current list, so a later download can differ.

`00_download/02_ofac_addresses.py` writes `persistence/ofac_entity_addrs.json` from it.
The file maps each party, by its OFAC FixedRef id, to the sorted digital currency addresses listed for it that start with T or 0x.
Addresses in 0x form are stored in lower case.
Run on the 2026-08-20 list it gives the stored file byte for byte, 63 parties and 381 addresses.
The classifier reads only the Tron addresses, which are 34 characters starting with T.

FOMC meeting dates, QT announcement days and minutes release dates are hard-coded in `common/fomc_calendar.py`.
They follow the Federal Reserve FOMC calendar pages.
