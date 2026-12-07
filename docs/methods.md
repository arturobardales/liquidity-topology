# Methods notes

This document explains methodological and implementation choices that warrant more detail than code comments, with references to the relevant scripts.

## Stage 01: Data extraction

Scripts: `01_extract/01_extract_days.py`, `02_consolidate_days.py`, `03_daily_activity.py`.

### Why DuckDB

Stage 01 uses SQL through `common/duck.connect` for readability, auditability, and memory efficiency. DuckDB supports disk spilling, allowing the largest months (approximately 45 GB) to run under a 40 GB memory limit. It also handles partitioned Parquet files and hexadecimal parsing directly.

Polars is unavailable in the environment and has a less stable API. PyArrow requires lower-level aggregation and custom hexadecimal parsing. The largest months exceed pandas' memory capacity.

### Extraction and daily activity

- The 5,000 raw files span all dates, so extraction partitions them by month.
- Transfer amounts occupy the low 64 bits of the 32-byte data word. Rows with nonzero high bits are excluded.
- Zero-value transfers are excluded because they are predominantly address-poisoning spam.
- Consolidation and daily activity run monthly, skipping completed months on reruns.
- `03_daily_activity.py` produces the daily payment counts and values reported in the paper.

### Within-block ordering

The export lacks a log index, so transfers within a block cannot be ordered chronologically. Daily files are stably sorted by `(ts, block)`, breaking ties by directory listing order and within-file row position. This reproduces the stored files and their `tid` labels exactly.

Sorting files by name instead reorders 3–8% of rows on tested days (760 of 22,662 on 2020-01-03 and 1,498 of 18,171 on 2020-01-15).

Because directory listing and extraction order are not fixed, fresh extractions may assign different `tid` labels. Downstream results are unaffected: within-owner shares and network measures aggregate over days or hours.

### Numerical precision

Deposit evidence compares integer micro-dollar sums, cast to double, against 90% of daily receipts. These sums are exact below 2^53 micro-dollars (approximately $9 billion per address-day).

The dollar columns `sent` and `recv` accumulate `amt / 1e6` chronologically to reproduce stored values bit-for-bit. Unordered summation can change the final bit.

## Stages 02–03: Ownership

### Rule-based ownership

Script: `01_rule_owner_map.py`.

Adapted from Victor (2020), the deposit rule assigns an address to collector C if:

- It sent on at least one day.
- It sent exclusively to C (`days_single = days_sent` and `dmin = dmax`).
- It forwarded at least 90% of daily receipts to one recipient on at least `MIN_FWD_DAYS` days.
- C has at least `MIN_DEP` qualifying deposit addresses.

Repeated self-joins resolve ownership chains to their ultimate owner. Addresses unresolved after `MAX_CHAIN_STEPS` remain unmerged.

`04_rule_owner_transfers.py` assigns owners to both transfer endpoints and flags same-owner transfers as `internal`. The retained columns, `amt` and `internal`, feed `06_within_owner_shares.py`.

Completed months are skipped; interrupted months are cleared before rewriting.

### Classifier sampling and labels

Scripts: `01_classifier_pairs.py`, `02_classifier_labels.py`.

Deposit addresses are sampled using `hash(addr) % DEPOSIT_SAMPLE = 0`. Because hashing is DuckDB-version-dependent, different versions may produce different samples.

The sample records every payer and its corresponding deposit collector. Label construction retains deposits with `MIN_PAYERS` to `MAX_PAYERS` distinct payers.

Following Victor (2020), weak supervision assumes that each deposit address belongs to one customer:

- **Positive:** two addresses paying into the same sampled deposit with 2 to `MAX_PAYERS` lifetime payers. Addresses paying into more than `MAX_DEPOSITS_PER_PAYER` sampled deposits are excluded as services.
- **Hard negative:** addresses paying into different deposits of the same collector, with no shared sampled deposit.
- **Easy negative:** addresses paying into deposits of different collectors.

Each positive is matched with one hard and one easy negative.

External validation uses Tron addresses listed by OFAC for the same (`ofac_same`) or different (`ofac_cross`) sanctioned parties. The model trained on all labelled pairs produces `ofac_auc`.

### Pair features

Script: `03_classifier_features_cpp.sh`; implementation: `cpp_src/features.cpp`, above `feats`.

The classifier uses 28 features derived from lifetime address covariates, organized into seven groups:

| Group | Features |
|---|---|
| Age | `d_first`, `d_last`: absolute first- and last-seen differences in days; `life_overlap`: active-period intersection over union. |
| Frequency | `d_ldays`: absolute difference in ln(1 + active days); `d_months`, `d_rate`: differences in active months and activity rates; `min_ldays`. |
| Size | `s_lsent`, `d_lsent`, `s_lrecv`, `d_lrecv`: sums and absolute differences in ln(1 + value); `d_lnout`, `d_lnin`: absolute differences in outgoing and incoming payment counts. |
| Timing | `hour_cos`, `hour_js`: cosine similarity and Jensen–Shannon distance of hourly profiles; `peak_gap`: circular peak-hour difference; `wday_cos`: weekday-profile cosine similarity. |
| Funder | `same_funder`, `funded_other`, `fan_min`, `fan_max`: log-transformed funder fan-out; `d_fund_h`: hours between first fundings. |
| Forwarding | `fwd_max`, `fwd_min`: maximum and minimum shares of active days forwarding at least 90%. |
| Neighbours | `nb_overlap`: common counterparties; `nb_jaccard`; `nb_degmin`: ln(1 + smaller degree); `direct_link`: direct transfer indicator. |

Lifetime counterparty lists from `graph.cpp` exclude all deposit addresses in the owner map to prevent label leakage.

### Sampling reproducibility

All draws use a generator initialized with `SEED`. Negative and OFAC sampling depend on DuckDB row order and Python set iteration order; positive sampling depends on neither.

Single-threaded DuckDB and `PYTHONHASHSEED=0` produce identical pairs across runs. The stored `pairs_features.parquet`, however, was generated with 16 DuckDB threads and no fixed Python hash seed. Regenerating it therefore changes the sampled pairs.

### Classifier training

Script: `04_classifier_train.py`.

- `train_feats.bin` contains a 16-byte header (row and column counts as uint64), followed by row-major float32 features.
- Rows follow `pairs_features.parquet`, whose `kind` identifies training (`pos`, `hard`, `easy`) and validation (`ofac_same`, `ofac_cross`) pairs.
- Evaluation uses five-fold cross-validation grouped by collector.
- `cv_cpp.json` stores the reported `catboost.auc` and `catboost.ofac_auc`.
- Training and network-wide scoring share the feature implementation in `cpp_src/features.cpp`.

To reproduce the stored model, retain `ownermodel/pairs_features.parquet` and `cpp/train_feats.bin`, then rerun script 04 with its fixed 16-thread configuration. This reproduces both AUCs exactly and matches the shipped `model/catboost_model.cpp`, except for header comments.

CatBoost results depend on thread count: one thread produces an OFAC AUC of 0.854, versus the stored 0.861 (reported as 0.86).

### Candidate generation and clustering

Script: `05_classifier_score_cluster_cpp.sh`.

The paper's classifier (`features_score score_all`, cap 20) considers all addresses independently of rule-based clusters. Candidate pairs are:

- **Neighbour:** addresses sharing a counterparty with 2–20 neighbours in `graph_all.cpp`.
- **Sibling:** addresses sharing a first funder that funded at most 20 addresses.
- **Funding:** an address and its first funder, subject to the same fan-out limit (`MAX_FAN`).

`cluster` merges pairs with p ≥ 0.99, without a cluster-size cap or reference to the deposit-address map.

`owner_apply` writes daily total and within-owner transfers to `owner_c99all/_stats.csv`.

## Stage 04: Network measures

### Implementation and definitions

**`01_custodial_flag.py`**

Writes to a temporary file before renaming, preventing readers from accessing partial output.

**`02_time_bins_cpp.sh`**

Reads `own.bin` and `user_c99all.bin` directly from `$TOPO_DATA_DIR/daily/cpp`, bypassing `TOPO_OUT_DIR`. Both files must exist there.

The `--days` option creates a temporary data root linking the required inputs and selected edge files. A second run produces five-minute wallet-network bins in `bins5.csv`. All networks share the same nonempty five-minute bins.

**`03_hourly_circulation.py`**

Drops within-node transfers and aggregates remaining transfers by node pair.

Netting efficiency is:

η = 1 − sum of positive net inflows / gross value.

Maximum circulation (`circ`) is computed by linear programming within each strongly connected component, using capacities in $1,000 units and the retry procedure below.

**`04_hourly_cycles.py`**

Constructs a descending value filtration, retaining edges with weight w ≥ q.

- `b1(q)`: sum of E − V + 1 over nontrivial components, evaluated at $0, $10, $100, $1k, $10k, $100k, and $1m.
- `b1_robust`: b1($10k) / b1(0).
- `b1_birth_med`: interpolated log10 dollar threshold at which b1 falls to half its initial value.
- `circ_q4`: maximum circulation using edges worth at least $10k.

**`05_hourly_retention.py`**

Measures whether net receipts in hour t are subsequently released in hour t+1, using hours through 20:00.

- `absorbed`: total net inflow to net receivers in hour t.
- `re-released`: sum, across those receivers, of the smaller of current net inflow and next-hour net outflow.
- `retained`: 1 − re-released / absorbed.

**`06_circ_by_type.py`**

Aggregates transfers by address pair, excluding self-transfers. Edge flows from one optimal circulation solution are classified by endpoint type.

Custodial owners contain at least two addresses; hubs are the hour's 100 largest nodes by gross value.

- `circ_cc`, `circ_cs`, `circ_ss`: custodial, mixed, and self-custody endpoint pairs.
- `circ_hh`, `circ_ho`, `circ_oo`: hub, mixed, and non-hub endpoint pairs.

**`07_time_filtration.py`**

For anchor t0, G(D) contains transfers in [t0, t0 + D minutes). Nested windows accumulate payments, so a directed cycle appears when its final leg arrives.

Maximum circulation is nondecreasing in D. The measure `b1` sums E − V + 1 over nontrivial components.

**`08_netting_need.py`**

`need_W` sums each node's maximum cumulative net debit across settlement batches of W seconds.

Timestamps are floored to W, and transfers within each batch settle simultaneously. W = 1 represents real-time settlement with receipt reuse; W = 86400 represents end-of-day multilateral netting.

**`09_five_minute_sample.py`**

Reproduces the sample count for an unshipped model regressing five-minute bins on their one-day and one-week lags, with date and bin-of-week fixed effects.

An observation requires transfers in both lagged bins. All bins use New York time.

### Linear-programming retry paths

Scripts: `04_network_measures/03_hourly_circulation.py`, `common/network.py`.

Both implementations solve one maximum-circulation linear program per strongly connected component, retrying failed solutions with alternative scalings and solvers. Their distinct numerical procedures are retained to preserve stored results.

| | Hourly circulation | `common/network.py` (`max_circ`) |
|---|---|---|
| Used for | `hourly_circ.csv`: circulating share, gross, η | Cycles, retention, circulation by type, time filtration |
| Attempts | 3 | 4 |
| Scale and solver | 1e3 highs; 1e6 highs; 1e3 highs-ipm | Same three, then 1e4 highs |
| Component circulation | `-fun * scale` | Sum of `x * scale`, clipped to capacities |
| Failure | NaN; `lp_failed` counts edges | Total circulation is NaN |

Both procedures yield the same optimum upon convergence but may differ when a solver terminates early.

All 83,574 hour-network observations in the hourly circulation file have `lp_failed = 0`.

## Stage 05: Estimation

### Regression discontinuity in time

Scripts: `common/rd.py`, `05_estimation/01_hourly_rd.py`, `03_circ_type_rd.py`, `04_time_filt_rd.py`.

The observation unit is a network-hour between 08:00 and 20:00 New York time. The running variable m is the hour's midpoint relative to the 14:00 FOMC release, measured in hours.

The regression uses triangular weights:

w = 1 − |m| / h,

where h is the bandwidth. The main specification uses three hours, with two-, four-, and six-hour robustness checks.

The model is:

y = date FE + weekday-by-hour FE + Event × (γ₁m + γ₂m × Post + τ × Post).

Date fixed effects absorb common daily variation; weekday-by-hour effects absorb recurring intraday patterns. Both are estimated jointly over event and comparison days.

The coefficient τ measures the 14:00 discontinuity on event days relative to ordinary weekdays.

Fixed effects are removed through weighted alternating projections (`wdemean`) with a convergence tolerance of 1e-11.

### Event and comparison samples

The comparison sample comprises ordinary weekdays from 2021 onward, excluding all FOMC statement and minutes release dates.

Two event groups are used:

- **Rate-only:** 38 scheduled statements since 2021 without balance-sheet announcements.
- **Minutes:** releases corresponding to those same 38 meetings, rather than all 45 minutes releases since 2021.

Six meetings announced balance-sheet changes:

2021-11-03, 2022-01-26, 2022-05-04, 2024-05-01, 2025-03-19, and 2025-10-29.

Their statements and minutes are excluded from both event groups and the comparison sample. All dates are stored in `common/fomc_calendar.py`.

### Placebo inference

Scripts: the RD scripts above and `07_fomc_hourly_event_study.py`.

Given the small event sample, inference uses placebo distributions rather than large-sample standard errors.

For each estimate, 2,000 sets of ordinary weekdays are drawn, matching the number of actual event days. The model is re-estimated using each set as placebo events.

- `se`: standard deviation of placebo estimates.
- `p`: proportion of placebo estimates at least as large as the actual estimate in absolute value.
- Event-study bands: 5th–95th percentiles of placebo estimates.

Exact random draws matter for reproducing inference across the 12 outcomes.

### Random-number reproducibility

`01_hourly_rd.py` assigns each network–outcome–bandwidth–group cell an independent random stream:

`default_rng([0, crc32("<net>|<outcome>|<bandwidth>|<group>")])`

`04_time_filt_rd.py` and `07_fomc_hourly_event_study.py` use analogous network–group keys.

Unlike Python's process-dependent string hash, `crc32` provides a stable seed. Independent streams make results invariant to execution order, omitted cells, and parallelization.

A full Stage 05 rerun exactly reproduces all shared keys in the stored results, including `se` and `p`.

Two scripts retain shared random streams:

- `02_rate_sign_usmpd.py`: requires all five surprise measures and all three networks in their default order (`rule`, `class99all`, `wallet`).
- `03_circ_type_rd.py`: requires the default `OUTCOMES` order.

Unreported surprise measures consume permutation draws without computing estimates. Removing these draws would change subsequent reported inference.

### Monetary policy surprises

Script: `05_estimation/02_rate_sign_usmpd.py`.

The size-versus-direction specification interacts the 14:00 discontinuity with the ME monetary policy surprise (`mps_me`) from the San Francisco Fed's US Monetary Policy Event-Study Database (USMPD).

ME covers the statement and press conference and is measured in basis points. The input, `mps.csv`, is generated from `USMPD.xlsx` using the database authors' published R script.

Two regressors enter after 14:00 on event days:

- |s|: absolute surprise, measuring magnitude.
- s: signed surprise, measuring direction.

Inference permutes surprises across event days 2,000 times. Standard errors are the standard deviations of permuted coefficients; p-values are absolute-tail proportions.

Four additional measures remain in the permutation sequence:

| Measure | Definition |
|---|---|
| `d2y` | Close-to-close two-year yield change |
| `mps_stmt` | Statement-window policy surprise |
| `ust2y_stmt` | Statement-window two-year Treasury yield change |
| `ust2y_me` | Statement-plus-press-conference two-year Treasury yield change |

Their estimates are neither computed nor reported, but their permutation draws preserve the shared random stream.

### Additional estimation specifications

**`04_time_filt_rd.py`**

Windows of up to 60 minutes use the RD specification across anchors 11:00–16:00 with a three-hour bandwidth.

Closed share and two- and four-hour windows use only the 14:00 anchor:

y = weekday FE + calendar-week FE + τ × Event + ε.

Within each network, 2,000 placebo sets are drawn once per event group (`rate_only` or `minutes`) and reused across windows and statistics.

**`07_fomc_hourly_event_study.py`**

βₖ measures the event group's circulating share in hour k relative to 13:00, net of the corresponding contrast on ordinary weekdays. Confidence bands are the 5th–95th percentiles of placebo βₖ estimates.

## Release scope

The release retains computations used by the paper and their original output column names. Unused code, columns, keys, options, and outputs are excluded and documented in `archive/README.md`.

The full bandwidth grid in `01_hourly_rd.py` and all five surprise measures in `02_rate_sign_usmpd.py` remain necessary for reported robustness checks and exact permutation reproducibility.

## Fixed inputs and supporting scripts

- `common/fomc_calendar.py`: hard-coded FOMC statement, balance-sheet announcement, and minutes dates from the Federal Reserve's current and historical calendars. No runtime scraping is required.
- `data/daily`: fixed inter-stage paths, including `fedwire/custodial.bin`, `cpp/edges/`, and `hourly_conv.csv`.
- `common/edges.py`: binary edge records contain sender ID, receiver ID, Unix timestamp, padding, and amount in micro-units.
- `tools/compare.py`: PDF comparison tolerance is 0.0005, substantially above the shipped figures' observed pixel-difference share of 0.00000.
