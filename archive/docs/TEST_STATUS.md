# Test status of the C++ programs

What was run against which programs. Paths are relative to the release folder.

## Smoke test on one real day

`tests/test_cpp_smoke.sh` runs `encode` and `bins` on one real day (2020-01-01).
It checks two things.
- `encode` gives the same edge multiset as the stored edge file.
- `bins 3600` gives the stored hourly payments and value for the wallet network
  and for the owner network (rule, from `own.bin`). The test cuts a small `own.bin`
  from the real one, keeping the real owner ids, so the rows match the stored file.
  The stored file has five more columns, which the release no longer writes.

The test needs `TOPO_DATA_DIR` and the built programs. See the header of the script.

## Chain test on a 3-day sample

The owner chain was run end to end on a 3-day sample root and compared with the
output of the original sources.

Order of the run: `encode`, `graph`, `graph_all`, `features train`,
`features_score score_all 20`, `cluster 0.99 1000 c99all scores_all_cap20.bin`,
`owner_apply own.bin` and `owner_apply user_c99all.bin`.

Result: every output file is byte-identical to the original, except the seconds
line of `encode_stats.txt` and `graph_stats.txt`, which now stops after the graph
sizes and equals the first lines of the original. This holds with `TOPO_DATA_DIR`.
It was rerun after the modes that do not feed the paper were cut.

`bins` was also run on seven real days (the six stage 04 sample days and 2020-01-01)
for the wallet, rule and classifier networks. Its four columns equal the first four
columns of the build before the cut, on all 504 rows.

| Program | Status |
|---|---|
| encode | smoke test on a real day, chain-tested on the 3-day sample |
| bins | smoke test on a real day (wallet and rule networks), seven days identical to the build before the cut |
| graph | chain-tested on the 3-day sample |
| graph_all | chain-tested on the 3-day sample |
| features | chain-tested on the 3-day sample (train) |
| features_score | chain-tested on the 3-day sample (score_all) |
| cluster | chain-tested on the 3-day sample |
| owner_apply | chain-tested on the 3-day sample |

## Not run

None of the programs has been run on the full data in this release.
The 3-day sample is too small to check speed or memory.

# Test status of stages 00 to 03 (provenance, extraction, ownership)

"Run" means the script ran on real data in a scratch folder and its output was compared with the stored intermediates. "Logic-diffed, not run" means the script was read line by line against its source and not executed. Each such script lists the differences.

## Run

| Script | Check |
|---|---|
| `tests/test_extract.py` | Unit test of the Transfer decoding SQL: padded topics and hex amounts (also upper-case hex) decode to lower-case (src, dst, amt). Zero amounts, self-transfers in any letter case, amounts with high bits set or of 2^63 or more, malformed amount words, missing topics and rows outside [2020-01-01, 2026-08-01) are dropped. |
| `tests/test_consolidate.py` | Unit test on a small synthetic month: days_sent, days_single and days_fwd (exactly 90 percent forwards, 89.9 percent does not, no receipts or receipts on another day do not), dmin and dmax in first-appearance order, the activity columns, the bucket schema, the row order, the time-ordered dollar sums, the tie order across stage files and `tid`. |
| `01_extract/01_extract_days.py` | Run on the first 100 raw files in one batch (35 seconds). The 68,247,961 decoded rows equal, as a multiset over (month, ts, block, src, dst, amt, usdc), the rows of the previous pyarrow decoder on the same files. The stage schema equals the stored stage schema. The earlier version was checked against the stored `transfers/` on one raw file with no row missing. |
| `01_extract/02_consolidate_days.py` | Run from the stored `stage/` on 2020-01, 2020-03, 2020-04, 2021-08 and 2024-09 (88.8 million transfers). Every day file is table-equal to the stored `transfers/` file, order and `tid` included, and every feature bucket is table-equal to the stored `feat/` file, with `sent` and `recv` equal to the last bit. 2021-08 holds the only transfer above 2^53 micro-dollars. 2024-09 took 2.4 minutes with a peak of 42 GB. |
| `01_extract/03_daily_activity.py` | `--month 2020-01` gives a file that is table-equal to the stored `metrics/activity/month=2020-01.parquet`, also when run on the day files that the DuckDB `02_consolidate_days.py` wrote. |
| `02_owners_rule/01_rule_owner_map.py` | Run on the stored monthly features of 2020-03 and 2020-04 (126,786 addresses), and again on the features that the DuckDB `02_consolidate_days.py` wrote for those months, with equal `owner_map`, `addr_features` and `owner_stats.json`. After `owner_stats.json` was cut, `owner_map` and `addr_features` of the same run are table-equal to those of the version before the cut. Candidates (73,314), collectors (76) and first-level mapped addresses (70,885) equal an independent query on the written `addr_features`. The 427 addresses at depth 2 resolve in two steps and none is dropped as a cycle. The result cannot be compared with the stored map, which uses all months. |
| `02_owners_rule/04_rule_owner_transfers.py` | Run for 2020-03 against the stored `owner_map.parquet` (cut to the addresses of that month). The 835,799 `owner` rows equal the stored ones and those of the version before the payments were cut, with 0 differing rows. |
| `03_owners_classifier/02_classifier_labels.py` | Run with `PYTHONHASHSEED=0`, `TRAIN_THREADS=1` (one DuckDB thread) next to the version before the cut, on a reduced root: the stored `dep_senders.parquet` cut to the deposits with `hash(dep) % 20 = 0` (1,450,797 rows), the owner map rows of every payer and OFAC address, and the stored OFAC list. Both give 237,147 pairs, and `a,b,y,kind,grp,rule` are identical in order, values and types. |
| `03_owners_classifier/04_classifier_train.py` | Run on the stored `pairs_features.parquet` and `train_feats.bin` with 16 threads after `check_raw.txt` was cut. `cv_cpp.json` is byte-identical to the stored file. Against its source: CatBoost settings (600 iterations, depth 6, rate 0.08, seed 0), 5 folds, AUCs and `cv_cpp.json` keys are unchanged. This script computes `ofac_auc`, so no separate OFAC step is shipped. Its source fixes 16 CatBoost threads and this one reads `TRAIN_THREADS` with default 16. The export defaults to `cpp/model_export.cpp` under `$OUT_DIR`, behind the `TOPO_OVERWRITE` guard, and copying it into `cpp_src/` is a manual step. |

## Logic-diffed, not run

The sources are the earlier versions of the scripts of the same name where they exist, and the readable copies of the ownership code otherwise. The two agree on every query, constant and output name.

| Script | Differences from its source |
|---|---|
| `00_download/01_export_bq.sh` | Never run. Tron only. The project, the hard-coded root and the Ethereum branch are gone. The dry run stays the default. |
| `00_download/tron_usdt_usdc_export.sql` | Byte copy. |
| `02_owners_rule/02_encode_edges_cpp.sh` | Wrapper around `cpp_src/bin/encode`, which was chain-tested earlier. It sets the data root from `common/config.sh` and refuses an output root other than `$TOPO_DATA_DIR/daily`. |
| `02_owners_rule/03_rule_graph_cpp.sh` | The same wrapper around `cpp_src/bin/graph`. |
| `03_owners_classifier/01_classifier_pairs.py` | Paths come from `common/config.py`. Final outputs go through `config.output`. Constants, queries and the DuckDB `hash(addr) % 200` sample are unchanged. One docstring added to a helper. Pass 2 (`nbrs.parquet`) was cut, pass 1 is unchanged and runs without an argument. |
| `03_owners_classifier/03_classifier_features_cpp.sh` | Runs `graph_all` and then `features train` with the paths the readable order lists. The two read the neighbour files in that order, and the order does not affect results. |
| `03_owners_classifier/05_classifier_score_cluster_cpp.sh` | Runs `make features_score`, `features_score score_all 20`, `cluster 0.99 <no cap> c99all scores_all_cap20.bin` (the old `norule` behaviour, now the only one) and `owner_apply user_c99all.bin owner_c99all`. The no-cap value is 2147483647, because the shipped `cluster` reads the size with `atoi`. No component can reach it. The original no-cap value is unrecorded. The value 1000 belonged to the c99 and c95 variants only. Any cap at or above the address count is equivalent, and the 43 oversized components hold 10.5M addresses together, the largest has 10.4M. |

## Reproducing the stored classifier

The stored `pairs_features.parquet` came from the earlier version of `ownermodel_train.py` with DuckDB threads=16 and no `PYTHONHASHSEED`. Rerunning `02_classifier_labels.py` therefore draws different pairs, and the model and `user_c99all.bin` change with them.
The stored model is reproduced by keeping the stored `pairs_features.parquet` and `train_feats.bin` and running `04_classifier_train.py` with 16 threads.
Do not rerun `03_owners_classifier/03_classifier_features_cpp.sh` for this, because it rewrites `train_feats.bin`.
Running 04 that way, `cv_cpp.json` is byte-identical to the stored `data/daily/cpp` file, and the export equals the shipped `model_export.cpp` except for its header comment lines.
With 1 thread `ofac_auc` is 0.854 against the stored 0.861 (0.86 in the paper).
The `PYTHONHASHSEED=0` and `TRAIN_THREADS=1` recipe of 02 only makes new runs repeatable.
