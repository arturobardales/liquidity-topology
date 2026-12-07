# Archive

This folder keeps code, tests and notes that were cut from the release because none of it feeds the paper.
Each file is the version from before the cut, at the same relative path as the file it was cut from, so the removed parts can be read in context.
The archived copies follow the folder and file names of the release, so `archive/cpp_src/` mirrors `cpp_src/` and `archive/03_owners_classifier/` mirrors `03_owners_classifier/`.
Nothing here is run by `run_all.sh`, `verify.sh` or the tests, the Makefile does not build it, and it is not maintained or tested.
Where a file was cut twice, the copy here is the one from before the first cut, so it holds both cut parts.
The table below lists what was cut. The files outside `archive/` are the ones to run.

| File | Cut part and why |
|---|---|
| `02_owners_rule/01_rule_owner_map.py` | `owner_stats.json`, summary counts that no step reads. Later also the map columns `depth` and `owner_size`, the feature column `life_days` and the `MAP_*` overrides, none read or used. |
| `02_owners_rule/04_rule_owner_transfers.py` | Payments and payment map (10-minute merging, payment ids), not read by any step of the paper. Later also every owner transfer column except `amt` and `internal` and the `APPLY_*` overrides. |
| `03_owners_classifier/01_classifier_pairs.py` | Pass 2, the capped counterparty sets `nbrs.parquet`, used only by the Python features of 02. Later also the `EDGES_*` overrides. |
| `03_owners_classifier/02_classifier_labels.py` | Python pair features and the exploratory CatBoost model with `cv.json` and `model.cbm`. The paper's model is 04 on the C++ features. Later also the `rule` baseline column (with its owner map input) and the `TRAIN_*` overrides. |
| `03_owners_classifier/04_classifier_train.py` | `check_raw.txt`, a check of the C++ export used only by the `check` mode below. Later also `model.cbm`, every `cv_cpp.json` key except `auc` and `ofac_auc`, and `MODEL_EXPORT` and `TRAIN_THREADS`. |
| `04_network_measures/03_hourly_circulation.py` | `scc_value` column, not read. |
| `04_network_measures/05_hourly_retention.py` | `gross` column, not read. |
| `04_network_measures/08_netting_need.py` | Wallet network, not in the netting figure or the text. |
| `05_estimation/02_rate_sign_usmpd.py` | Estimates for the four surprise measures the paper does not show (their draws stay), `tau` and the correlation printout. |
| `05_estimation/06_time_filtration_typical.py` | `b1_closed`, not read. Later also the day count `n`. |
| `05_estimation/07_fomc_hourly_event_study.py` | Wallet network and the placebo JSON `fig_fomc_hourly_rd.json`, not in the figure. |
| `common/rd.py` | Outcomes `log_relay` and `log_absorb`, not in any table. |
| `cpp_src/features.cpp` | Modes `train_full`, `score` (rule-free addresses only) and `check`. The paper uses `train` and `score_all`. Later also `train_feats.bin.names`. |
| `cpp_src/cluster.cpp` | Merging of rule clusters and the default scores file. The paper clusters the classifier links alone. Later also the cluster size cap, which the paper does not use,. |
| `cpp_src/graph.cpp` | Candidate-pair counts in `graph_stats.txt`, a diagnostic for the `score` mode. Later also the collector bit of `flags.bin`, which no program reads,. |
| `cpp_src/bins.cpp` | Columns `top10`, `e10`, `e50`, `s10` and `s50` and their strongly connected component code. `common/rd.py` reads `payments` and `value` only. Later also the per-pair value vector, replaced by a running sum,. |
| `01_extract/01_extract_days.py` | `--files-per-batch`, now the constant `FILES_PER_BATCH`. |
| `01_extract/03_daily_activity.py` | Columns `senders`, `receivers`, `usdc_share` and `active`, not read. The text quotes days, transfers and value only. |
| `03_owners_classifier/05_classifier_score_cluster_cpp.sh` | The no-cap argument of `cluster`. |
| `03_owners_classifier/06_within_owner_shares.py` | Keeping the last line of a repeated day of `_stats.csv`. `owner_apply` now rewrites the file, so no day repeats. |
| `04_network_measures/01_custodial_flag.py` | The ignored options `--days` and `--procs`. |
| `04_network_measures/02_time_bins_cpp.sh` | The ignored option `--procs`. |
| `05_estimation/01_hourly_rd.py` | The outcome and network arguments and the key `n_days`, not used or read. |
| `05_estimation/03_circ_type_rd.py` | The per-outcome keys `n` and `n_obs`, not read. |
| `05_estimation/04_time_filt_rd.py` | The key `design`, not read. |
| `cpp_src/encode.cpp`, `cpp_src/graph_all.cpp` | A legacy root variable that served as a fallback for the data root. |
| `cpp_src/owner_apply.cpp` | The per-day owner transfer files, of which only `_stats.csv` is read,. |
| `tools/compare.py` | The PyMuPDF fallback and the `--tol` option. `verify.sh` needs `pdftoppm` and uses the default tolerance. |
| `tools/privacy_check.sh`, `tests/test_privacy.py` | A development aid that scans the tree for machine paths and private identifiers. No analysis step uses it. |
| `tests/test_text_numbers.py` | The test of the removed keep-last rule of `06_within_owner_shares.py`. |
| `tests/test_fomc_calendar.py` | The check of the hard-coded minutes dates against `fomc_text/fomc_crypto.csv`, an authors' file that the release does not ship, so the test always skipped. |
| `docs/TEST_STATUS.md` | The detailed record of the checks against the authors' stored intermediates. The README keeps a summary. |
