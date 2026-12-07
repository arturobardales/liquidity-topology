# Pipeline in detail

The step-by-step outputs of each stage and the script behind each exhibit of the paper.

## Steps and outputs


Each step is tagged with what does the work, [SQL], [DuckDB], [Python] or [C++].
The figure step is tagged [LaTeX], because it only runs `pdflatex`.

```
00_download            [SQL]     raw export (BigQuery, instructions only)
  |                              googl/tron/*.parquet
                       02 [Python]  OFAC addresses     -> persistence/ofac_entity_addrs.json (under TOPO_DATA_DIR)
  v
01_extract             01 [DuckDB]  decode transfers        -> stage/month=*/        (month partitions)
                       02 [DuckDB]  consolidate days        -> transfers/day=*/, feat/b=*/
                       03 [DuckDB]  daily activity          -> metrics/activity/
  v
02_owners_rule         01 [DuckDB]  rule owner map          -> addr_features/, owner_map.parquet
                       02 [C++]     encode edges            -> cpp/keys.bin, cpp/edges/<day>.bin
                       03 [C++]     rule graph              -> cpp/own.bin (rule owners), cpp/flags.bin
                       04 [DuckDB]  rule owner transfers    -> owner/
  v
03_owners_classifier   01 [DuckDB]  classifier pairs        -> ownermodel/dep_senders.parquet
                       02 [DuckDB]  classifier labels       -> ownermodel/pairs_features.parquet
                       03 [C++]     pair features           -> cpp/train_feats.bin
                       04 [Python]  train classifier        -> cpp/cv_cpp.json, model/catboost_model.cpp
                       05 [C++]     score and cluster       -> cpp/user_c99all.bin (classifier owners), owner_c99all/_stats.csv
                       06 [Python]  within-owner shares     -> within_owner_shares.json
  v
04_network_measures    01 [Python]  custodial flag          -> fedwire/custodial.bin
                       02 [C++]     hourly and 5-minute bins -> cpp/bins60.csv, cpp/bins5.csv
                       03 [Python]  hourly circulation      -> hourly_circ.csv
                       04 [Python]  hourly cycles           -> hourly_ph.csv
                       05 [Python]  hourly retention        -> hourly_conv.csv
                       06 [Python]  circulation by endpoint type -> circ_by_type.csv
                       07 [Python]  time filtration         -> time_filtration.csv, time_filtration_anchors.csv
                       08 [Python]  netting need            -> netting_need.csv
                       09 [Python]  five-minute sample size -> five_minute_sample.json
  v
05_estimation          01 [Python]  hourly RD               -> hourly_rd.json
                       02 [Python]  surprise interaction (USMPD) -> rate_sign_usmpd.json
                       03 [Python]  circulation by type RD  -> circ_type_rd.json
                       04 [Python]  time filtration RD      -> time_filt_rd.json
                       05 [Python]  typical hour            -> typical_hour.json
                       06 [Python]  time filtration typical curve -> time_filtration.json
                       07 [Python]  hourly event study      -> p_fomc_hourly.csv
  v
06_exhibits            01-06 [Python]  tables and figure data  -> paper/tables/, paper/plots/data/
                       07 [LaTeX]      figures                 -> paper/plots/*.pdf
                       08 [Python]     text numbers            -> paper/text_numbers.csv
```

The paths after the arrows are under `TOPO_OUT_DIR`. The folder `cpp/` there is a data folder, not `cpp_src/`.
`06_within_owner_shares.py` sums the owner transfer files with a DuckDB query.

Folder and file names under `data/daily` such as `fedwire/`, `cpp/edges/` and `hourly_conv.csv` are fixed.

Shared helpers are in `common/`, the C++ programs and their Makefile in `cpp_src/`, the trained classifier in `model/` (see `model/README.md`).


## Exhibits and their source scripts


All paths below are under `paper/` unless they start with a stage folder such as `06_exhibits/`.

| Exhibit | File | Script |
|---|---|---|
| Table, typical weekday hour | `tables/tbl_p_typical_hour.tex` | `06_exhibits/03_table_typical_hour.py` |
| Table, rate-only RD, owner networks | `tables/tbl_p_rateonly.tex` | `06_exhibits/01_tables_rd.py` |
| Table, rate-only RD, wallet network | `tables/tbl_p_rateonly_wallet.tex` | `06_exhibits/01_tables_rd.py` |
| Table, size versus direction, owner networks | `tables/tbl_p_rate_sign.tex` | `06_exhibits/02_tables_rate_sign.py` |
| Table, size versus direction, wallet network | `tables/tbl_p_rate_sign_wallet.tex` | `06_exhibits/02_tables_rate_sign.py` |
| Table, cycle and retention events | `tables/tbl_p_ph_events.tex` | `06_exhibits/01_tables_rd.py` |
| Table, time filtration | `tables/tbl_p_time_filt.tex` | `06_exhibits/05_tables_time_filt.py` |
| Table, time filtration, long windows | `tables/tbl_p_time_filt_long.tex` | `06_exhibits/05_tables_time_filt.py` |
| Table, circulation by endpoint type | `tables/tbl_p_circ_type.tex` | `06_exhibits/04_table_circ_type.py` |
| Figure, netting need | `plots/fig_p_netting_need.pdf` | `06_exhibits/07_build_figures.sh` from `06_exhibits/figures/fig_p_netting_need.tex` and `plots/data/p_netting_need.csv` |
| Figure, hourly event study | `plots/fig_p_fomc_hourly_own.pdf` | `06_exhibits/07_build_figures.sh` from `06_exhibits/figures/fig_p_fomc_hourly_own.tex` and `plots/data/p_fomc_hourly.csv` |
| Figure data, time filtration curve | `plots/data/p_time_filt.csv` | `06_exhibits/06_figure_data.py` |
| Figure data, netting need | `plots/data/p_netting_need.csv` | `06_exhibits/06_figure_data.py` |
| Figure data, hourly event study | `plots/data/p_fomc_hourly.csv` | `05_estimation/07_fomc_hourly_event_study.py`, copied by `06_figure_data.py` |
| TikZ figure | `plots/fig_p_intro_payments.tex` | hand-written, copied from the paper source |
| TikZ figure | `plots/fig_p_netting.tex` | hand-written, copied from the paper source |
| TikZ figure | `plots/fig_p_flow_decomposition.tex` | hand-written, copied from the paper source |
| Every number quoted in the text | `text_numbers.csv` | `06_exhibits/08_text_numbers.py` |

`text_numbers.csv` has the columns `key,value,paper_text,source,match`.
The `source` column names the file and the script behind each value, and `match` says whether it equals the string in the paper.
A few quoted numbers are read from the tables and the figure data, not from `text_numbers.csv`.
- The regression estimates in the results text, for example 2.7 and 5.2 points and log changes of 0.35 and 0.27, are in `tbl_p_rateonly.tex` and `tbl_p_rate_sign.tex`.
- The doubling of circulation across windows is in `p_time_filt.csv`.
- The period-by-period savings ranges, 2 to 4 percent hourly and 18 to 31 percent daily, are in `p_netting_need.csv`.

The two figure PDFs are built with `pdflatex`.
The other figures in the paper source are TikZ pictures that the paper compiles itself.
