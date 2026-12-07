# Running and checking

## Running the pipeline


`pixi run bash example/run_example.sh` runs every stage in a few minutes on synthetic data, see [example/README.md](../example/README.md).

`run_all.sh [first] [last]` runs the stages from `first` to `last` in order, for example `bash run_all.sh 5 6`.
`bash run_all.sh --list` prints every command, tagged like the steps above, without running it.
Stage 00 only prints instructions and never calls BigQuery.
Stage 01 runs its three DuckDB scripts one after another.
Stage 02 builds `cpp_src/` first and runs the rule owner steps. Stage 03 runs the classifier chain with the programs built there.
Stage 04 builds `cpp_src/` again and runs `07_time_filtration.py` twice, once for the anchors at 12:00 and 14:00 and once for the anchors at 11:00, 13:00, 15:00 and 16:00.
Stage 05 runs the estimates, and stage 06 writes the exhibits.

The stages need these environment variables.

| Variable | Meaning | Default |
|---|---|---|
| `TOPO_DATA_DIR` | data root that holds the raw inputs and `daily/` | `../data` next to the repository |
| `TOPO_OUT_DIR` | where scripts write their intermediates | `$TOPO_DATA_DIR/daily` |
| `TOPO_PAPER_DIR` | where stage 06 writes tables, figures and text numbers | `paper/` in the repository |
| `TOPO_OVERWRITE` | set to 1 to let a script replace a file that exists | unset, scripts refuse to overwrite |
| `PYTHON` | Python interpreter of `run_all.sh` and `verify.sh` | `python3` (the pixi environment's Python under `pixi run`) |

`run_all.sh` also reads `N_PROCS` (parallel workers, default 8) and `TOPO_WORKERS` (processes of `01_hourly_rd.py`, default `N_PROCS`).
The C++ steps need `TOPO_OUT_DIR` to stay at its default.
The environment is defined in `pixi.toml` and pinned in `pixi.lock`. `pixi install` creates it.
It holds Python, the analysis packages, the C++ compiler, Arrow, Boost and Eigen, and `pdftoppm` for `verify.sh`.
`pixi run build` compiles the C++ programs, `pixi run test` runs the unit tests and `pixi run verify` runs `verify.sh`.
Outside pixi, `make -C cpp_src all features_score` takes `PREFIX`, `BOOST_INC`, `EIGEN_INC` or `ARROW_PREFIX` if the headers are elsewhere.
The paper needs `pdflatex`, `bibtex` and the pgfplots package, which pixi does not provide.

To compile the paper, copy `paper/` to a scratch folder and run `pdflatex stablecoin`, `bibtex stablecoin` and `pdflatex stablecoin` three times.

After the third pass the log still asks for one more run to settle the cross-references, so two passes after `bibtex` are not enough.
The final log has no errors and no undefined references or citations.


## Expected runtimes


The first table lists runs of the code in this repository.
They ran on a shared machine with 8 processes.

| Step | Minutes |
|---|---|
| `05_estimation/01_hourly_rd.py` (8 processes) | 11 |
| `05_estimation/02_rate_sign_usmpd.py` | 6 |
| `05_estimation/04_time_filt_rd.py` | 6 |
| `05_estimation/07_fomc_hourly_event_study.py` | 8 |
| `03_owners_classifier/06_within_owner_shares.py` | 8 |
| all of stage 05 and the stage 06 tables (`verify.sh --estimate`) | 24 |
| all of stage 06 | under 1 |
| `bins 300` of `02_time_bins_cpp.sh`, wallet network, all days, 16 threads | 1 to 7 |
| `04_network_measures/09_five_minute_sample.py` | under 1 |
| `00_download/02_ofac_addresses.py` | under 1 |
| `01_extract/01_extract_days.py`, first 100 of 5,000 raw files, 16 DuckDB threads | under 1 |
| `01_extract/02_consolidate_days.py`, 2024-09 (64 million transfers), 16 DuckDB threads | 2.4 |



## Verifying


`verify.sh` rebuilds the exhibits of stage 06 into a scratch folder and compares them with the files in `paper/`.
It prints one line per exhibit, MATCH, DIFF, ERROR or MISSING, and a summary line.
No data and no intermediate files are shipped.
The stage 06 scripts read intermediate files under `$TOPO_DATA_DIR/daily`, and `TOPO_DATA_DIR` defaults to `../data` next to the repository.
Before the first run, produce these files with `run_all.sh`, which needs the raw BigQuery export of stage 00, or put the stage 01 to 05 outputs there yourself.
With the files in place a plain run takes seconds.

A plain run reads these files, all relative to `$TOPO_DATA_DIR/daily`.
- Stage 05 results: `hourly_rd.json`, `rate_sign_usmpd.json`, `circ_type_rd.json`, `time_filt_rd.json`, `time_filtration.json`, `typical_hour.json` and `p_fomc_hourly.csv`.
- Stage 04 tables: `netting_need.csv`, `hourly_circ.csv` and `five_minute_sample.json`.
- Stage 03 outputs: `within_owner_shares.json`, `cpp/cv_cpp.json` and `cpp/user_c99all.bin`.
- Stage 02 and 01 outputs: `cpp/edges/*.bin` and `metrics/activity/*.parquet`.

With `--estimate`, `verify.sh` first reruns stage 05 and recomputes the seven stage 05 results.
That run reads the stage 04 tables `cpp/bins60.csv`, `hourly_circ.csv`, `hourly_ph.csv`, `hourly_conv.csv`, `circ_by_type.csv`, `time_filtration.csv` and `time_filtration_anchors.csv`, and takes about 25 minutes.
Stage 06 then reads the new results.
`VERIFY_SEED_DIR` is a folder of intermediate files that is copied into the scratch work folder before the run.
Use it to supply files without touching the data folder, for example `p_fomc_hourly.csv`, `within_owner_shares.json` and `five_minute_sample.json`.
With `--estimate`, seed files that a stage 05 script writes are skipped, so the rerun results are used.
Without the data, the scripts fail with a FAILED line each, every exhibit is reported MISSING and the summary shows `failed` above 0, for example `match=0 diff=1 missing=14 failed=8`.
The figures are built only from the regenerated `plots/data` files, so they also fail when the data are missing.
`--strict` makes a MISSING exhibit a failure.
The exit status is 1 on any DIFF, ERROR or failed script.

| Variable | Meaning | Default |
|---|---|---|
| `VERIFY_OUT` | scratch folder, `paper/` inside it is recreated on every run | `verify_out/` in the repository |
| `VERIFY_SEED_DIR` | files copied into the scratch work folder before the run, such as `p_fomc_hourly.csv` | unset |
| `TOPO_REFERENCE_DIR` | folder with the reference `tables/`, `plots/` and `plots/data/` | `paper/` in the repository, the shipped exhibits |

The regenerated files go to `VERIFY_OUT/paper`, so the shipped `paper/` folder is only read.
`p_time_filt.csv`, `p_netting_need.csv` and `p_fomc_hourly.csv` are compared with `paper/plots/data` and count like every other exhibit.
`p_fomc_hourly.csv` must come from the current `05_estimation/07_fomc_hourly_event_study.py`, so the seed folder or the data folder needs its fresh output, or run with `--estimate`. An older copy with extra wallet columns gives a DIFF.
Tables are compared after dropping lines that start with `%`.
Figures are compared by rasterizing at 150 dpi, with a tolerance of 0.0005 on the share of differing pixels.
The shipped figures differ by 0.00000.
The expected result is a MATCH on every counted line, `match=15 diff=0 error=0 missing=0 failed=0`.
`verify.sh` refuses a `VERIFY_OUT` that is the release folder, that contains the reference folder or `paper/`, or that lies inside one of them, because it deletes `VERIFY_OUT/paper` on every run.


## Reproducing the stored classifier


Rerunning the classifier labels does not give the stored model.
Exact reproduction needs the authors' training-pair file, `pairs_features.parquet`, and its `train_feats.bin`.
Neither file is part of the release.
With both in place, `04_classifier_train.py` at 16 threads gives the stored model.
Do not rerun `03_classifier_features_cpp.sh` for this, because it rewrites `train_feats.bin`.
Then `cv_cpp.json` gives the stored `auc` and `ofac_auc` to the last digit, and the export equals the shipped `model/catboost_model.cpp` except for its header comment lines.
CatBoost results depend on the thread count, so 04 fixes 16 threads.
04 writes its export under `TOPO_OUT_DIR`, never into the release. To score with a retrained model, copy the export to `model/catboost_model.cpp` and rebuild, see `model/README.md`.
