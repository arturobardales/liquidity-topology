# Code for "The Liquidity Topology of Payment Networks: Stablecoins and Monetary Policy"

This repository holds the code for the analysis performed in (`paper/stablecoin.tex`).
The data are Tron USDT and USDC transfers from 2020-01-01 to 2026-07-18, 3.41 billion transfers on 2,391 days.

## Data

The main input is a BigQuery export of Tron Transfer events, run in July 2026 on a public Google dataset.
The other inputs are the FRED two-year yield, the USMPD monetary policy surprises and the OFAC SDN list.
`00_download/PROVENANCE.md` describes each source and when it was obtained.

Note that none of the scripts in this repository download specific files themselves. To reproduce the analysis, one must download the data from each source manually.

## Pipeline

The stages run in numbered order. Steps whose name ends in `_cpp.sh` run a C++ program from `cpp_src/`.

```
00_download/           [SQL, Python]           BigQuery export query, OFAC address list
01_extract/            [DuckDB]                raw events → daily transfer files
02_owners_rule/        [DuckDB, C++]           owners by the deposit-address rule
03_owners_classifier/  [DuckDB, C++, Python]   owners by a CatBoost classifier
04_network_measures/   [C++, Python]           hourly circulation, cycles, retention, time filtration, funding needs
05_estimation/         [Python]                regression discontinuity at FOMC releases, placebo inference
06_exhibits/           [Python, LaTeX]         the paper's tables, figures and quoted numbers

cpp_src/   C++ programs        model/   trained classifier      common/   shared Python helpers
paper/     paper and exhibits  docs/    documentation           tests/    unit tests
tools/     comparison helper   archive/ code that does not feed the paper
```

`docs/pipeline.md` lists every step with its outputs, and which script makes each table and figure.

## Running

```
micromamba env create -f environment.yml      # Python, DuckDB, CatBoost, Arrow
make -C cpp_src all features_score            # C++ programs
bash run_all.sh                               # every stage, or e.g. run_all.sh 5 6
```

Data live under `TOPO_DATA_DIR`, by default `../data` next to this folder.
`bash run_all.sh --list` prints every command without running it.

## Checking the results

`bash verify.sh` rebuilds the paper's tables, figures and quoted numbers and compares them with the files in `paper/`.
Every number quoted in the text, with the file it comes from, is in `paper/text_numbers.csv`.
No data or intermediate files are shipped, so the pipeline must run first.

`docs/running.md` covers settings, runtimes, verification and how to rebuild the paper.

## Further documentation

- `docs/methods.md` explains the methods and design choices.
- `docs/LIMITATIONS.md` lists what a rerun cannot reproduce exactly.

## License

See `LICENSE`.
