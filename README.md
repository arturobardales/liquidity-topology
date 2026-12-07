# The Liquidity Topology of Payment Networks: Stablecoins and Monetary Policy

This repository contains the replication code for the paper [The Liquidity Topology of Payment Networks: Stablecoins and Monetary Policy](paper/stablecoin.tex). The analysis covers 3.41 billion USDT and USDC transfers on Tron across 2,391 days, from January 1, 2020, to July 18, 2026.

## Data

The analysis uses four public data sources:

| Source | Data |
|---|---|
| [Google BigQuery Blockchain Analytics](https://docs.cloud.google.com/blockchain-analytics/docs/schema) | Tron USDT and USDC transfer events, exported in July 2026 |
| [FRED](https://fred.stlouisfed.org/series/DGS2) | Two-year U.S. Treasury yield (DGS2) |
| [U.S. Monetary Policy Event-Study Database (USMPD)](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/) | Monetary policy surprises |
| [OFAC Sanctions List Service](https://ofac.treasury.gov/sanctions-list-service) | Specially Designated Nationals (SDN) list |

Data are not distributed with this repository and must be obtained manually. [Data provenance](00_download/PROVENANCE.md) documents the sources, acquisition dates, and input specifications.

## Pipeline

The stages run in numerical order. Scripts ending in `_cpp.sh` invoke C++ programs from `cpp_src/`.

| Directory | Description |
|---|---|
| `00_download/` | BigQuery export query and OFAC address list |
| `01_extract/` | Extraction and consolidation of daily transfers |
| `02_owners_rule/` | Rule-based address clustering |
| `03_owners_classifier/` | CatBoost-based address clustering |
| `04_network_measures/` | Circulation, cycles, retention, time filtration, and funding needs |
| `05_estimation/` | Regression discontinuity at FOMC releases and placebo inference |
| `06_exhibits/` | Tables, figures, and numbers reported in the paper |

Supporting directories:

| Directory | Contents |
|---|---|
| `cpp_src/` | C++ implementations |
| `model/` | Trained classifier |
| `common/` | Shared Python utilities |
| `paper/` | Manuscript and exhibits |
| `docs/` | Documentation |
| `tests/` | Unit tests |
| `tools/` | Verification utilities |
| `archive/` | Code not used in the paper |

The [pipeline documentation](docs/pipeline.md) maps each step to its outputs and identifies the scripts producing each table and figure.

## Running

The environment is managed with [pixi](https://pixi.sh). Create it, compile the C++ programs, and run the pipeline:

```bash
pixi install
pixi run build
pixi run run-all
```
One may also use conda, micromamba, etc. if desired, but the pixi.toml must be converted.

Inputs are stored under `TOPO_DATA_DIR`, which defaults to `../data`.

To run selected stages or preview commands:

```bash
pixi run bash run_all.sh 5 6
pixi run bash run_all.sh --list
```

To run the whole pipeline in a few minutes on synthetic data, without the raw export, see [example/README.md](example/README.md).

## Verification

After running the pipeline, execute:

```bash
pixi run verify
```

This regenerates the tables, figures, and reported statistics and compares them against the reference outputs in `paper/`.

[paper/text_numbers.csv](paper/text_numbers.csv) records every numerical result quoted in the manuscript and its corresponding source file.

## Documentation

- [Pipeline](docs/pipeline.md): processing stages, outputs, and exhibit mapping.
- [Running and verification](docs/running.md): configuration, runtimes, verification, and manuscript compilation.
- [Methods](docs/methods.md): methodological and implementation choices.
- [Reproducibility limitations](docs/LIMITATIONS.md): limitations on exact replication.
- [Data provenance](00_download/PROVENANCE.md): data sources and acquisition details.
