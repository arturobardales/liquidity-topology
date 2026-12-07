# Synthetic end-to-end example

This folder runs the real pipeline code, stages 01 to 06, on a small synthetic data root.
It needs none of the 2.7 TB of raw data and takes a few minutes.
The analysis code is not changed. The example only points `TOPO_DATA_DIR` and `TOPO_PAPER_DIR` at a scratch folder.

## Running

From the release folder:

```bash
pixi install
pixi run bash example/run_example.sh
```

The output goes to `EXAMPLE_DIR`, which defaults to `${TMPDIR:-/tmp}/liquidity-topology-example`.
The script clears that folder first. It refuses a folder that is not empty and that it did not make.
`N_PROCS` sets the number of workers, by default the number of cores up to 16.
The full log is in `$EXAMPLE_DIR/pipeline.log`, the summary in `$EXAMPLE_DIR/summary.json`.

`tests/test_example.py` checks the synthetic files in seconds.
`RUN_EXAMPLE=1 pixi run python -m unittest tests.test_example` also runs the whole example and checks the summary.

## What the synthetic data hold

`make_synthetic.py` writes seeded raw inputs in the layout of `00_download/PROVENANCE.md`.

| Path | Content |
|---|---|
| `googl/tron/tron_usdt_usdc_*.parquet` | about 550,000 Transfer events in the BigQuery export format in 4 files, 1% of them zero-amount spam |
| `fred/DGS2.csv` | a random walk for the two-year yield |
| `surprises/usmpd/USMPD.xlsx`, `mps_zip/mps.csv` | made-up policy surprises on the FOMC days of the window |
| `persistence/ofac_entity_addrs.json` | 10 made-up sanctioned parties with 15 Tron addresses each |
| `example_truth.json` | the planted structure, read only by `summarize.py` |

The window holds the 75 weekdays from 2024-06-10 to 2024-09-20.
It has three rate-only FOMC statements (June 12, July 31 and September 18), two minutes releases and 70 ordinary weekdays.
Three statements are the fewest with which `02_rate_sign_usmpd.py` can fit the size and the sign of the surprise.

The data have this planted structure.
- 20 collectors with 600 deposit addresses each. A customer pays into a deposit address, which forwards the whole amount to its collector minutes later. The deposit rule should find every one of them.
- 50 large participants, the collectors and 30 market makers, pay each other in cycles of 3 to 5 legs, about 30 cycles an hour from 07:00 to 21:00 New York time and a quarter of that at night.
- One-way flows from sources to these participants and from them to sinks, retail payments to merchants, merchant sweeps and withdrawals to customers make up the rest. The one-way flows cannot close a cycle, the others close one only by chance.
- On the statement days, about 90 extra cycles an hour arrive from 14:00 to 17:00 New York time. This is the known positive jump in the circulating share, from about 0.35 to about 0.65 of gross value. The minutes releases get no burst.

## What runs

Every stage runs through `run_all.sh 1 5`, then the stage 06 scripts that work on a few months of 2024.

| Stage | Runs | Notes |
|---|---|---|
| 01 extract | all | |
| 02 rule owners | all | builds `cpp_src/bin` first, as `pixi run build` does |
| 03 classifier owners | all | trains a new model to report its AUCs, but scores with the shipped `model/catboost_model.cpp`, as the full run does |
| 04 network measures | all | |
| 05 estimation | all | |
| 06 exhibits | 01 to 06 and 08 | `07_build_figures.sh` builds only `fig_p_fomc_hourly_own`, and only when `pdflatex` is installed |

These parts are skipped.
- Stage 00 is not run. In the full run it only prints instructions. `00_download/02_ofac_addresses.py` is not run either, the synthetic data hold its output.
- `fig_p_netting_need` plots one curve per period from 2020-21 on, so it fails on data from 2024 alone.
- `verify.sh` is not run. It compares with the shipped exhibits, which the synthetic data cannot reproduce. For the same reason nearly every `match` in `text_numbers.csv` is `no`.

The tables and figure data go to `$EXAMPLE_DIR/paper`, never to the release `paper/` folder.
`TOPO_OUT_DIR` keeps its default, `$EXAMPLE_DIR/data/daily`, because the C++ steps need it there.

## Expected output

The run prints the stage and command lines, then this summary (seed 0, 16 workers on a 40-core machine).

```text
Synthetic example summary
Data: 75 weekdays from 2024-06-10 to 2024-09-20, 3 rate-only statements, 2 minutes releases, 70 ordinary weekdays
Rule owners: 20 of 20 planted collectors found, 12,000 of 12,000 deposit addresses mapped to their collector, 0 to a wrong one, 0 other addresses mapped
Classifier: cross-validated AUC 0.77, OFAC AUC 0.96, 36,433 addresses in 26,305 owners
RD jump in the circulating share at 14:00 (bandwidth 3 h, placebo p from 2,000 sets of ordinary weekdays)
  network       statements (burst planted)     minutes (no burst)
  wallet                +0.253 (p < 0.001)     +0.073 (p = 0.176)
  rule                  +0.253 (p < 0.001)     +0.073 (p = 0.191)
  class99all            +0.158 (p = 0.003)     +0.079 (p = 0.219)
Runtime: 141 s
```

The deposit rule recovers every planted deposit address and collector.
The circulating share jumps on the statement days with a small placebo p-value, in all three networks.
The estimate is below the raw difference of about 0.3 in the hourly means. The design fits a separate slope on each side of 14:00 and has only three event days.
The minutes releases, which have no planted burst, show no significant jump.
The jump is smaller in the classifier network, because the shipped model merges some of the cycle participants on these made-up data.
The classifier AUCs say nothing about the real model. They come from about 100 labelled pairs on synthetic addresses, and the OFAC AUC changed from run to run (0.88 and 0.96 in two runs). The other lines, apart from the runtime, repeated exactly.
Runtimes on other machines differ. Stage 05 takes about two thirds of the time, mostly the 2,000 placebo sets per cell.
