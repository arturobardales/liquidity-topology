# Synthetic end-to-end example

This example runs stages 01–06 of the replication pipeline on synthetic data, without requiring the 2.7 TB of raw inputs. It uses the original analysis code, redirecting data and exhibit paths to a scratch directory. Runtime is approximately two to three minutes.

## Running

From the repository root:

```bash
pixi install
pixi run bash example/run_example.sh
```

- `EXAMPLE_DIR`: output directory (default: `${TMPDIR:-/tmp}/liquidity-topology-example`). The script clears previous example outputs but refuses to overwrite unrelated directories.
- `N_PROCS`: number of workers (default: available cores, capped at 16).
- Outputs: `pipeline.log`, `summary.json`, and generated exhibits under `$EXAMPLE_DIR/paper`.

To test the synthetic inputs or run the full integration test:

```bash
pixi run python -m unittest tests.test_example
RUN_EXAMPLE=1 pixi run python -m unittest tests.test_example
```

## Synthetic data

`make_synthetic.py` generates seeded inputs following the layout in `00_download/PROVENANCE.md`.

| Input | Content |
|---|---|
| Tron transfers | 550,000 events across four Parquet files, including 1% zero-value spam |
| FRED | Synthetic two-year yield series |
| USMPD | Synthetic monetary policy surprises |
| OFAC | 10 synthetic entities with 15 addresses each |
| `example_truth.json` | Ground truth, used only for evaluation |

The sample covers 75 weekdays from June 10 to September 20, 2024: three FOMC statements, two minutes releases, and 70 ordinary weekdays. Three statements are the minimum required for the surprise magnitude and direction specification.

The planted network contains:

- **Ownership:** 20 collectors, each with 600 deposit addresses forwarding all receipts.
- **Circulation:** 50 major participants generating cycles of three to five legs, with lower overnight activity.
- **Other payments:** one-way flows, retail payments, merchant sweeps, and customer withdrawals.
- **Treatment effect:** 90 additional cycles per hour between 14:00 and 17:00 on statement days, increasing the circulating share from approximately 0.35 to 0.65. No effect is planted on minutes release days.

## Pipeline coverage

Stages 01–05 run in full through `run_all.sh 1 5`. Stage 06 runs the exhibit scripts compatible with the synthetic sample.

The classifier is retrained for evaluation, but network-wide scoring uses the shipped model, consistent with the full pipeline.

The following are excluded:

- Stage 00: synthetic inputs replace external data acquisition.
- Figures requiring historical periods outside the synthetic window.
- `verify.sh`: synthetic results cannot reproduce the paper's empirical exhibits.

The hourly FOMC event-study figure is generated if `pdflatex` is installed. All outputs remain within `EXAMPLE_DIR`.

## Expected results

Reference run: seed 0, 16 workers.

```text
Rule-based ownership:
  Collectors recovered: 20/20
  Deposit addresses recovered: 12,000/12,000
  Incorrect assignments: 0

Classifier:
  Cross-validated AUC: 0.77
  OFAC AUC: 0.96
  Addresses: 36,433
  Owners: 26,305

Runtime: 141 s
```

Estimated discontinuities in circulating share at 14:00, using a three-hour bandwidth and 2,000 placebo draws:

| Network | Statements (planted effect) | Minutes (no planted effect) |
|---|---:|---:|
| Wallet | +0.253 (p < 0.001) | +0.073 (p = 0.176) |
| Rule | +0.253 (p < 0.001) | +0.073 (p = 0.191) |
| Classifier | +0.158 (p = 0.003) | +0.079 (p = 0.219) |

The deposit rule recovers all planted ownership relationships. The RD estimator detects the positive statement-day effect across all three networks and finds no significant minutes-release effect.

The estimated jumps differ from the planted change because of the local-linear specification, small event sample, and, for the classifier network, merging of synthetic cycle participants.

Classifier AUCs are illustrative, not evidence of empirical model performance. They use approximately 100 synthetic labelled pairs, and the OFAC AUC varies across runs (0.88–0.96 in two tests). Other reported results reproduced exactly across both runs, excluding runtime.

Stage 05 accounts for approximately two-thirds of runtime, primarily through placebo inference.
