# Limitations

The code reproduces every table, figure and quoted number in the paper.

## The BigQuery pull cannot be repeated exactly

The Tron transfers come from a BigQuery export run on 18 July 2026.
The query has no date filter and the public Tron views grow with the chain.
A rerun therefore returns more rows than the July 2026 files.
`00_download/PROVENANCE.md` describes the export and the data it reads.

## The OFAC address file depends on the list date

`03_owners_classifier/02_classifier_labels.py` reads `persistence/ofac_entity_addrs.json`, so the OFAC AUC depends on it.
`00_download/02_ofac_addresses.py` rebuilds the file byte for byte from the OFAC SDN list issued on 2026-08-20.
The download address always serves the current list.
A later download can list other addresses and give another file.

## Rerunning the classifier labels draws a different training sample

Rerunning `03_owners_classifier/02_classifier_labels.py` draws other negative and OFAC pairs than the stored `pairs_features.parquet`.
The stored pairs came from a run whose draws depended on DuckDB threading and on the Python hash seed.
A new model trained on new pairs gives slightly different classifier owners, and the classifier networks shift.
Exact reproduction needs the authors' training-pair file, `pairs_features.parquet`, which is not part of the release.
The section "Reproducing the stored classifier" of `docs/running.md` gives the recipe that uses it.

## Stages 01 to 04 were checked on samples

Stages 01 to 04 were not run end to end on the full data in this release.
Each of their scripts was run on a sample and compared with the stored intermediates, or read line by line against its source.
Stages 05 and 06 were run in full and reproduce the paper.
