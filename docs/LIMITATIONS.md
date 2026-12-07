# Limitations

What has been verified, and what has not.

- Stages 05 and 06 were rerun in full. Starting from the stage 04 outputs, they reproduce every table, figure and quoted number in the paper exactly.
- The code for stages 01 to 04 was cleaned up and streamlined for this release. A full run of these stages takes several days, so the released scripts were checked against the original outputs on sampled days and months, and the outputs matched. Please let the authors know of any inconsistencies.
- The classifier owners cannot be reproduced exactly from the released code alone, because the training pairs are drawn at random (see below).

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
