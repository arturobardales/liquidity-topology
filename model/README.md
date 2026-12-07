# Model

`catboost_model.cpp` is the trained same-owner classifier, the CatBoost model behind the paper's classifier owners.
CatBoost's C++ exporter generated it (`save_model(format="cpp")`). It is data, so do not edit it by hand.

Made by: `03_owners_classifier/04_classifier_train.py`, which writes `model/catboost_model.cpp` under `TOPO_OUT_DIR`
Used by: `cpp_src/features.cpp`, which includes it when built as `features_score` with `-DWITH_MODEL` (`make -C cpp_src features_score`)
Run by:  `03_owners_classifier/05_classifier_score_cluster_cpp.sh` (`features_score score_all 20`)

To use a retrained model, copy `$TOPO_OUT_DIR/model/catboost_model.cpp` over this file and rebuild `features_score`.
The 04 step never writes into the release, so the shipped model stays in place until it is copied.
`docs/methods.md` says how to reproduce the shipped file.
