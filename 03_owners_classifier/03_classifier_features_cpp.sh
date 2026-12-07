#!/usr/bin/env bash
# Full counterparty graph and the C++ pair features of the labelled pairs.
#
# Inputs:  cpp/flags.bin, keys.bin, nbr*.bin and edges/*.bin (02_owners_rule steps 02 and 03),
#          and ownermodel/pairs_features.parquet (02_classifier_labels.py), under $DATA_DIR/daily
# Outputs: $DATA_DIR/daily/cpp/nbr_all_off.bin, nbr_all.bin (graph_all) and
#          train_feats.bin (features train)
# Usage:   bash 03_classifier_features_cpp.sh [n_threads]
# C++:     cpp_src/graph_all.cpp (cpp_src/bin/graph_all), cpp_src/features.cpp (cpp_src/bin/features)
#
# Do not rerun this step to reproduce the stored model, it rewrites train_feats.bin (see 04).
# graph_all keeps every counterparty, for score_all in 05. features train uses the graph.cpp lists.
# The program reads and writes under $TOPO_DATA_DIR/daily, so TOPO_OUT_DIR must be its default.
set -eu

# --- Setup ---
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/common/config.sh"

if [ "$OUT_DIR" != "$DATA_DIR/daily" ]; then
  echo "the C++ steps need TOPO_OUT_DIR=\$TOPO_DATA_DIR/daily" >&2
  exit 2
fi

export TOPO_DATA_DIR="$DATA_DIR"

# --- Full graph and pair features ---
# graph_all runs first. The features step reads the neighbour files of the graph step, so the
# order of the two does not change any result.
"$BIN_DIR/graph_all" ${1:+"$1"}
"$BIN_DIR/features" train "$DATA_DIR/daily/ownermodel/pairs_features.parquet" "$DATA_DIR/daily/cpp/train_feats.bin"
