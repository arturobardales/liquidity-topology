#!/usr/bin/env bash
# Score every candidate pair, cluster the links and build the classifier-owner transfers.
#
# Inputs:  cpp_src/model_export.cpp (compiled into features_score) and the files of
#          02_owners_rule steps 02 and 03 and of step 03 under $DATA_DIR/daily/cpp
# Outputs: under $DATA_DIR/daily
#            cpp/scores_all_cap20.bin   pairs with p >= 0.5 as {u32 a, u32 b, f32 p}
#            cpp/user_c99all.bin        classifier owner per address id
#            cpp/cluster_c99all.txt     cluster statistics
#            owner_c99all/day=D/part.parquet and owner_c99all/_stats.csv   owner transfers
# Usage:   bash 05_classifier_score_cluster_cpp.sh [n_threads]
# C++:     cpp_src/features.cpp with cpp_src/model_export.cpp (cpp_src/bin/features_score),
#          cpp_src/cluster.cpp (cpp_src/bin/cluster), cpp_src/owner_apply.cpp (cpp_src/bin/owner_apply)
#
# 04_classifier_train.py writes a new model_export.cpp under $OUT_DIR/cpp, copy it by hand.
# Build flags such as PREFIX, BOOST_INC and EIGEN_INC are passed to make from the environment.
# The programs read and write under $TOPO_DATA_DIR/daily, so TOPO_OUT_DIR must be its default.
set -eu

# --- Setup ---
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/common/config.sh"

if [ "$OUT_DIR" != "$DATA_DIR/daily" ]; then
  echo "the C++ steps need TOPO_OUT_DIR=\$TOPO_DATA_DIR/daily" >&2
  exit 2
fi

export TOPO_DATA_DIR="$DATA_DIR"

# --- Parameters ---
# Candidate pairs must share a counterparty with at most SCORE_CAP free neighbours.
SCORE_CAP=20
# Links with p >= THRESHOLD are merged.
THRESHOLD=0.99
# No cap on cluster size. This is INT_MAX, larger than any component of the graph.
NO_CAP=2147483647
SCORES=scores_all_cap20.bin
TAG=c99all

# --- Build, score, cluster, apply ---
make -C "$CODE_DIR/cpp_src" features_score
"$BIN_DIR/features_score" score_all "$SCORE_CAP" "$DATA_DIR/daily/cpp/$SCORES"

# cluster ignores the deposit-address map, so links alone merge addresses.
"$BIN_DIR/cluster" "$THRESHOLD" "$NO_CAP" "$TAG" "$SCORES"

"$BIN_DIR/owner_apply" "user_$TAG.bin" "$DATA_DIR/daily/owner_$TAG" ${1:+"$1"}
