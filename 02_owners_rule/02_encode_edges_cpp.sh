#!/usr/bin/env bash
# Integer address ids and compact binary daily edges for the whole transfer series.
#
# Inputs:  addr_features/b=*.parquet (01_rule_owner_map.py) and transfers/day=*/part.parquet,
#          both under $DATA_DIR/daily
# Outputs: $DATA_DIR/daily/cpp/keys.bin, edges/<day>.bin and encode_stats.txt
# Usage:   bash 02_encode_edges_cpp.sh [n_threads]
# C++:     cpp_src/encode.cpp (cpp_src/bin/encode)
#
# The addresses of addr_features give the id order, so this step sits here and not in 01_extract.
# A day whose edge file exists is skipped, so the step resumes.
# The program reads and writes under $TOPO_DATA_DIR/daily, so TOPO_OUT_DIR must be its default.
set -eu

# --- Setup ---
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/common/config.sh"

if [ "$OUT_DIR" != "$DATA_DIR/daily" ]; then
  echo "the C++ steps need TOPO_OUT_DIR=\$TOPO_DATA_DIR/daily" >&2
  exit 2
fi

# --- Encode ---
TOPO_DATA_DIR="$DATA_DIR" "$BIN_DIR/encode" ${1:+"$1"}
