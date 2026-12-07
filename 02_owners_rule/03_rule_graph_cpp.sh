#!/usr/bin/env bash
# Apply the deposit-address map to the address ids and build the counterparty graph.
#
# Inputs:  cpp/keys.bin and cpp/edges/*.bin (02_encode_edges_cpp.sh), owner_map.parquet and
#          addr_features/b=*.parquet (01_rule_owner_map.py), all under $DATA_DIR/daily
# Outputs: $DATA_DIR/daily/cpp/own.bin (rule owner per id, the rule-owner network of the paper),
#          flags.bin, funder.bin, nbr_off.bin, nbr.bin (counterparties without deposit addresses)
#          and graph_stats.txt
# Usage:   bash 03_rule_graph_cpp.sh [n_threads]
# C++:     cpp_src/graph.cpp (cpp_src/bin/graph)
#
# The program reads and writes under $TOPO_DATA_DIR/daily, so TOPO_OUT_DIR must be its default.
set -eu

# --- Setup ---
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/common/config.sh"

if [ "$OUT_DIR" != "$DATA_DIR/daily" ]; then
  echo "the C++ steps need TOPO_OUT_DIR=\$TOPO_DATA_DIR/daily" >&2
  exit 2
fi

# --- Graph ---
TOPO_DATA_DIR="$DATA_DIR" "$BIN_DIR/graph" ${1:+"$1"}
