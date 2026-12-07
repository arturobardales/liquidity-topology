#!/usr/bin/env bash
# Shell twin of common/config.py.
#
# Inputs:  TOPO_DATA_DIR, TOPO_OUT_DIR, TOPO_PAPER_DIR (all optional)
# Outputs: exported CODE_DIR, DATA_DIR, OUT_DIR, PAPER_DIR, BIN_DIR and the TOPO_* variables
# Usage:   source common/config.sh

# --- Defaults: data next to this folder, intermediates in data/daily, exhibits in paper/ ---
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TOPO_DATA_DIR="${TOPO_DATA_DIR:-$CODE_DIR/../data}"
export TOPO_OUT_DIR="${TOPO_OUT_DIR:-$TOPO_DATA_DIR/daily}"
export TOPO_PAPER_DIR="${TOPO_PAPER_DIR:-$CODE_DIR/paper}"

# --- Short names used by the stage scripts ---
export CODE_DIR
export DATA_DIR="$TOPO_DATA_DIR"
export OUT_DIR="$TOPO_OUT_DIR"
export PAPER_DIR="$TOPO_PAPER_DIR"
export BIN_DIR="$CODE_DIR/cpp_src/bin"
