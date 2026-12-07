#!/usr/bin/env bash
# Hourly payment-network bins for the wallet, rule-owner and classifier-owner networks,
# and five-minute bins of the wallet network.
#
# Inputs:  $DATA_DIR/daily/cpp/edges/*.bin, own.bin and user_c99all.bin, and the built cpp_src/bin/bins
# Outputs: $OUT_DIR/cpp/bins60.csv and $OUT_DIR/cpp/bins5.csv (network,bin_start,payments,value)
# Usage:   bash 02_time_bins_cpp.sh [--days D1,D2]
# C++:     cpp_src/bins.cpp (cpp_src/bin/bins)
#
# The program always reads its inputs from $TOPO_DATA_DIR/daily and ignores TOPO_OUT_DIR.
# It sets its own OpenMP thread count.
# With --days the run stops with an error if the edge file of a chosen day is missing.
set -eu
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/common/config.sh"

# --- Options ---
days=""

while [ $# -gt 0 ]; do
  case "$1" in
    --days) days="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

# --- Output guard: refuse to replace an existing file unless TOPO_OVERWRITE=1 ---
out="$OUT_DIR/cpp/bins60.csv"
out5="$OUT_DIR/cpp/bins5.csv"

for file in "$out" "$out5"; do
  if [ -e "$file" ] && [ "${TOPO_OVERWRITE:-0}" != "1" ]; then
    echo "$file exists, set TOPO_OVERWRITE=1 to replace it" >&2
    exit 1
  fi
done

mkdir -p "$OUT_DIR/cpp"

# --- Input root: the whole data folder ---
# With --days it is a temporary root holding only the chosen edge files.
source_root="$DATA_DIR"

if [ -n "$days" ]; then
  # Link every file of daily/cpp except the edges folder, then link the chosen edge files.
  source_root="$(mktemp -d)"
  trap 'rm -rf "$source_root"' EXIT
  mkdir -p "$source_root/daily/cpp/edges"

  for file in "$DATA_DIR"/daily/cpp/*; do
    [ "$(basename "$file")" = "edges" ] && continue
    ln -s "$file" "$source_root/daily/cpp/$(basename "$file")"
  done

  for day in ${days//,/ }; do
    if [ ! -f "$DATA_DIR/daily/cpp/edges/$day.bin" ]; then
      echo "missing edge file for $day: $DATA_DIR/daily/cpp/edges/$day.bin" >&2
      exit 1
    fi

    ln -s "$DATA_DIR/daily/cpp/edges/$day.bin" "$source_root/daily/cpp/edges/$day.bin"
  done
fi

# --- Run the C++ binner on 3600-second bins ---
TOPO_DATA_DIR="$source_root" "$BIN_DIR/bins" 3600 "$out" \
  wallet=wallet rule=own.bin class99all=user_c99all.bin
echo "wrote $out"

# --- Run it again on 300-second bins of the wallet network ---
# 09_five_minute_sample.py counts these bins. Every network has the same bins, so one is enough.
TOPO_DATA_DIR="$source_root" "$BIN_DIR/bins" 300 "$out5" wallet=wallet
echo "wrote $out5"
