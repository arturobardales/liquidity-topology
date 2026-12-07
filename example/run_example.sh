#!/usr/bin/env bash
# Run the real pipeline, stages 01 to 06, on a small synthetic data root and summarise the result.
#
# Inputs:  EXAMPLE_DIR (default ${TMPDIR:-/tmp}/liquidity-topology-example), N_PROCS (default up to 16)
# Outputs: $EXAMPLE_DIR/data (raw inputs and daily/), $EXAMPLE_DIR/paper (tables and figure data),
#          $EXAMPLE_DIR/pipeline.log and $EXAMPLE_DIR/summary.json
# Usage:   pixi run bash example/run_example.sh
#
# EXAMPLE_DIR is cleared at the start. A non-empty folder without the marker file is refused.
# The release paper/ folder is never written, TOPO_PAPER_DIR points into EXAMPLE_DIR.
set -euo pipefail

# --- Setup ---
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXAMPLE_DIR="${EXAMPLE_DIR:-${TMPDIR:-/tmp}/liquidity-topology-example}"
MARKER="$EXAMPLE_DIR/.liquidity_topology_example"
PY="${PYTHON:-python3}"

# Parallel workers: all cores up to 16.
cores="$(nproc 2>/dev/null || echo 8)"
export N_PROCS="${N_PROCS:-$(( cores < 16 ? cores : 16 ))}"

# --- Fresh example folder ---
if [ -d "$EXAMPLE_DIR" ] && [ -n "$(ls -A "$EXAMPLE_DIR")" ] && [ ! -e "$MARKER" ]; then
  echo "$EXAMPLE_DIR is not empty and was not made by this script, choose another EXAMPLE_DIR" >&2
  exit 2
fi
rm -rf "$EXAMPLE_DIR/data" "$EXAMPLE_DIR/paper" "$EXAMPLE_DIR/pipeline.log" "$EXAMPLE_DIR/summary.json"
mkdir -p "$EXAMPLE_DIR"
touch "$MARKER"

# The pipeline reads and writes only here. TOPO_OUT_DIR stays at its default, as the C++ steps need.
export TOPO_DATA_DIR="$EXAMPLE_DIR/data"
export TOPO_PAPER_DIR="$EXAMPLE_DIR/paper"
unset TOPO_OUT_DIR TOPO_OVERWRITE
LOG="$EXAMPLE_DIR/pipeline.log"
start=$SECONDS
echo "example folder: $EXAMPLE_DIR (full log in pipeline.log), $N_PROCS workers"

# Run a command with its output going to the log, and show only the stage and command lines.
# The exit status is that of the command, not of the filter.
logged() {
  local status
  set +e
  "$@" 2>&1 | tee -a "$LOG" | grep --line-buffered -E '^(stage |\+ |synthetic data|FAILED|built )'
  status="${PIPESTATUS[0]}"
  set -e
  return "$status"
}

# --- Synthetic raw inputs ---
logged "$PY" "$CODE_DIR/example/make_synthetic.py" "$TOPO_DATA_DIR"

# --- Stages 01 to 05: extract, rule owners, classifier owners, network measures, estimation ---
logged bash "$CODE_DIR/run_all.sh" 1 5

# --- Stage 06: the exhibits that work on a few months of 2024 ---
# The netting-need figure has a column per period from 2020 on, so it cannot be built here.
echo "stage 06"
for script in 01_tables_rd.py 02_tables_rate_sign.py 03_table_typical_hour.py 04_table_circ_type.py \
              05_tables_time_filt.py 06_figure_data.py 08_text_numbers.py; do
  echo "+ [Python] 06_exhibits/$script"
  logged "$PY" "$CODE_DIR/06_exhibits/$script"
done

# The event-study figure needs pdflatex and pgfplots, which pixi does not provide.
if command -v pdflatex > /dev/null; then
  echo "+ [LaTeX] 06_exhibits/07_build_figures.sh fig_p_fomc_hourly_own"
  logged bash "$CODE_DIR/06_exhibits/07_build_figures.sh" fig_p_fomc_hourly_own
else
  echo "pdflatex not found, skipping 06_exhibits/07_build_figures.sh"
fi

# --- Summary ---
"$PY" "$CODE_DIR/example/summarize.py" "$EXAMPLE_DIR" --seconds "$(( SECONDS - start ))"
