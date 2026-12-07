#!/usr/bin/env bash
# Run the pipeline stages 00 to 06 in order.
#
# Inputs:  TOPO_DATA_DIR, TOPO_OUT_DIR, TOPO_PAPER_DIR, TOPO_OVERWRITE, PYTHON (default python3),
#          N_PROCS (parallel workers, default 8)
# Outputs: everything the stage scripts write, see docs/pipeline.md
# Usage:   bash run_all.sh [first_stage [last_stage]]   stages are numbers from 0 to 6
#          bash run_all.sh --list                        print the commands without running them
#
# Stage 00 only prints instructions and never calls BigQuery.
# The run stops at the first failing command.
# Every printed command is tagged [SQL], [DuckDB], [Python], [C++] or [LaTeX].
# Stages 02, 03 and 04 build cpp_src/ first, so each can be run alone. The C++ steps of stages 02 to 04 need TOPO_OUT_DIR at its
# default $TOPO_DATA_DIR/daily, because they read and write there.
set -eu
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common/config.sh"
PY="${PYTHON:-python3}"
N="${N_PROCS:-8}"

# --- Options: stage range or --list ---
LIST=0
FIRST=0
LAST=6

if [ "${1:-}" = "--list" ]; then
  LIST=1
else
  [ $# -ge 1 ] && FIRST="$1"
  [ $# -ge 2 ] && LAST="$2"
  [ $# -le 2 ] || { echo "usage: run_all.sh [first_stage [last_stage]] | --list" >&2; exit 2; }
fi

case "$FIRST$LAST" in
  *[!0-9]*) echo "stage numbers must be digits from 0 to 6" >&2; exit 2 ;;
esac
FIRST=$((10#$FIRST))
LAST=$((10#$LAST))

if [ "$FIRST" -gt 6 ] || [ "$LAST" -gt 6 ] || [ "$FIRST" -gt "$LAST" ]; then
  echo "stages must satisfy 0 <= first <= last <= 6" >&2
  exit 2
fi

# --- Helpers ---

# Print a command with its language tag $1 and run it, or only print it with --list.
run() {
  local tag="$1"
  shift
  local text="$*"
  echo "+ $tag ${text//$CODE_DIR\//}"
  [ "$LIST" = 1 ] || "$@"
}

# Run script $2 with the Python interpreter or with bash, depending on its extension.
# $1 is the language tag of the step.
step() {
  local tag="$1" script="$2"
  shift 2
  case "$script" in
    *.py) run "$tag" "$PY" "$CODE_DIR/$script" "$@" ;;
    *.sh) run "$tag" bash "$CODE_DIR/$script" "$@" ;;
  esac
}

# Compile the C++ programs. make does nothing when they are up to date.
build_cpp() {
  run "[C++]" make -C "$CODE_DIR/cpp_src" all
}

# --- Stages ---

# Stage 00, raw data: instructions only.
stage_00() {
  cat <<'TEXT'
Stage 00 only prints instructions. Nothing is downloaded here.
The raw Tron export is a BigQuery export of the USDT and USDC Transfer events.
Read 00_download/PROVENANCE.md for where every raw input comes from.
To export the Tron data yourself, read 00_download/tron_usdt_usdc_export.sql and run
00_download/01_export_bq.sh. The script does a dry run unless you tell it otherwise, and the
bytes scanned are billed to your own project.
Put the raw files under $TOPO_DATA_DIR as listed in 00_download/PROVENANCE.md and continue with stage 01.
[SQL] 00_download/tron_usdt_usdc_export.sql, run by 00_download/01_export_bq.sh (not run here)
[Python] 00_download/02_ofac_addresses.py, builds the OFAC address file from the downloaded SDN list (not run here)
TEXT
}

# Stage 01, extract the daily files from the raw export.
stage_01() {
  # Both scripts use DuckDB with its own threads, so they run one at a time.
  step "[DuckDB]" 01_extract/01_extract_days.py
  step "[DuckDB]" 01_extract/02_consolidate_days.py
  step "[DuckDB]" 01_extract/03_daily_activity.py
}

# Stage 02, the deposit-address rule owners. Stage 03 reads its outputs.
stage_02() {
  build_cpp
  step "[DuckDB]" 02_owners_rule/01_rule_owner_map.py
  step "[C++]" 02_owners_rule/02_encode_edges_cpp.sh "$N"
  step "[C++]" 02_owners_rule/03_rule_graph_cpp.sh "$N"
  step "[DuckDB]" 02_owners_rule/04_rule_owner_transfers.py
}

# Stage 03, the classifier owners. Stage 04 reads its outputs.
stage_03() {
  build_cpp
  step "[DuckDB]" 03_owners_classifier/01_classifier_pairs.py
  # A fixed hash seed makes a new run repeatable. It does not reproduce the stored pairs.
  run "[DuckDB]" env PYTHONHASHSEED=0 "$PY" "$CODE_DIR/03_owners_classifier/02_classifier_labels.py"
  step "[C++]" 03_owners_classifier/03_classifier_features_cpp.sh "$N"
  step "[Python]" 03_owners_classifier/04_classifier_train.py
  echo "Note: 05 builds the shipped model/catboost_model.cpp. To use the model just trained, copy"
  echo "its export from \$TOPO_OUT_DIR/model/catboost_model.cpp into model/ first."
  step "[C++]" 03_owners_classifier/05_classifier_score_cluster_cpp.sh "$N"
  step "[Python]" 03_owners_classifier/06_within_owner_shares.py
}

# Stage 04, hourly network measures. Stage 05 reads these tables.
stage_04() {
  build_cpp
  step "[Python]" 04_network_measures/01_custodial_flag.py
  step "[C++]" 04_network_measures/02_time_bins_cpp.sh
  step "[Python]" 04_network_measures/03_hourly_circulation.py --procs "$N"
  step "[Python]" 04_network_measures/04_hourly_cycles.py --procs "$N"
  step "[Python]" 04_network_measures/05_hourly_retention.py --procs "$N"
  step "[Python]" 04_network_measures/06_circ_by_type.py --procs "$N"
  step "[Python]" 04_network_measures/07_time_filtration.py --procs "$N"
  step "[Python]" 04_network_measures/07_time_filtration.py --procs "$N" --anchors 11,13,15,16 --windows 5,15,30,60 --out time_filtration_anchors.csv
  step "[Python]" 04_network_measures/08_netting_need.py --procs "$N"
  step "[Python]" 04_network_measures/09_five_minute_sample.py
}

# Stage 05, estimation. Stage 06 reads these files.
stage_05() {
  export TOPO_WORKERS="${TOPO_WORKERS:-$N}"
  step "[Python]" 05_estimation/01_hourly_rd.py
  step "[Python]" 05_estimation/02_rate_sign_usmpd.py
  step "[Python]" 05_estimation/03_circ_type_rd.py
  step "[Python]" 05_estimation/04_time_filt_rd.py
  step "[Python]" 05_estimation/05_typical_hour.py
  step "[Python]" 05_estimation/06_time_filtration_typical.py
  step "[Python]" 05_estimation/07_fomc_hourly_event_study.py
}

# Stage 06, tables, figures and text numbers.
stage_06() {
  step "[Python]" 06_exhibits/01_tables_rd.py
  step "[Python]" 06_exhibits/02_tables_rate_sign.py
  step "[Python]" 06_exhibits/03_table_typical_hour.py
  step "[Python]" 06_exhibits/04_table_circ_type.py
  step "[Python]" 06_exhibits/05_tables_time_filt.py
  step "[Python]" 06_exhibits/06_figure_data.py
  step "[LaTeX]" 06_exhibits/07_build_figures.sh
  step "[Python]" 06_exhibits/08_text_numbers.py
}

# --- Run the chosen stages in order ---
for stage in 0 1 2 3 4 5 6; do
  [ "$stage" -ge "$FIRST" ] && [ "$stage" -le "$LAST" ] || [ "$LIST" = 1 ] || continue
  echo "stage 0$stage"
  "stage_0$stage"
done
