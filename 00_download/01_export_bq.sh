#!/usr/bin/env bash
# Export the raw Tron USDT and USDC Transfer events from BigQuery and download them.
#
# Inputs:  tron_usdt_usdc_export.sql next to this script, and a Cloud Storage bucket name
# Outputs: gs://<bucket>/tron/tron_usdt_usdc_*.parquet, copied to $DATA_DIR/googl/tron/
# Usage:   bash 01_export_bq.sh my-bucket          dry run, prints the bytes the query scans
#          RUN=1 bash 01_export_bq.sh my-bucket    runs the export (billable), then downloads
#
# Needs bq and gsutil, logged in to a project with billing (taken from the SDK configuration).
# The July 2026 export used for the paper is not reproduced by a rerun, see PROVENANCE.md.
set -e

# --- Setup ---
BUCKET=${1:?usage: 01_export_bq.sh <gcs-bucket>}
HERE=$(cd "$(dirname "$0")" && pwd)
. "$HERE/../common/config.sh"
URI="gs://$BUCKET/tron/tron_usdt_usdc_*.parquet"

# --- Query ---
# The SQL file is a plain SELECT. Wrapping it in EXPORT DATA names the files
# tron_usdt_usdc_000000000000.parquet and so on, as in the data root.
SQL="EXPORT DATA OPTIONS (uri = '$URI', format = 'PARQUET', overwrite = true) AS
$(cat "$HERE/tron_usdt_usdc_export.sql")"

# --- Dry run ---
bq query --use_legacy_sql=false --dry_run "$SQL"
[ "${RUN:-0}" = 1 ] || { echo "dry run only, set RUN=1 to export"; exit 0; }

# --- Export and download ---
bq query --use_legacy_sql=false "$SQL"
mkdir -p "$DATA_DIR/googl/tron"
gsutil -m cp "$URI" "$DATA_DIR/googl/tron/"
