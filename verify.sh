#!/usr/bin/env bash
# Regenerate the exhibits into a scratch area and compare them with the reference.
#
# Inputs:  PYTHON (default python3), VERIFY_OUT (default <release>/verify_out),
#          TOPO_REFERENCE_DIR (default <release>/paper, the shipped exhibits),
#          VERIFY_SEED_DIR (optional)
# Outputs: one line per exhibit (MATCH, DIFF, ERROR or MISSING) and a SUMMARY line.
#          Files go to VERIFY_OUT only.
#          With --strict the exit status is 1 on DIFF, ERROR, FAILED or MISSING.
# Usage:   bash verify.sh [--estimate] [--strict]
#
# The reference is the shipped paper/ folder. VERIFY_OUT/paper is recreated on every run.
# VERIFY_OUT/work is kept, so files may be pre-copied.
# With --estimate, work is refilled from VERIFY_SEED_DIR, except the files stage 05 regenerates.
# ERROR means no verdict, an unreadable reference or no match column.
set -u
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"

# --- Options ---
estimate=0
strict=0

for arg in "$@"; do
  case "$arg" in
    --estimate) estimate=1 ;;
    --strict) strict=1 ;;
    *) echo "unknown option $arg" >&2; exit 2 ;;
  esac
done

# --- Guard: VERIFY_OUT must not be the release folder or overlap a reference folder ---
# VERIFY_OUT/paper is deleted below, so an overlap would delete the shipped exhibits.
VERIFY_OUT="${VERIFY_OUT:-$CODE_DIR/verify_out}"
REF="${TOPO_REFERENCE_DIR:-$CODE_DIR/paper}"
out_abs="$(realpath -m "$VERIFY_OUT")"
out_prefix="${out_abs%/}"  # "/" becomes "", so the patterns below also catch the root
code_abs="$(realpath -m "$CODE_DIR")"
[ "$out_abs" = "$code_abs" ] && { echo "refusing VERIFY_OUT=$VERIFY_OUT, it is the release folder" >&2; exit 2; }

for protected in "$(realpath -m "$REF")" "$code_abs/paper"; do
  case "$protected/" in
    "$out_prefix"/*) echo "refusing VERIFY_OUT=$VERIFY_OUT, it contains the reference $protected" >&2; exit 2 ;;
  esac
  case "$out_abs/" in
    "$protected"/*) echo "refusing VERIFY_OUT=$VERIFY_OUT, it lies inside the reference $protected" >&2; exit 2 ;;
  esac
done

# --- Scratch folders: paper is rebuilt every run, work holds the intermediates ---
rm -rf "$VERIFY_OUT/paper"
[ "$estimate" = 1 ] && rm -rf "$VERIFY_OUT/work"
mkdir -p "$VERIFY_OUT/work" "$VERIFY_OUT/paper"

# --- Seed: copy the intermediates the exhibits need ---
if [ -n "${VERIFY_SEED_DIR:-}" ]; then
  if [ "$estimate" = 1 ]; then
    # Skip files that a stage 05 script writes, they are regenerated below.
    (cd "$VERIFY_SEED_DIR" && find . -type f) | while IFS= read -r rel; do
      grep -qF -- "${rel##*/}" "$CODE_DIR"/05_estimation/*.py 2>/dev/null && continue
      mkdir -p "$VERIFY_OUT/work/$(dirname "$rel")"
      cp "$VERIFY_SEED_DIR/$rel" "$VERIFY_OUT/work/$rel"
    done
  else
    cp -R "$VERIFY_SEED_DIR"/. "$VERIFY_OUT/work/"
  fi
fi

# --- Point the scripts at the scratch folders and the references ---
export TOPO_OUT_DIR="$VERIFY_OUT/work"
export TOPO_PAPER_DIR="$VERIFY_OUT/paper"
compare="$CODE_DIR/tools/compare.py"

# --- Run the scripts ---

# Run one script with Python or bash by extension, counting a failure.
run_script() {
  local script="$1"
  case "$script" in
    *.py) "$PY" "$script" ;;
    *.sh) bash "$script" ;;
  esac || { echo "FAILED $(basename "$script")"; failed=$((failed + 1)); }
}
failed=0

# Stage 05 only with --estimate, then every stage 06 script in order.
if [ "$estimate" = 1 ]; then
  for script in "$CODE_DIR"/05_estimation/[0-9][0-9]_*.py; do
    [ -e "$script" ] && run_script "$script"
  done
fi

ordered="$(ls "$CODE_DIR"/06_exhibits 2>/dev/null | grep -E '^[0-9][0-9]_.*\.(py|sh)$' | sort)"
for name in $ordered; do
  run_script "$CODE_DIR/06_exhibits/$name"
done

# --- Compare with the references ---
match=0
diff=0
missing=0
error=0

# Print one result line and count it by its first word.
report() {
  echo "$*"
  case "${1%% *}" in
    MATCH) match=$((match + 1)) ;;
    DIFF) diff=$((diff + 1)) ;;
    MISSING) missing=$((missing + 1)) ;;
    *) error=$((error + 1)) ;;
  esac
}

# Compare one exhibit. Arguments are kind, label, new file, reference file.
check() {
  local kind="$1" label="$2" new="$3" ref="$4"
  local result verdict

  if [ ! -f "$new" ]; then
    report "MISSING $label"
    return
  fi

  if [ ! -r "$ref" ]; then
    report "ERROR $label reference unreadable"
    return
  fi

  result="$("$PY" "$compare" "$kind" "$new" "$ref" 2>/dev/null)"
  verdict="${result%% *}"
  case "$verdict" in
    MATCH|DIFF) report "$verdict $label${result#"$verdict"}" ;;
    *) report "ERROR $label compare failed" ;;
  esac
}

# Tables, then figure data, then figures.
for name in typical_hour rateonly rateonly_wallet rate_sign rate_sign_wallet ph_events time_filt time_filt_long circ_type; do
  check table "tbl_p_$name.tex" "$TOPO_PAPER_DIR/tables/tbl_p_$name.tex" "$REF/tables/tbl_p_$name.tex"
done
for name in p_time_filt p_netting_need p_fomc_hourly; do
  check csv "plots/data/$name.csv" "$TOPO_PAPER_DIR/plots/data/$name.csv" "$REF/plots/data/$name.csv"
done
for name in fig_p_netting_need fig_p_fomc_hourly_own; do
  check pdf "plots/$name.pdf" "$TOPO_PAPER_DIR/plots/$name.pdf" "$REF/plots/$name.pdf"
done

# --- Text numbers ---
# Every row of text_numbers.csv must have match=yes.
numbers="$TOPO_PAPER_DIR/text_numbers.csv"

if [ ! -f "$numbers" ]; then
  report "MISSING text_numbers.csv"
else
  bad="$("$PY" - "$numbers" <<'PYEOF'
import csv
import sys
reader = csv.DictReader(open(sys.argv[1]))
rows = list(reader)
if "match" not in (reader.fieldnames or []):
    print("nomatch")
else:
    print(sum(1 for row in rows if row["match"] != "yes") if rows else "empty")
PYEOF
)"
  if [ "$bad" = nomatch ]; then
    report "ERROR text_numbers.csv has no match column"
  elif [ "$bad" = empty ]; then
    report "DIFF text_numbers.csv no data rows"
  elif [ "$bad" = 0 ]; then
    report "MATCH text_numbers.csv"
  else
    report "DIFF text_numbers.csv $bad rows with match!=yes"
  fi
fi

# --- Summary and exit status ---
echo "SUMMARY match=$match diff=$diff error=$error missing=$missing failed=$failed"
[ "$diff" -gt 0 ] && exit 1
[ "$error" -gt 0 ] && exit 1
[ "$failed" -gt 0 ] && exit 1
[ "$strict" = 1 ] && [ "$missing" -gt 0 ] && exit 1
exit 0
