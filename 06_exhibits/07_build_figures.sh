#!/usr/bin/env bash
# Build the pgfplots figures as standalone PDFs.
#
# Inputs:  figures/<name>.tex next to this script, ../paper/stablecoin.tex
#          plots/data/*.csv under TOPO_PAPER_DIR
# Outputs: plots/fig_p_netting_need.pdf and plots/fig_p_fomc_hourly_own.pdf under TOPO_PAPER_DIR
# Usage:   bash 07_build_figures.sh [figure_name ...]
#
# Each figure is compiled in a temporary directory with the standalone class.
# The data paths in the figures are relative, so pdflatex runs inside TOPO_PAPER_DIR.
# Only TOPO_PAPER_DIR is searched, so a figure fails when its data file is missing there.
set -e

# --- Setup ---
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$HERE/../common/config.sh"
PAPER_TEX="$HERE/../paper/stablecoin.tex"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$PAPER_DIR/plots"

# --- Preamble: line 2 of the paper up to \title ---
# The geometry, externaldocument and xr-hyper lines are removed.
{
  echo '\documentclass[12pt,border=1pt]{standalone}'
  sed -n '2,/^\\title/p' "$PAPER_TEX" | sed '$d' | grep -v -e '{geometry}' -e externaldocument -e xr-hyper
} > "$WORK/pre.tex"

# --- Compile each figure ---
FIGS=${*:-fig_p_netting_need fig_p_fomc_hourly_own}
status=0

for f in $FIGS; do
  {
    cat "$WORK/pre.tex"
    echo '\begin{document}'
    echo "\\input{$HERE/figures/$f.tex}"
    echo '\end{document}'
  } > "$WORK/$f.tex"

  if (cd "$PAPER_DIR" && TEXINPUTS="$PAPER_DIR:" pdflatex -interaction=nonstopmode -output-directory="$WORK" "$WORK/$f.tex" > "$WORK/$f.stdout" 2>&1); then
    cp "$WORK/$f.pdf" "$PAPER_DIR/plots/$f.pdf"
    echo "built plots/$f.pdf"
  else
    echo "FAILED $f"
    grep '^!' "$WORK/$f.log" | head -3
    status=1
  fi
done

exit $status
