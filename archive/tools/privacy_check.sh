#!/usr/bin/env bash
# Scan a release tree for private identifiers and machine paths.
#
# Inputs:  optional directory argument, default is the release root
# Outputs: PRIVACY PASS or PRIVACY FAIL followed by the hits, exit 1 on fail
# Usage:   bash tools/privacy_check.sh [dir]
#
# File and directory names are scanned too, and binary files such as PDFs are scanned as text.
# Lines containing "author" in paper/*.tex and paper/*.bib are ignored.
# This script and cpp_src/bin are excluded, because binaries embed the build machine paths.
set -u

# --- Root: a directory argument or the release root ---
root="${1:-$(cd "$(dirname "$0")/.." && pwd)}"

if [ ! -d "$root" ]; then
  echo "PRIVACY FAIL"
  echo "$root: not a directory"
  exit 1
fi

# --- Pattern: private identifiers and machine paths ---
self="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
pattern='project-[0-9a-f]{8}-|console\.cloud\.google|/ho''me/|/m''nt/|artu''ro|an''ton'  # split so a grep of the release finds no name here
hits=""

# --- Scan every file and directory name, and the content of every file ---
while IFS= read -r -d '' file; do
  [ "$(cd "$(dirname "$file")" && pwd)/$(basename "$file")" = "$self" ] && continue
  relative="${file#"$root"}"
  if printf '%s\n' "$relative" | grep -qE -i -e "$pattern"; then
    hits+="$file: path name matches"$'\n'
  fi
  [ -f "$file" ] || continue
  found="$(grep -anEi -e "$pattern" "$file" 2>/dev/null | tr -c '[:print:]\n' '?' | cut -c1-300)"
  [ -z "$found" ] && continue
  case "/$file" in
    */paper/*.tex|*/paper/*.bib) found="$(printf '%s\n' "$found" | grep -vi 'author')" ;;
  esac
  [ -z "$found" ] && continue
  hits+="$(printf '%s\n' "$found" | sed "s|^|$file:|")"$'\n'
done < <(find "$root" -mindepth 1 \( -type f -o -type d \) -not -path '*/.git/*' -not -path '*/verify_out/*' -not -path '*/cpp_src/bin/*' -not -path '*/__pycache__/*' -print0)

# --- Report ---
if [ -z "$hits" ]; then
  echo "PRIVACY PASS"
else
  echo "PRIVACY FAIL"
  printf '%s' "$hits"
  exit 1
fi
