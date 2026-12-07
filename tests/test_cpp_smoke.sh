#!/usr/bin/env bash
# Smoke test for the encode and bins C++ programs on one real day.
# Purpose: check that encode turns real transfers into the same edges as the stored
#   edge file, and that bins 3600 reproduces the stored hourly payments and value of
#   the wallet network and of the owner network (rule, from own.bin).
# Inputs: TOPO_DATA_DIR (required, the real data folder with daily/), the built
#   programs in cpp_src/bin/, optional SMOKE_DIR (scratch root, kept after the run,
#   default a mktemp -d folder that is removed on exit), optional SMOKE_DAY
#   (default 2020-01-01), optional PYTHON (default python3, needs pyarrow, numpy).
# Outputs: SMOKE PASS on success, otherwise a message and exit 1.
# Usage: TOPO_DATA_DIR=<data> [SMOKE_DIR=<scratch>] bash tests/test_cpp_smoke.sh
# The scratch root holds a copy of one day of transfers and an addr_features table
#   cut to that day's addresses, and an own.bin cut to the same addresses. The
#   real folder is only read. The real own.bin and keys.bin are memory mapped.
set -eu
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
bin="$here/../cpp_src/bin"
day="${SMOKE_DAY:-2020-01-01}"
: "${TOPO_DATA_DIR:?set TOPO_DATA_DIR to the real data folder}"
real="$TOPO_DATA_DIR/daily"

if [ -n "${SMOKE_DIR:-}" ]; then
  root="$SMOKE_DIR"
else
  root="$(mktemp -d)"
  trap 'rm -rf "$root"' EXIT
fi

for prog in encode bins; do
  [ -x "$bin/$prog" ] || { echo "SMOKE FAIL: $bin/$prog is not built (run make in cpp_src/)"; exit 1; }
done

# Python with pyarrow and numpy: PYTHON if set, else python3.
python="${PYTHON:-python3}"

rm -rf "$root/data"
mkdir -p "$root/data/daily/transfers/day=$day" "$root/data/daily/addr_features"
cp "$real/transfers/day=$day/part.parquet" "$root/data/daily/transfers/day=$day/part.parquet"

echo "smoke: cutting addr_features to the addresses of $day"
"$python" -I - "$real" "$root/data/daily" "$day" <<'PY'
import glob, sys
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

real, tmp, day = sys.argv[1:4]
transfers = pq.read_table(f"{tmp}/transfers/day={day}/part.parquet", columns=["src", "dst"])
wanted = pa.concat_arrays([c for col in transfers.columns for c in col.chunks]).unique()
kept = []
for path in sorted(glob.glob(f"{real}/addr_features/b=*.parquet")):
    addr = pq.read_table(path, columns=["addr"]).column("addr")
    kept.append(addr.filter(pc.is_in(addr, value_set=wanted)))
kept = pa.chunked_array([c for k in kept for c in k.chunks]).combine_chunks().unique()
missing = len(wanted) - len(kept)
assert missing == 0, f"{missing} transfer addresses are absent from addr_features"
pq.write_table(pa.table({"addr": kept}), f"{tmp}/addr_features/b=0.parquet")
print(f"smoke: {len(kept)} addresses")
PY

export TOPO_DATA_DIR="$root/data"
echo "smoke: encode"
"$bin/encode" 4 2> "$root/encode.log"

echo "smoke: cutting own.bin to the addresses of $day"
"$python" -I - "$real" "$root/data/daily" <<'PY'
import sys
import numpy as np

real, tmp = sys.argv[1:3]
real_keys = np.memmap(f"{real}/cpp/keys.bin", dtype="S20", mode="r")
real_owner = np.memmap(f"{real}/cpp/own.bin", dtype="<u4", mode="r")
day_keys = np.fromfile(f"{tmp}/cpp/keys.bin", dtype="S20")
real_ids = np.searchsorted(real_keys, day_keys)
assert (real_keys[real_ids] == day_keys).all(), "an address of the day is absent from the real keys.bin"
# Owner ids stay in the real id space. Only equality and order of ids matter to bins.
np.asarray(real_owner[real_ids], dtype="<u4").tofile(f"{tmp}/cpp/own.bin")
print(f"smoke: own.bin for {len(day_keys)} addresses")
PY

echo "smoke: bins 3600 wallet=wallet rule=own.bin"
"$bin/bins" 3600 "$root/bins60.csv" wallet=wallet rule=own.bin 2> "$root/bins.log"

echo "smoke: comparing with the stored files"
"$python" -I - "$real" "$root/data/daily" "$day" "$root/bins60.csv" <<'PY'
import sys
import numpy as np

real, tmp, day, bins_csv = sys.argv[1:5]
EDGE = np.dtype([("s", "<u4"), ("d", "<u4"), ("ts", "<u4"), ("pad", "<u4"), ("amt", "<i8")])
ROW = np.dtype([("src", "S20"), ("dst", "S20"), ("ts", "<u4"), ("amt", "<i8")])
UNMATCHED = 0xFFFFFFFF

def addresses(root):
    keys = np.memmap(f"{root}/cpp/keys.bin", dtype="S20", mode="r")
    edges = np.fromfile(f"{root}/cpp/edges/{day}.bin", dtype=EDGE)
    assert not (edges["s"] == UNMATCHED).any() and not (edges["d"] == UNMATCHED).any(), "unmatched endpoint"
    rows = np.empty(len(edges), dtype=ROW)
    rows["src"] = keys[edges["s"]]
    rows["dst"] = keys[edges["d"]]
    rows["ts"] = edges["ts"]
    rows["amt"] = edges["amt"]
    return np.sort(rows)

new, old = addresses(tmp), addresses(real)
assert len(new) == len(old), f"edge count {len(new)} != stored {len(old)}"
assert (new == old).all(), "edge multiset differs from the stored edge file"
print(f"smoke: {len(new)} edges match")

# bins writes network,bin_start,payments,value. The stored file has five more columns after
# these, so only the first four fields of each row are compared.
KEPT = 4

def network_rows(path, network, lo, hi):
    out = []
    for line in open(path).read().splitlines()[1:]:
        fields = line.split(",")
        if fields[0] == network and lo <= int(fields[1]) < hi:
            out.append(",".join(fields[:KEPT]))
    return out

wallet = network_rows(bins_csv, "wallet", 0, 1 << 40)
assert wallet, "bins wrote no wallet rows"
starts = [int(r.split(",")[1]) for r in wallet]
lo, hi = min(starts), min(starts) + 86400
for network in ("wallet", "rule"):
    got = network_rows(bins_csv, network, lo, hi)
    want = network_rows(f"{real}/cpp/bins60.csv", network, lo, hi)
    assert got, f"bins wrote no {network} rows"
    assert got == want, f"{network} rows differ: {len(got)} new, {len(want)} stored"
    print(f"smoke: {len(got)} hourly {network} rows match")
PY
echo "SMOKE PASS"
