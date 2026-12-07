"""Labelled address pairs for the same-owner classifier.

Inputs:  ownermodel/dep_senders.parquet (01_classifier_pairs.py),
         persistence/ofac_entity_addrs.json (raw input)
Outputs: $OUT_DIR/ownermodel/pairs_features.parquet   a, b, y, kind, grp
Usage:   PYTHONHASHSEED=0 python 02_classifier_labels.py

03 computes the pair features from a and b, 04 trains on them with y, kind and grp.
A rerun does not reproduce the stored pairs, see 04_classifier_train.py.
Labels and OFAC pairs: docs/methods.md.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, duck
from common.tron import b58hex


# --- Parameters ---

# Inputs.
MODEL_DIR   = config.OUT_DIR / "ownermodel"
DEP_SENDERS = config.intermediate("ownermodel/dep_senders.parquet")
OFAC_FILE   = config.raw("persistence/ofac_entity_addrs.json")

# Output. The file name is historical, the features themselves come from 03.
OUT_PAIRS = config.output("ownermodel/pairs_features.parquet")

# Labelled pairs. All random draws use one generator seeded with SEED. Positives do not depend on
# row order. The negative and OFAC pairs walk through DuckDB rows, whose order depends on
# threading (so DuckDB runs one thread), and Python sets of address strings, whose order depends
# on the per-process hash seed (so PYTHONHASHSEED=0 is needed).
SEED                   = 0
MIN_PAYERS, MAX_PAYERS = 1, 5  # distinct payers of a deposit kept
MAX_DEPOSITS_PER_PAYER = 20    # more sampled deposits than this: a service

# OFAC validation pairs.
OFAC_SAME_PER_PARTY = 300   # at most this many same-party pairs per party
N_OFAC_CROSS        = 3000  # cross-party pairs

# DuckDB resources. One thread keeps the row order, and so the drawn pairs, repeatable.
THREADS  = 1
DUCK_MEM = "30GB"
DUCK_TMP = str(MODEL_DIR / "tmp")


# --- Setup ---

rng = np.random.default_rng(SEED)

con = duck.connect(DUCK_TMP, DUCK_MEM, THREADS, preserve_insertion_order=True)


def pair(a, b):
    """Return the unordered pair key (smaller address first)."""
    return (min(a, b), max(a, b))


# --- 1. Labelled pairs ---

# Labels (weak supervision, after Victor 2020). A deposit address belongs to one customer.
#   positive       both paid into one sampled deposit with 2 to MAX_PAYERS payers ever
#   hard negative  paid into different deposits of the same collector, no shared sampled deposit
#   easy negative  paid into deposits of different collectors
# One hard and one easy negative are drawn per positive.

# Sampled deposits with MIN_PAYERS..MAX_PAYERS distinct payers.
con.execute(f"""
    CREATE TABLE ds AS
    SELECT dep, collector, list(DISTINCT src) AS s
    FROM read_parquet('{DEP_SENDERS}')
    GROUP BY dep, collector
    HAVING count(DISTINCT src) BETWEEN {MIN_PAYERS} AND {MAX_PAYERS}
""")
D = con.execute("SELECT dep, collector, s FROM ds").fetchall()

# Positives: two payers of one deposit.
pos = {pair(a, b): c
       for _, c, s in D if len(s) > 1
       for a, b in itertools.combinations(sorted(s), 2)}

# home[a] = the (deposit, collector) pairs a paid into.
home = {}

for dep, c, s in D:
    for a in s:
        home.setdefault(a, set()).add((dep, c))

# Payers into too many sampled deposits are services (hot wallets), not users.
home = {a: hs for a, hs in home.items() if len(hs) <= MAX_DEPOSITS_PER_PAYER}
pos  = {k: c for k, c in pos.items() if k[0] in home and k[1] in home}

users = list(home)

# Payers per collector.
byc = {}

for a, hs in home.items():
    for c in {c for _, c in hs}:
        byc.setdefault(c, []).append(a)

DEPS = {a: frozenset(d for d, _ in hs) for a, hs in home.items()}
deps = DEPS.__getitem__

n          = len(pos)
hard, easy = {}, {}

# Hard negatives: two payers of the same collector with no shared deposit.
# Collectors are drawn in proportion to their number of payers.
col_of = {a: sorted({c for _, c in home[a]}) for a in users}
cs     = [c for c, L in byc.items() if len(L) > 1]
arr    = {c: np.array(byc[c]) for c in cs}
w      = np.array([len(byc[c]) for c in cs], float)
w /= w.sum()

while len(hard) < n:
    for ci in rng.choice(len(cs), size=2 * n, p=w):
        L    = arr[cs[ci]]
        i, j = rng.integers(len(L), size=2)
        if i == j:
            continue
        a, b = L[i], L[j]
        k    = pair(a, b)
        if k not in pos and not (deps(a) & deps(b)):
            hard[k] = cs[ci]
        if len(hard) >= n:
            break

# Easy negatives: two random payers with no collector in common.
U = np.array(users)

while len(easy) < n:
    for i, j in rng.integers(len(U), size=(2 * n, 2)):
        a, b = U[i], U[j]
        if a == b or set(col_of[a]) & set(col_of[b]):
            continue
        easy[pair(a, b)] = col_of[a][0]
        if len(easy) >= n:
            break

print(f"deposits with {MIN_PAYERS}-{MAX_PAYERS} payers {len(D)}; positive pairs {len(pos)}, "
      f"hard negatives {len(hard)}, easy negatives {len(easy)}", flush=True)


# --- 2. OFAC pairs ---

E = {e: sorted({b58hex(a) for a in L if a.startswith("T") and len(a) == 34})
     for e, L in json.load(open(OFAC_FILE)).items()}
E = {e: L for e, L in E.items() if L}

# Same party: up to OFAC_SAME_PER_PARTY random pairs per party.
ofac_same = {}

for e, L in E.items():
    P = list(itertools.combinations(L, 2))
    rng.shuffle(P)
    for a, b in P[:OFAC_SAME_PER_PARTY]:
        ofac_same[pair(a, b)] = e

# Different parties: N_OFAC_CROSS random pairs.
all_ofac   = [(a, e) for e, L in E.items() for a in L]
ofac_cross = {}

while len(ofac_cross) < N_OFAC_CROSS:
    (a, ea), (b, eb) = [all_ofac[i] for i in rng.choice(len(all_ofac), 2, replace=False)]
    if ea != eb:
        ofac_cross[pair(a, b)] = f"{ea}|{eb}"

# All pairs: (a, b, label, kind, group).
rows = ([(a, b, 1, "pos", c) for (a, b), c in pos.items()] +
        [(a, b, 0, "hard", c) for (a, b), c in hard.items()] +
        [(a, b, 0, "easy", c) for (a, b), c in easy.items()] +
        [(a, b, 1, "ofac_same", g) for (a, b), g in ofac_same.items()] +
        [(a, b, 0, "ofac_cross", g) for (a, b), g in ofac_cross.items()])

con.register("P0", pa.table({
    "a":    [r[0] for r in rows],
    "b":    [r[1] for r in rows],
    "y":    [r[2] for r in rows],
    "kind": [r[3] for r in rows],
    "grp":  [r[4] for r in rows],
}))
con.execute("CREATE TABLE P AS SELECT row_number() OVER () AS id, * FROM P0")


# --- 3. Output ---

T = con.execute("SELECT a, b, y, kind, grp FROM P ORDER BY id").fetch_arrow_table()


def col(k):
    """Return column k of the pair table as a numpy array."""
    return np.asarray(T.column(k).to_numpy(zero_copy_only=False))


# Rows stay in pair id order. features train (03) reads a and b, and its rows follow this order.
pq.write_table(pa.table({
    "a":    T.column("a"),
    "b":    T.column("b"),
    "y":    col("y").astype(int),
    "kind": col("kind").astype(str),
    "grp":  col("grp").astype(str),
}), OUT_PAIRS)
print(f"pairs {T.num_rows} written to {OUT_PAIRS}", flush=True)
