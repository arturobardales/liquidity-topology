"""Labelled pairs and the first same-owner classifier on node-level covariates (CatBoost).

Inputs:  ownermodel/dep_senders.parquet and nbrs.parquet (01_classifier_pairs.py), addr_features/,
         owner_map.parquet (01_rule_owner_map.py), persistence/ofac_entity_addrs.json (raw input)
Outputs: $OUT_DIR/ownermodel/pairs_features.parquet, cv.json, model.cbm
Usage:   PYTHONHASHSEED=0 TRAIN_THREADS=1 python 02_classifier_labels.py

A rerun does not reproduce the stored classifier, see 04_classifier_train.py.
TRAIN_MEM and TRAIN_TMP set DuckDB.
Labels, features and the OFAC pairs that 08 scores are described in docs/methods.md.
"""
import itertools
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, duck
from common.tron import b58hex


# --- Parameters ---

# Inputs.
MODEL_DIR     = config.OUT_DIR / "ownermodel"
DEP_SENDERS   = config.intermediate("ownermodel/dep_senders.parquet")
NBRS          = config.intermediate("ownermodel/nbrs.parquet")
ADDR_FEATURES = config.intermediate("addr_features") / "b=*.parquet"
MAP_FILE      = config.intermediate("owner_map.parquet")
OFAC_FILE     = config.raw("persistence/ofac_entity_addrs.json")

# Outputs.
OUT_PAIRS = config.output("ownermodel/pairs_features.parquet")
OUT_CV    = config.output("ownermodel/cv.json")
OUT_MODEL = config.output("ownermodel/model.cbm")

# Labelled pairs. All random draws use one generator seeded with SEED. Positives do not depend on
# row order. The negative and OFAC pairs still change from run to run unless PYTHONHASHSEED=0 and
# TRAIN_THREADS=1, because the draws walk through DuckDB rows (order depends on threading) and
# Python sets of address strings (order depends on the per-process hash seed).
SEED                   = 0
MIN_PAYERS, MAX_PAYERS = 1, 5  # distinct payers of a deposit kept
MAX_DEPOSITS_PER_PAYER = 20    # more sampled deposits than this: a service

# OFAC validation pairs.
OFAC_SAME_PER_PARTY = 300   # at most this many same-party pairs per party
N_OFAC_CROSS        = 3000  # cross-party pairs

# Model and cross-validation.
N_FOLDS  = 5
CATBOOST = dict(iterations=600, depth=6, learning_rate=0.08, loss_function="Logloss",
                verbose=0, allow_writing_files=False, random_seed=0)
THREADS  = int(os.environ.get("TRAIN_THREADS", "16"))

# DuckDB resources.
DUCK_MEM = os.environ.get("TRAIN_MEM", "30GB")
DUCK_TMP = os.environ.get("TRAIN_TMP", str(MODEL_DIR / "tmp"))

# Feature order (the model and features.cpp use this order).
FEAT = ["d_first", "d_last", "life_overlap", "d_ldays", "d_months", "d_rate", "min_ldays",
        "s_lsent", "d_lsent", "s_lrecv", "d_lrecv", "d_lnout", "d_lnin",
        "hour_cos", "hour_js", "peak_gap", "wday_cos",
        "same_funder", "funded_other", "fan_min", "fan_max", "d_fund_h",
        "fwd_max", "fwd_min",
        "nb_overlap", "nb_jaccard", "nb_degmin", "direct_link"]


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


# --- 3. Node covariates, neighbour overlap and the rule baseline ---

# Pair features (names in FEAT) come from each address's lifetime covariates in addr_features:
# age, frequency, size, timing, first funder, forwarding and neighbours. The SQL below groups them.
# Pairs where either address has no covariates (ok = False) are left out of training and evaluation.

# Covariates of the addresses in any pair.
con.execute(f"""
    CREATE TABLE F AS
    SELECT f.* FROM read_parquet('{ADDR_FEATURES}') f
    SEMI JOIN (SELECT a AS x FROM P UNION SELECT b FROM P) q ON f.addr = q.x
""")

# Fan-out of each first funder: how many addresses it funded first.
con.execute(f"""
    CREATE TABLE FAN AS
    SELECT first_funder AS ff, count(*) AS fan
    FROM read_parquet('{ADDR_FEATURES}')
    WHERE first_funder IN (SELECT DISTINCT first_funder FROM F)
    GROUP BY 1
""")
print("node covariates", con.execute("SELECT count(*) FROM F").fetchone()[0], flush=True)

# Counterparties, without the owner map's deposit addresses.
con.execute(f"""
    CREATE TABLE NB AS
    SELECT n.a, n.v FROM read_parquet('{NBRS}') n
    SEMI JOIN (SELECT a AS x FROM P UNION SELECT b FROM P) q ON n.a = q.x
    ANTI JOIN read_parquet('{MAP_FILE}') m ON m.addr = n.v
""")
con.execute("CREATE TABLE DEG AS SELECT a, count(*) AS deg FROM NB GROUP BY a")
con.execute("""
    CREATE TABLE OV AS
    SELECT p.id, count(*) AS ov
    FROM P p
    JOIN NB x ON x.a = p.a
    JOIN NB y ON y.a = p.b AND y.v = x.v
    GROUP BY p.id
""")

# Rule baseline: same owner in the deposit-address map.
con.execute(f"""
    CREATE TABLE RULE AS
    SELECT p.id, (coalesce(ma.owner, p.a) = coalesce(mb.owner, p.b))::INT AS rule
    FROM P p
    LEFT JOIN read_parquet('{MAP_FILE}') ma ON ma.addr = p.a
    LEFT JOIN read_parquet('{MAP_FILE}') mb ON mb.addr = p.b
""")

# Direct transfer between the two addresses.
con.execute("CREATE TABLE LINK AS SELECT DISTINCT p.id FROM P p JOIN NB x ON x.a = p.a AND x.v = p.b")


def profile(side, prefix, n_bins, width=0):
    """SQL list of one side's hour or weekday counts, e.g. [coalesce(fa.h00, 0), ...]."""
    cells = ",".join(f"coalesce({side}.{prefix}{i:0{width}d}, 0)" for i in range(n_bins))
    return f"[{cells}]::DOUBLE[]"


HA, HB = profile("fa", "h", 24, 2), profile("fb", "h", 24, 2)
WA, WB = profile("fa", "w", 7), profile("fb", "w", 7)
BOTH   = "fa.addr IS NOT NULL AND fb.addr IS NOT NULL"

T = con.execute(f"""
    SELECT p.id, p.a, p.b, p.y, p.kind, p.grp, r.rule,
        {BOTH} AS ok,

        -- age
        abs(epoch(fa.first_ts) - epoch(fb.first_ts)) / 86400 AS d_first,
        abs(epoch(fa.last_ts) - epoch(fb.last_ts)) / 86400 AS d_last,
        greatest(0, epoch(least(fa.last_ts, fb.last_ts)) - epoch(greatest(fa.first_ts, fb.first_ts)))
          / greatest(1, epoch(greatest(fa.last_ts, fb.last_ts)) - epoch(least(fa.first_ts, fb.first_ts)))
          AS life_overlap,

        -- frequency
        abs(ln(1 + fa.days_active) - ln(1 + fb.days_active)) AS d_ldays,
        abs(fa.months_active - fb.months_active) AS d_months,
        abs(fa.activity_rate - fb.activity_rate) AS d_rate,
        ln(1 + least(fa.days_active, fb.days_active)) AS min_ldays,

        -- size
        ln(1 + fa.sent) + ln(1 + fb.sent) AS s_lsent,
        abs(ln(1 + fa.sent) - ln(1 + fb.sent)) AS d_lsent,
        ln(1 + fa.recv) + ln(1 + fb.recv) AS s_lrecv,
        abs(ln(1 + fa.recv) - ln(1 + fb.recv)) AS d_lrecv,
        abs(ln(1 + fa.n_out) - ln(1 + fb.n_out)) AS d_lnout,
        abs(ln(1 + fa.n_in) - ln(1 + fb.n_in)) AS d_lnin,

        -- timing (the JS distance and peak gap are computed below in numpy)
        CASE WHEN {BOTH} THEN list_cosine_similarity({HA}, {HB}) END AS hour_cos,
        CASE WHEN {BOTH} THEN list_cosine_similarity({WA}, {WB}) END AS wday_cos,
        {HA} AS ha,
        {HB} AS hb,

        -- first funder
        (fa.first_funder = fb.first_funder)::INT AS same_funder,
        ((fa.first_funder = p.b) OR (fb.first_funder = p.a))::INT AS funded_other,
        ln(1 + least(coalesce(na.fan, 0), coalesce(nb_.fan, 0))) AS fan_min,
        ln(1 + greatest(coalesce(na.fan, 0), coalesce(nb_.fan, 0))) AS fan_max,
        abs(epoch(fa.first_funded_ts) - epoch(fb.first_funded_ts)) / 3600 AS d_fund_h,

        -- forwarding
        fa.days_fwd / greatest(fa.days_active, 1) AS fwd_a,
        fb.days_fwd / greatest(fb.days_active, 1) AS fwd_b,

        -- neighbours
        coalesce(o.ov, 0) AS nb_overlap,
        coalesce(o.ov, 0)
          / greatest(coalesce(da.deg, 0) + coalesce(db.deg, 0) - coalesce(o.ov, 0), 1) AS nb_jaccard,
        ln(1 + least(coalesce(da.deg, 0), coalesce(db.deg, 0))) AS nb_degmin,
        (l.id IS NOT NULL)::INT AS direct_link

    FROM P p
    LEFT JOIN F fa ON fa.addr = p.a
    LEFT JOIN F fb ON fb.addr = p.b
    LEFT JOIN FAN na ON na.ff = fa.first_funder
    LEFT JOIN FAN nb_ ON nb_.ff = fb.first_funder
    LEFT JOIN OV o ON o.id = p.id
    LEFT JOIN DEG da ON da.a = p.a
    LEFT JOIN DEG db ON db.a = p.b
    LEFT JOIN LINK l ON l.id = p.id
    LEFT JOIN RULE r ON r.id = p.id
    ORDER BY p.id
""").fetch_arrow_table()


def col(k):
    """Return column k of the pair table as a numpy array."""
    return np.asarray(T.column(k).to_numpy(zero_copy_only=False))


# Hour profiles: Jensen-Shannon distance and circular peak-hour gap.
ha  = np.array(T.column("ha").to_pylist(), float)
hb  = np.array(T.column("hb").to_pylist(), float)
pa_ = ha / np.maximum(ha.sum(1, keepdims=True), 1e-12)
pb_ = hb / np.maximum(hb.sum(1, keepdims=True), 1e-12)
m_  = (pa_ + pb_) / 2


def kl(p, q):
    """Return the row-wise Kullback-Leibler divergence of p from q, with 0 log 0 = 0."""
    return np.where(p > 0, p * np.log(np.where(p > 0, p, 1) / np.where(q > 0, q, 1)), 0).sum(1)


js = np.sqrt(np.clip((kl(pa_, m_) + kl(pb_, m_)) / 2, 0, None))
pk = np.abs(ha.argmax(1) - hb.argmax(1))
pk = np.minimum(pk, 24 - pk)

# Forwarding shares, larger and smaller side.
fa_, fb_ = col("fwd_a").astype(float), col("fwd_b").astype(float)

computed = {"hour_js": js, "peak_gap": pk, "fwd_max": np.fmax(fa_, fb_), "fwd_min": np.fmin(fa_, fb_)}
X        = np.column_stack([computed[c] if c in computed else col(c).astype(float) for c in FEAT])

y    = col("y").astype(int)
kind = col("kind").astype(str)
grp  = col("grp").astype(str)
ok   = col("ok").astype(bool)
rule = col("rule").astype(int)

pq.write_table(pa.table({
    "a": T.column("a"),
    "b": T.column("b"),
    **{c: X[:, i] for i, c in enumerate(FEAT)},
    "y": y, "kind": kind, "grp": grp, "ok": ok, "rule": rule,
}), OUT_PAIRS)

LABELLED = ["pos", "hard", "easy"]
L        = np.isin(kind, LABELLED) & ok
print(f"labelled pairs with covariates {L.sum()} of {np.isin(kind, LABELLED).sum()}", flush=True)


# --- 4. Cross-validation, OFAC scores and the final model ---

def fit(Xs, ys):
    """Fit one CatBoost classifier on the features Xs and labels ys."""
    m = CatBoostClassifier(**CATBOOST, thread_count=THREADS)
    return m.fit(Xs, ys)


out = {}

for name, cols_ in (("all features", FEAT),):
    ix              = [FEAT.index(c) for c in cols_]
    Xl, yl, kl_, gl = X[L][:, ix], y[L], kind[L], grp[L]

    # Out-of-fold predictions, folds grouped by collector.
    pred = np.zeros(len(yl))
    for tr, te in GroupKFold(N_FOLDS).split(Xl, yl, gl):
        pred[te] = fit(Xl[tr], yl[tr]).predict_proba(Xl[te])[:, 1]

    hk = np.isin(kl_, ["pos", "hard"])
    r  = dict(
        auc      = roc_auc_score(yl, pred),
        ap       = average_precision_score(yl, pred),
        auc_hard = roc_auc_score(yl[hk], pred[hk]),
        auc_easy = roc_auc_score(yl[kl_ != "hard"], pred[kl_ != "hard"]),
    )

    # Model on all labelled pairs, scored on OFAC pairs.
    full            = fit(Xl, yl)
    Oi              = np.isin(kind, ["ofac_same", "ofac_cross"]) & ok
    po              = full.predict_proba(X[Oi][:, ix])[:, 1]
    same, cross     = y[Oi] == 1, y[Oi] == 0
    r["ofac_pairs"] = dict(
        same                 = int(same.sum()),
        cross                = int(cross.sum()),
        auc                  = roc_auc_score(y[Oi], po),
        mean_same            = float(po[same].mean()),
        mean_cross           = float(po[cross].mean()),
        share_same_above_05  = float((po[same] > 0.5).mean()),
        share_cross_above_05 = float((po[cross] > 0.5).mean()),
    )

    # Mean score per OFAC party, so the largest party does not dominate.
    gs, ys_ = grp[Oi], y[Oi]
    per = {e: float(po[(ys_ == 1) & (gs == e)].mean()) for e in set(gs[ys_ == 1])}
    r["ofac_per_party_mean_score"] = per

    imp             = full.get_feature_importance()
    r["importance"] = dict(sorted(zip(cols_, map(float, imp)), key=lambda t: -t[1]))
    out[name]       = r

    if name == "all features":
        full.save_model(str(OUT_MODEL))

    summary = {k: (round(v, 3) if isinstance(v, float) else v)
               for k, v in r.items() if k not in ("importance", "ofac_per_party_mean_score")}
    print(name, json.dumps(summary), flush=True)
    print("  importance:", {k: round(v, 1) for k, v in list(r["importance"].items())[:10]}, flush=True)
    print("  OFAC per party:", {k: round(v, 2) for k, v in sorted(per.items())}, flush=True)


# --- 5. Baseline: the deposit-address rule on the same pairs ---

# The rule is binary, so its AUC = (TPR + TNR) / 2.
Oi          = np.isin(kind, ["ofac_same", "ofac_cross"]) & ok
yl, kl_, rl = y[L], kind[L], rule[L]
hk          = np.isin(kl_, ["pos", "hard"])

r                           = dict(
    auc      = roc_auc_score(yl, rl),
    auc_hard = roc_auc_score(yl[hk], rl[hk]),
    auc_easy = roc_auc_score(yl[kl_ != "hard"], rl[kl_ != "hard"]),
    tpr      = float(rl[yl == 1].mean()),
    fpr      = float(rl[yl == 0].mean()),
    ofac_pairs=dict(
        auc = roc_auc_score(y[Oi], rule[Oi]),
        tpr = float(rule[Oi][y[Oi] == 1].mean()),
        fpr = float(rule[Oi][y[Oi] == 0].mean()),
    ),
)
out["deposit-address rule"] = r
print("deposit-address rule",
      json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)

# Base rates of the simple signals, by pair kind.
for c in ("same_funder", "funded_other", "direct_link"):
    i = FEAT.index(c)
    print(c, {k: round(float(X[(kind == k) & ok, i].mean()), 3)
              for k in ("pos", "hard", "easy", "ofac_same", "ofac_cross")})

json.dump(out, open(OUT_CV, "w"), indent=1)
