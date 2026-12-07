"""Retrain the same-owner classifier on the pair features computed in C++ and validate it on OFAC.

Inputs:  cpp/train_feats.bin (03_classifier_features_cpp.sh) and ownermodel/pairs_features.parquet
         (02_classifier_labels.py), under the data root
Outputs: cpp/model.cbm, cpp/cv_cpp.json, cpp/check_raw.txt and the C++ export cpp/model_export.cpp
         under $OUT_DIR, the export goes to $MODEL_EXPORT if set
Usage:   TOPO_OVERWRITE=1 python 04_classifier_train.py

cv_cpp.json holds the AUCs the paper quotes, including ofac_auc. Nothing is written into cpp_src/.
For a new model, copy the export to cpp_src/model_export.cpp and run 05_classifier_score_cluster_cpp.sh.
The stored model needs the stored train_feats.bin and pairs_features.parquet and 16 threads.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config


# --- Parameters ---

# Inputs.
TRAIN_FEATS = config.intermediate("cpp/train_feats.bin")
PAIRS       = config.intermediate("ownermodel/pairs_features.parquet")

# Outputs.
OUT_MODEL     = config.output("cpp/model.cbm")
OUT_CV        = config.output("cpp/cv_cpp.json")
OUT_CHECK     = config.output("cpp/check_raw.txt")
OUT_MODEL_CPP = Path(os.environ.get("MODEL_EXPORT") or config.output("cpp/model_export.cpp"))

# Model and cross-validation. CatBoost results depend on the thread count, so the default of 16
# is what reproduces the stored model. TRAIN_THREADS changes it for a new run.
N_FOLDS  = 5
CATBOOST = dict(iterations=600, depth=6, learning_rate=0.08, verbose=0, allow_writing_files=False,
                thread_count=int(os.environ.get("TRAIN_THREADS", "16")), random_seed=0)

# Thresholds for the score distribution of each labelled kind.
THRESHOLDS = (0.5, 0.8, 0.9, 0.95, 0.99)

# Rows saved for checking the C++ export.
N_CHECK = 5


# --- Data ---

# train_feats.bin is a 16-byte header (rows, columns as uint64) followed by float32 values,
# row-major. Column names are in train_feats.bin.names.
with open(TRAIN_FEATS, "rb") as fh:
    n, k = np.frombuffer(fh.read(16), np.uint64)
    X    = np.frombuffer(fh.read(), np.float32).reshape(int(n), int(k))

names = open(f"{TRAIN_FEATS}.names").read().split()

t    = pq.read_table(PAIRS, columns=["y", "kind", "grp", "rule"])
y    = t.column("y").to_numpy()
kind = np.array(t.column("kind").to_pylist())
grp  = np.array(t.column("grp").to_pylist())
rule = t.column("rule").to_numpy()

# A row whose first feature is NaN has no covariates and is left out.
ok = np.isfinite(X[:, 0])
L  = np.isin(kind, ["pos", "hard", "easy"]) & ok
Oi = np.isin(kind, ["ofac_same", "ofac_cross"]) & ok

print(f"pairs {len(y)}; labelled with covariates {L.sum()}; OFAC {Oi.sum()}")


# --- Cross-validation and the final model ---

def fit(Xs, ys):
    """Fit one CatBoost classifier on the features Xs and labels ys."""
    return CatBoostClassifier(**CATBOOST).fit(Xs, ys)


Xl, yl, kl, gl = X[L], y[L], kind[L], grp[L]

# Out-of-fold predictions, folds grouped by collector. Reports AUC overall, against customers of
# the same exchange (hard) and against other exchanges (easy).
pred = np.zeros(len(yl))
for tr, te in GroupKFold(N_FOLDS).split(Xl, yl, gl):
    pred[te] = fit(Xl[tr], yl[tr]).predict_proba(Xl[te])[:, 1]

hk = np.isin(kl, ["pos", "hard"])
ek = kl != "hard"

# Model on all labelled pairs, scored on OFAC pairs.
m  = fit(Xl, yl)
po = m.predict_proba(X[Oi])[:, 1]

# Metrics: the model, then the deposit-address rule on the same pairs (binary, so
# AUC = (TPR + TNR) / 2).
res = {
    "catboost": dict(
        auc             = roc_auc_score(yl, pred),
        auc_hard        = roc_auc_score(yl[hk], pred[hk]),
        auc_easy        = roc_auc_score(yl[ek], pred[ek]),
        ofac_auc        = roc_auc_score(y[Oi], po),
        ofac_mean_same  = float(po[y[Oi] == 1].mean()),
        ofac_mean_cross = float(po[y[Oi] == 0].mean()),
    ),
    "rule": dict(
        auc      = roc_auc_score(yl, rule[L]),
        auc_hard = roc_auc_score(yl[hk], rule[L][hk]),
        auc_easy = roc_auc_score(yl[ek], rule[L][ek]),
        ofac_auc = roc_auc_score(y[Oi], rule[Oi]),
    ),
}

res["importance"] = dict(sorted(zip(names, map(float, m.get_feature_importance())),
                                key=lambda t: -t[1]))

# Precision among candidates depends on the base rate, so report the score
# distribution of each labelled kind.
res["share_above"] = {kd: {str(th): float((pred[kl == kd] >= th).mean()) for th in THRESHOLDS}
                      for kd in ("pos", "hard", "easy")}

for k_, v in res.items():
    print(k_, json.dumps({a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()}))


# --- Save ---

json.dump(res, open(OUT_CV, "w"), indent=1)
m.save_model(str(OUT_MODEL))
m.save_model(str(OUT_MODEL_CPP), format="cpp")
np.savetxt(OUT_CHECK, m.predict(X[L][:N_CHECK], prediction_type="RawFormulaVal"))
