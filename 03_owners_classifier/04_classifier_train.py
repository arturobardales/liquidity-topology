"""Retrain the same-owner classifier on the pair features computed in C++ and validate it on OFAC.

Inputs:  cpp/train_feats.bin (03_classifier_features_cpp.sh) and ownermodel/pairs_features.parquet
         (02_classifier_labels.py), under the data root
Outputs: cpp/cv_cpp.json with catboost.auc and catboost.ofac_auc, the AUCs the paper quotes,
         and the C++ export of the model, model/catboost_model.cpp, under $OUT_DIR
Usage:   TOPO_OVERWRITE=1 python 04_classifier_train.py

Nothing is written into the release. For a new model, copy the export to model/catboost_model.cpp
in the release and run 05_classifier_score_cluster_cpp.sh.
The stored model needs the stored train_feats.bin and pairs_features.parquet.
"""
import json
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
OUT_CV        = config.output("cpp/cv_cpp.json")
OUT_MODEL_CPP = config.output("model/catboost_model.cpp")

# Model and cross-validation. CatBoost results depend on the thread count, and 16 threads
# reproduce the stored model.
N_FOLDS  = 5
CATBOOST = dict(iterations=600, depth=6, learning_rate=0.08, verbose=0, allow_writing_files=False,
                thread_count=16, random_seed=0)


# --- Data ---

# train_feats.bin is a 16-byte header (rows, columns as uint64) followed by float32 values,
# row-major.
with open(TRAIN_FEATS, "rb") as fh:
    n, k = np.frombuffer(fh.read(16), np.uint64)
    X    = np.frombuffer(fh.read(), np.float32).reshape(int(n), int(k))

t    = pq.read_table(PAIRS, columns=["y", "kind", "grp"])
y    = t.column("y").to_numpy()
kind = np.array(t.column("kind").to_pylist())
grp  = np.array(t.column("grp").to_pylist())

# A row whose first feature is NaN has no covariates and is left out.
ok = np.isfinite(X[:, 0])
L  = np.isin(kind, ["pos", "hard", "easy"]) & ok
Oi = np.isin(kind, ["ofac_same", "ofac_cross"]) & ok

print(f"pairs {len(y)}; labelled with covariates {L.sum()}; OFAC {Oi.sum()}")


# --- Cross-validation and the final model ---

def fit(Xs, ys):
    """Fit one CatBoost classifier on the features Xs and labels ys."""
    return CatBoostClassifier(**CATBOOST).fit(Xs, ys)


Xl, yl, gl = X[L], y[L], grp[L]

# Out-of-fold predictions, folds grouped by collector.
pred = np.zeros(len(yl))
for tr, te in GroupKFold(N_FOLDS).split(Xl, yl, gl):
    pred[te] = fit(Xl[tr], yl[tr]).predict_proba(Xl[te])[:, 1]

# Model on all labelled pairs, scored on OFAC pairs.
m  = fit(Xl, yl)
po = m.predict_proba(X[Oi])[:, 1]

# AUC of the out-of-fold predictions and of the OFAC pairs.
res = {"catboost": dict(auc=roc_auc_score(yl, pred), ofac_auc=roc_auc_score(y[Oi], po))}
print(json.dumps(res))


# --- Save ---

json.dump(res, open(OUT_CV, "w"), indent=1)
m.save_model(str(OUT_MODEL_CPP), format="cpp")
