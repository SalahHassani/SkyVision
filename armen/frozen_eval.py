"""Frozen embeddings (+physics) -> logistic regression with rotation augmentation / TTA.

usage: python frozen_eval.py <name>[+<name>...] ...   e.g. convnext+physics dinov2l
For each config saves features/fr_<config>_C<C>_{oof,test}.npy and prints grouped-CV Macro-F1.
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import BACKBONES, CACHE, FEATS, N_CLASSES, cv_folds, load_index, macro_f1

warnings.filterwarnings("ignore")
ROTS = (0, 90, 180, 270)
CW = None if os.environ.get("NOCW") else "balanced"
SUFFIX = "_nocw" if CW is None else ""
CS = tuple(float(c) for c in os.environ.get("CS", "0.05,0.3").split(","))
idx, _ = load_index()
tr = (idx.split == "train").values
tr_idx, hd_idx = np.where(tr)[0], np.where(~tr)[0]
y = idx.label.values[tr].astype(int)
folds = cv_folds(y, np.load(CACHE / "groups.npy")[tr])
phys = pd.read_csv(FEATS / "physics.csv").values.astype(np.float32)


def matrix(names, rot):
    blocks = []
    for n in names:
        if n == "physics":
            blocks.append(phys)
        else:
            name, size = BACKBONES[n]
            blocks.append(np.load(FEATS / f"{name.split('.')[0]}_{size}_r{rot}.npy"))
    return np.hstack(blocks)


def fit_predict(Xr, a, b_sets, C):
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight=CW))
    clf.fit(np.vstack([X[a] for X in Xr]), np.tile(y_full[a], len(Xr)))
    return [np.mean([clf.predict_proba(X[bs]) for X in Xr], axis=0) for bs in b_sets]


y_full = np.full(len(idx), -1)
y_full[tr_idx] = y
for cfg in sys.argv[1:]:
    names = cfg.split("+")
    Xr = [matrix(names, r) for r in ROTS]
    for C in CS:
        jobs = [(tr_idx[a], [tr_idx[b]]) for a, b in folds] + [(tr_idx, [hd_idx])]
        res = Parallel(n_jobs=6)(delayed(fit_predict)(Xr, a, bs, C) for a, bs in jobs)
        oof = np.zeros((len(y), N_CLASSES))
        for (a, b), r in zip(folds, res[:-1]):
            oof[b] = r[0]
        test = res[-1][0]
        p = oof.argmax(1)
        print(f"{cfg + SUFFIX:35s} C={C:<5} macroF1={macro_f1(y, p):.4f} acc={(p == y).mean():.4f}", flush=True)
        np.save(FEATS / f"fr_{cfg}_C{C}{SUFFIX}_oof.npy", oof)
        np.save(FEATS / f"fr_{cfg}_C{C}{SUFFIX}_test.npy", test)
