"""Is the hidden set 'near' train (like a random split) or 'far' (like a grouped split)? + random vs grouped CV."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from sklearn.preprocessing import normalize, StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from common import *
idx, _ = load_index(); tr = (idx.split == "train").values; y = idx.label.values[tr].astype(int)
g = np.load(CACHE / "groups.npy")[tr]
E = normalize(np.load(FEATS / "vit_large_patch14_dinov2_224_r0.npy"))
Et, Eh = E[tr], E[~tr]
S = Et @ Et.T; np.fill_diagonal(S, -1)
tt = S.max(1); ht = (Eh @ Et.T).max(1)
print("DINOv2-L cosine NN sim  train->train q25/50/75:", np.quantile(tt, [.25, .5, .75]).round(3),
      " hidden->train:", np.quantile(ht, [.25, .5, .75]).round(3))
for name, sp in [("val", "validation"), ("test", "test")]:
    m = (idx.split[~tr] == sp).values; print(f"  {name}->train median {np.median(ht[m]):.3f}")
nnl = y[S.argmax(1)]; print("1-NN label agreement train->train:", (nnl == y).mean().round(3))
# 1-NN same-label rate by similarity bin: how predictive is the nearest neighbour at the hidden-set similarity level?
for lo, hi in [(0, .8), (.8, .9), (.9, .95), (.95, 1.01)]:
    m = (tt >= lo) & (tt < hi); print(f"  sim [{lo},{hi}) n={m.sum():4d} same-label={(nnl==y)[m].mean():.3f}  | hidden in bin: {((ht>=lo)&(ht<hi)).sum()}")
X = np.load(FEATS / "vit_large_patch14_dinov2_224_r0.npy")[tr]
clf = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced"))
for nm, folds in [("random StratifiedKFold", list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))), ("grouped", cv_folds(y, g))]:
    p = np.zeros(len(y), int)
    for a, b in folds: p[b] = clf().fit(X[a], y[a]).predict(X[b])
    print(f"{nm:24s} DINOv2-L r0 logreg macroF1={macro_f1(y,p):.4f}")
