"""Grouped 5-fold CV for feature sets + classifiers. usage: python cv_eval.py physics effnet ..."""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from common import *

idx, classes = load_index(); tr = (idx.split == "train").values
y = idx.label.values[tr].astype(int); g = np.load(CACHE / "groups.npy")[tr]
folds = cv_folds(y, g)

def load(name):
    if name == "physics": return pd.read_csv(FEATS / "physics.csv").values
    return np.load(next(FEATS.glob(f"{name}*_r0.npy")))

def oof(model_fn, X):
    P = np.zeros((len(y), N_CLASSES))
    for a, b in folds:
        m = model_fn(); m.fit(X[a], y[a]); P[b] = m.predict_proba(X[b])
    return P

X = np.hstack([load(n) for n in sys.argv[1:]])[tr]
models = {
  "logreg_C0.1": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced")),
  "logreg_C1": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=3000, class_weight="balanced")),
}
if X.shape[1] < 200:
  models["hgb"] = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, class_weight="balanced", random_state=SEED)
for k, fn in models.items():
    P = oof(fn, X); p = P.argmax(1)
    print(f"{'+'.join(sys.argv[1:]):30s} {k:12s} macroF1={macro_f1(y,p):.4f} acc={(p==y).mean():.4f}", flush=True)
    np.save(FEATS / f"oof_{'+'.join(sys.argv[1:])}_{k}.npy", P)
