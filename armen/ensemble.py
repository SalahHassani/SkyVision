"""Greedy (Caruana) ensemble over saved OOF probabilities; writes submission.csv.

All candidates share the same grouped 5-fold OOF predictions, so the blend is chosen on held-out data.
usage: python ensemble.py [max_members]
"""
import json
import sys

import numpy as np
import pandas as pd

from common import FEATS, HERE, load_index, macro_f1

idx, classes = load_index()
tr = (idx.split == "train").values
y = idx.label.values[tr].astype(int)
hidden_ids = idx.image_id.values[~tr]

cands = {}
for f in sorted(FEATS.glob("f[rt]_*_oof.npy")):
    name = f.name[:-8]
    t = FEATS / f"{name}_test.npy"
    if t.exists():
        cands[name] = (np.load(f), np.load(t))
from pathlib import Path
for f in sorted(Path.home().joinpath("amaan", "blend_out").glob("*_oof.npy")):  # teammate predictions, same folds
    t = f.with_name(f.name[:-8] + "_test.npy")
    o = np.load(f)
    if t.exists() and o.shape == (len(y), 7):
        cands["amaan_" + f.name[:-8]] = (o, np.load(t))
scores = {k: macro_f1(y, v[0].argmax(1)) for k, v in cands.items()}
print("single models (grouped-CV OOF Macro-F1):")
for k in sorted(scores, key=scores.get, reverse=True):
    print(f"  {scores[k]:.4f}  {k}")

max_members = int(sys.argv[1]) if len(sys.argv) > 1 else 8
chosen, best = [], -1
P = 0
for _ in range(max_members):
    trial = {k: macro_f1(y, (P * len(chosen) + v[0]).argmax(1)) for k, v in cands.items()}
    k = max(trial, key=trial.get)
    if trial[k] <= best + 1e-4:
        break
    chosen.append(k)
    best = trial[k]
    P = np.mean([cands[c][0] for c in chosen], axis=0)
    print(f"+ {k:40s} -> ensemble OOF Macro-F1 {best:.4f} acc {(P.argmax(1) == y).mean():.4f}")

T = np.mean([cands[c][1] for c in chosen], axis=0)
sub = pd.DataFrame({"image_id": hidden_ids, "prediction": T.argmax(1).astype(int)})
assert len(sub) == 352 and sub.prediction.between(0, 6).all()
sub.to_csv(HERE / "submission.csv", index=False)
(HERE / "ensemble.json").write_text(json.dumps({"members": chosen, "oof_macro_f1": best,
                                                "single": scores}, indent=1))
np.save(FEATS / "ensemble_oof.npy", P)
np.save(FEATS / "ensemble_test.npy", T)
print("wrote submission.csv; predicted class counts:", np.bincount(sub.prediction, minlength=7).tolist())
