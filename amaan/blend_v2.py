"""Amaan: blend the new fine-tuned models (blend_out/ft_amaan_*) with everything the team already has.

All candidates are OOF probabilities on Armen's grouped 5-fold split, so they can be averaged and scored together.
Reports single-model CV, the greedy blend (same procedure as armen/ensemble.py), and a nested check:
the blend is selected on 4 folds and scored on the 5th, which removes the optimism of selecting on the scored data.
Writes outputs/submissions/submission_blend_v2.csv (NOT uploaded) and results/blend_v2_results.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

K = 7
HERE = Path(__file__).resolve().parent
A = Path.home() / "SkyVision/armen"                                  # read-only
mf = lambda y, p: f1_score(y, p, labels=range(K), average="macro", zero_division=0)

idx = pd.read_csv(A / "cache/index.csv")
tr = (idx.split == "train").values
y = idx.label.values[tr].astype(int)
groups = np.load(A / "cache/groups.npy")
groups = groups[tr] if len(groups) == len(idx) else groups
folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros(len(y)), y, groups))


def load(folder, pattern, prefix=""):
    out = {}
    for f in sorted(Path(folder).glob(pattern)):
        t = f.with_name(f.name[:-8] + "_test.npy")
        o = np.load(f)
        if t.exists() and o.shape == (len(y), K):
            out[prefix + f.name[:-8]] = (o.astype(np.float64), np.load(t).astype(np.float64))
    return out


old = load(A / "features", "f[rt]_*_oof.npy")                        # Armen's models
old.update(load(HERE / "blend_out", "fr_amaan_*_oof.npy"))           # Amaan's frozen DINOv2
new = load(HERE / "blend_out", "ft_amaan_*_oof.npy")                 # this round
seeds = [k for k in new if k.startswith("ft_amaan_clip_l14_224")]
if len(seeds) > 1:                                                   # seed average as one candidate
    new["ft_amaan_clip_l14_224_avg"] = tuple(np.mean([new[s][i] for s in seeds], 0) for i in (0, 1))
both = {**old, **new}

print("new single models (grouped-CV Macro-F1 / accuracy):")
for k in sorted(new, key=lambda k: -mf(y, new[k][0].argmax(1))):
    print(f"  {mf(y, new[k][0].argmax(1)):.4f} / {(new[k][0].argmax(1) == y).mean():.4f}  {k}")
best_old = max(old, key=lambda k: mf(y, old[k][0].argmax(1)))
print(f"best previous single: {mf(y, old[best_old][0].argmax(1)):.4f}  {best_old}")


def greedy(c, rows=slice(None), maxm=10):
    chosen, best, S = [], -1, 0
    for _ in range(maxm):
        trial = {k: mf(y[rows], (S + v[0][rows]).argmax(1)) for k, v in c.items()}
        k = max(trial, key=trial.get)
        if trial[k] <= best + 1e-4:
            break
        chosen.append(k)
        best = trial[k]
        S = S + c[k][0][rows]
    return chosen, best


def nested(c):
    """Select the blend on 4 folds, predict the 5th; return Macro-F1 over all out-of-selection predictions."""
    pred = np.zeros(len(y), int)
    for a, b in folds:
        ch, _ = greedy(c, a)
        pred[b] = np.mean([c[k][0][b] for k in ch], 0).argmax(1)
    return mf(y, pred), float((pred == y).mean())


res = {"single_new": {k: mf(y, v[0].argmax(1)) for k, v in new.items()}}
for name, c in [("previous models only", old), ("previous + new", both), ("new only", new)]:
    ch, s = greedy(c)
    n, nacc = nested(c)
    acc = (np.mean([c[k][0] for k in ch], 0).argmax(1) == y).mean()
    print(f"\n{name}: greedy CV {s:.4f} (acc {acc:.4f}) | nested CV {n:.4f} (acc {nacc:.4f})\n   members: {ch}")
    res[name] = {"greedy_cv": s, "nested_cv": n, "nested_acc": nacc, "members": ch}

ch, s = greedy(both)
P_oof = np.mean([both[k][0] for k in ch], 0)
T = np.mean([both[k][1] for k in ch], 0)
pred = P_oof.argmax(1)
print("\nper-class F1 of the new blend:", np.round(f1_score(y, pred, labels=range(K), average=None), 3).tolist())
print("errors:", int((pred != y).sum()), "of", len(y))
sub = pd.DataFrame({"image_id": idx.image_id.values[~tr], "prediction": T.argmax(1).astype(int)})
assert len(sub) == 352 and sub.prediction.between(0, 6).all() and sub.image_id.is_unique
SUB = HERE / "outputs/submissions"
SUB.mkdir(parents=True, exist_ok=True)
sub.to_csv(SUB / "submission_blend_v2.csv", index=False)
np.save(HERE / "blend_out/blend_v2_oof.npy", P_oof)
np.save(HERE / "blend_out/blend_v2_test.npy", T)
prev = SUB / "submission_blend_armen_amaan.csv"
if prev.exists():
    p = pd.read_csv(prev).set_index("image_id").prediction.reindex(sub.image_id).values
    res["differs_from_uploaded"] = int((p != sub.prediction.values).sum())
    print(f"hidden predictions that differ from the uploaded 0.9580 file: {res['differs_from_uploaded']} of 352")
print("predicted class counts:", np.bincount(sub.prediction, minlength=K).tolist())
(HERE / "results").mkdir(exist_ok=True)
(HERE / "results/blend_v2_results.json").write_text(json.dumps(res, indent=1))
