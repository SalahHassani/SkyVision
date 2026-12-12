"""Generate armen.ipynb from cell sources (keeps the notebook diff-friendly and reproducible)."""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# SkyVision — Armen's solution
**TU Berlin ML Hackathon · cloud-type classification from 180° all-sky images**

**Result:** 7-model ensemble, **0.937 Macro-F1** in grouped 5-fold cross-validation over all 1,381 labelled images.

**Approach**
1. *Shared foundation:* fisheye mask, 384/512 px caches, physics features, near-duplicate groups → grouped 5-fold CV.
2. *Frozen pretrained embeddings* (EfficientNet, ConvNeXt, DINOv2 S/B/L, EVA02) + logistic regression, trained on 4 rotations with rotation TTA.
3. *Fine-tuned networks* (ConvNeXt T/S/B, DINOv2, EfficientNet, EVA02) with any-angle rotation augmentation, 224–448 px, 8-view dihedral TTA.
4. *Pseudo-labelling:* confident hidden-image predictions added as extra training data.
5. *Ensemble:* average of the strongest, most diverse members; `predict_batch` runs the full ensemble on raw RGBA images.

Heavy steps were run on a GPU with the scripts in this folder (`prep_cache.py`, `make_physics.py`, `extract_features.py`,
`frozen_eval.py`, `finetune.py`, `ensemble.py`); this notebook loads their saved out-of-fold (OOF) predictions and
checkpoints, analyses them, and produces the submission.
""")

code("""
# Configuration — keep the team code private (enter it locally only, never commit it).
APP_URL = "https://tu-berlin-ml-hackathon.vercel.app"
TEAM_PASSWORD = ""
BATCH_SIZE = 32
""")

md("## 1. Data")
code("""
import json, subprocess, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from PIL import Image
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path.cwd()))
from common import *

if not (CACHE / "cache_384.npy").exists():
    subprocess.run([sys.executable, "prep_cache.py", "384"], check=True)
manifest = pd.read_csv(DATA / "manifest.csv")
manifest["image_index"] = np.arange(len(manifest))
classes = json.loads((DATA / "classes.json").read_text())
train = manifest[manifest.split == "train"].reset_index(drop=True)
hidden = manifest[manifest.split.isin(["validation", "test"])].reset_index(drop=True)
X384 = np.load(CACHE / "cache_384.npy", mmap_mode="r")
print(manifest.split.value_counts().to_dict(), "| cache", X384.shape)
""")

md("## 2. Exploration")
code("""
counts = train.label.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.bar(range(7), counts.values, color="#4C78A8")
ax.set_xticks(range(7), [f"{i}: {c}" for i, c in enumerate(classes)], rotation=25, ha="right")
for i, v in enumerate(counts.values): ax.text(i, v + 5, v, ha="center")
ax.set_title("Training images per class (imbalanced: Macro-F1 weighs every class equally)"); plt.tight_layout(); plt.show()

rgba = np.array(Image.open(DATA / manifest.path[0]))
print("alpha values:", np.unique(rgba[..., 3]), "| coverage", (rgba[..., 3] > 0).mean().round(4),
      "(= π/4 → alpha is just the circular fisheye mask, identical for every image)")
""")
code("""
rng = np.random.default_rng(0)
fig, axes = plt.subplots(7, 6, figsize=(12, 14.5))
for c in range(7):
    ids = rng.choice(train.index[train.label == c], 6, replace=False)
    for ax, i in zip(axes[c], ids):
        ax.imshow(X384[train.image_index[i]]); ax.axis("off")
    axes[c, 0].set_title(classes[c], loc="left", fontsize=10)
plt.suptitle("Sky gallery — six random training images per class"); plt.tight_layout(); plt.show()
""")

md("""
### Physics features
Per image: brightness, red/blue ratio (clouds scatter all wavelengths → higher R/B than blue sky), saturation, gradient
texture, each summarised by mean/std/quantiles; the same for three concentric rings (zenith → horizon); glare fraction;
a classic R/B cloud-fraction threshold and an R/B histogram.
""")
code("""
if not (FEATS / "physics.csv").exists():
    subprocess.run([sys.executable, "make_physics.py"], check=True)
phys = pd.read_csv(FEATS / "physics.csv")
pt = phys.iloc[train.image_index.values].assign(label=train.label.values)
fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
for ax, col in zip(axes, ["rb_mean", "cloud_frac_rb", "grad_mean", "sat_frac"]):
    ax.boxplot([pt[col][pt.label == c] for c in range(7)], showfliers=False)
    ax.set_xticks(range(1, 8), range(7)); ax.set_title(col); ax.set_xlabel("class")
plt.suptitle("Selected physics features by class"); plt.tight_layout(); plt.show()
""")

md("""
## 3. Validation design
The official hidden split is grouped by observation day, but days are not given. Consecutive frames of one day are
near-identical, so a random split would leak. We link images whose mean-subtracted 32×32 thumbnails have cosine
similarity > 0.95 (union-find) and use `StratifiedGroupKFold(5)` on these groups. Every model below uses the same folds
and the official Macro-F1.
""")
code("""
groups = np.load(CACHE / "groups.npy")
y = train.label.values.astype(int)
g = groups[train.image_index.values]
folds = cv_folds(y, g)
sizes = pd.Series(g).value_counts()
print(f"{len(sizes)} groups in train | largest {sizes.max()} | singletons {(sizes == 1).sum()}")
print("holdout size per fold:", [len(b) for _, b in folds])
""")
md("""
## 4. Experiments (grouped 5-fold CV, official Macro-F1)
Every model produced out-of-fold probabilities on exactly the same folds, so all numbers are directly comparable
and can be blended. `fr_*` = frozen backbone + logistic regression, `ft_*` = fine-tuned network.
""")
code("""
def oof(name): return np.load(FEATS / f"{name}_oof.npy")
rows = []
for f in sorted(FEATS.glob("f[rt]_*_oof.npy")):
    n = f.name[:-8]; p = np.load(f).argmax(1)
    rows.append(dict(model=n, kind="fine-tuned" if n.startswith("ft_") else "frozen + logreg",
                     macro_f1=macro_f1(y, p), accuracy=(p == y).mean()))
results = pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)
results.head(25).style.format({"macro_f1": "{:.4f}", "accuracy": "{:.4f}"})
""")
code("""
# What mattered: (a) rotation augmentation/TTA for frozen features, (b) input resolution for fine-tuning.
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
Xc = np.load(FEATS / "convnext_tiny_224_r0.npy")[train.image_index.values]
p1 = np.zeros(len(y), int)
for a, b in folds:
    p1[b] = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced")).fit(Xc[a], y[a]).predict(Xc[b])
rot = {"1 view": macro_f1(y, p1), "4 rotations + TTA": macro_f1(y, oof("fr_convnext_C0.05").argmax(1))}
res = {"ConvNeXt-T": {224: "ft_cnxt_t224", 288: "ft_cnxt_t288", 448: "ft_cnxt_t448"}, "DINOv2-B": {224: "ft_dino_b224", 448: "ft_dino_b448"}}

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
axes[0].bar(list(rot), list(rot.values()), color=["#9ecae1", "#3182bd"])
for i, v in enumerate(rot.values()): axes[0].text(i, v + 0.002, f"{v:.3f}", ha="center")
axes[0].set_ylim(0.8, 0.95); axes[0].set_title("Frozen ConvNeXt-T: rotation augmentation"); axes[0].set_ylabel("Macro-F1")
for name, d in res.items():
    s = [macro_f1(y, oof(t).argmax(1)) for t in d.values()]
    axes[1].plot(list(d), s, "o-", label=name)
axes[1].set_xticks([224, 288, 448]); axes[1].set_xlabel("input resolution (px)"); axes[1].set_title("Fine-tuning: resolution")
axes[1].legend(); plt.tight_layout(); plt.show()
""")

md("""
## 5. Final ensemble
Greedy forward selection on OOF Macro-F1 found a 3-model blend at 0.939, but a blend picked that way over-fits the CV.
We submit a broader 7-model average of strong, diverse members (0.937); the two disagree on 1 of 352 hidden images.
Note: the pseudo-labelled member's OOF score is mildly optimistic (its pseudo-labels came from models that saw all training images).
""")
code("""
spec = json.loads((HERE / "final_ensemble.json").read_text())
members = spec["members"]
P_final = np.mean([oof(m) for m in members], axis=0)
p_final = P_final.argmax(1)
display(pd.DataFrame({"member": members, "macro_f1": [macro_f1(y, oof(m).argmax(1)) for m in members]}).style.format({"macro_f1": "{:.4f}"}))
print(f"ENSEMBLE: Macro-F1 {macro_f1(y, p_final):.4f} | accuracy {(p_final == y).mean():.4f}")
""")
md("## 6. Evaluation and explainability of the final ensemble")
code("""
from sklearn.metrics import confusion_matrix, classification_report
print(classification_report(y, p_final, target_names=classes, digits=3))
cm = confusion_matrix(y, p_final, labels=range(7), normalize="true")
fig, ax = plt.subplots(figsize=(7.5, 6.5))
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
for i in range(7):
    for j in range(7):
        ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", color="white" if cm[i, j] > .5 else "black", fontsize=8)
ax.set_xticks(range(7), range(7)); ax.set_yticks(range(7), [f"{i}: {c}" for i, c in enumerate(classes)])
ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title("Out-of-fold confusion matrix (row-normalised)")
plt.colorbar(im); plt.tight_layout(); plt.show()
""")
code("""
# Most confident mistakes
conf = P_final.max(1)
wrong = np.where(p_final != y)[0]
worst = wrong[np.argsort(-conf[wrong])][:12]
fig, axes = plt.subplots(2, 6, figsize=(15, 5.8))
for ax, i in zip(axes.ravel(), worst):
    ax.imshow(X384[train.image_index[i]]); ax.axis("off")
    ax.set_title(f"true {y[i]} → pred {p_final[i]}\\np={conf[i]:.2f}", fontsize=9)
plt.suptitle("Most confident out-of-fold mistakes"); plt.tight_layout(); plt.show()
""")
code("""
# Which physics features matter? Logistic regression on physics only (standardised coefficients).
clf_phys = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, class_weight="balanced")).fit(phys.values[train.image_index.values], y)
coef = pd.DataFrame(clf_phys[-1].coef_.T, index=phys.columns, columns=range(7))
top = coef.abs().max(1).sort_values(ascending=False).index[:15]
fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(coef.loc[top], cmap="RdBu_r", vmin=-coef.loc[top].abs().max().max(), vmax=coef.loc[top].abs().max().max())
ax.set_yticks(range(len(top)), top); ax.set_xticks(range(7), range(7)); ax.set_xlabel("class")
ax.set_title("Physics-only model: strongest standardised coefficients"); plt.colorbar(im); plt.tight_layout(); plt.show()
""")
code("""
# Similar-skies explanation: nearest training images in the embedding space for a few hidden images.
from sklearn.preprocessing import normalize
emb_name = "DINOv2-L"
E = normalize(np.load(FEATS / "vit_large_patch14_dinov2_224_r0.npy"))
Etr, Ehd = E[train.image_index.values], E[hidden.image_index.values]
qs = np.random.default_rng(1).choice(len(hidden), 4, replace=False)
fig, axes = plt.subplots(4, 5, figsize=(12, 10))
for r, q in enumerate(qs):
    nn = np.argsort(-(Etr @ Ehd[q]))[:4]
    axes[r, 0].imshow(X384[hidden.image_index[q]]); axes[r, 0].set_title("hidden query", fontsize=9)
    for k, j in enumerate(nn):
        axes[r, k + 1].imshow(X384[train.image_index[j]]); axes[r, k + 1].set_title(f"class {y[j]}", fontsize=9)
for ax in axes.ravel(): ax.axis("off")
plt.suptitle(f"Similar skies in {emb_name} embedding space"); plt.tight_layout(); plt.show()
""")

md("""
## 7. `predict_batch` — the full ensemble on raw images
Keeps the starter-notebook contract: RGBA batch `(B, 769, 769, 4)` in, class IDs out. Internally (`inference.py`):
mask + resize exactly like the caches → 5 fold checkpoints × 8 dihedral views for each fine-tuned member, 4-rotation
embeddings + logistic regression for each frozen member → average of member probabilities. Needs a GPU (~0.5 s/image on a 20 GB H100 slice).
""")
code("""
from inference import EnsemblePredictor
ensemble = EnsemblePredictor()

def predict_proba_batch(images):
    return ensemble.predict_proba(images)

def predict_batch(images):
    return ensemble.predict(images)

def iter_batches(frame, batch_size=BATCH_SIZE):
    for s in range(0, len(frame), batch_size):
        batch = frame.iloc[s:s + batch_size]
        yield np.stack([np.array(Image.open(DATA / p)) for p in batch.path]), batch

# Sanity check: the live pipeline must reproduce the saved ensemble predictions.
imgs, b = next(iter_batches(hidden.iloc[:16]))
saved = np.load(FEATS / "final_test.npy")[:16]
live = predict_proba_batch(imgs)
print("max |live - saved| probability difference:", np.abs(live - saved).max().round(4),
      "| same predicted class:", (live.argmax(1) == saved.argmax(1)).mean())
""")

md("## 8. Submission")
code("""
def create_submission(predictor=predict_batch, batch_size=BATCH_SIZE):
    records = []
    for images, batch in iter_batches(hidden, batch_size):
        preds = np.asarray(predictor(images))
        if preds.shape != (len(batch),):
            raise ValueError("predict_batch must return one class ID per input image")
        if not np.isin(preds, np.arange(len(classes))).all():
            raise ValueError("Predictions must be integers from 0 to 6")
        records.extend(zip(batch.image_id, preds.astype(int)))
    return pd.DataFrame(records, columns=["image_id", "prediction"])

submission = create_submission()
assert len(submission) == 352 and set(submission.image_id) == set(hidden.image_id)
submission.to_csv("submission.csv", index=False)
print("Created submission.csv:", len(submission), "rows")
print("predicted class distribution:", submission.prediction.value_counts().sort_index().to_dict())
ref = pd.read_csv("submission_v4_final_ens7_0.9372.csv") if Path("submission_v4_final_ens7_0.9372.csv").exists() else None
if ref is not None:
    m = submission.merge(ref, on="image_id", suffixes=("", "_ref"))
    print("agreement with submission_v4_final_ens7_0.9372.csv:", (m.prediction == m.prediction_ref).mean())
""")
code("""
import requests

def submit(frame, team_password=TEAM_PASSWORD):
    if not team_password:
        raise ValueError("Enter your team access code first.")
    response = requests.post(APP_URL.rstrip("/") + "/api/challenge",
                             json={"action": "submit", "password": team_password, "csv": frame.to_csv(index=False)},
                             timeout=60)
    result = response.json()
    if not response.ok:
        raise RuntimeError(result.get("error", "Submission failed"))
    print(f"Validation Macro-F1: {result['validation']:.2%}")
    return result

# Each call uses one submission. Uncomment to submit:
# result = submit(submission, TEAM_PASSWORD)
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
nbf.write(nb, "armen.ipynb")
print("wrote armen.ipynb with", len(cells), "cells")
