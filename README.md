# ☁️ SkyVision

### Cloud type classification from 180° all-sky camera images · TU Berlin ML Hackathon

> **One shared foundation · independent model candidates · Macro-F1 · fair comparison · explainable winner.**

---

## 1. What we're building

A classifier that predicts one of **7 cloud types** for each all-sky image.

We work inside the official starter notebook, `skyclass_starter.ipynb`. We keep its existing cells and add our own cells step by step. Every teammate uses a copy of the same notebook, the same dataset on Google Drive, the same local split, and the same evaluation code. Each teammate implements a different model through the starter notebook's `predict_batch` interface.

We want a strong score and a result we can explain: what we tried, why the selected model performed best, where it fails, and what visual evidence supports our conclusions.

---

## 2. Challenge and dataset facts

### 2.1 Confirmed from the challenge presentation and starter notebook

| Item | Fact |
|---|---|
| **Team size** | 3–5 people. Fewer than 3 or more than 5 is not allowed. |
| **Website access** | Each team receives an access code. Keep it private. |
| **Dataset archive** | `skyclass-dataset.zip`: 1,733 images, `manifest.csv`, and `classes.json`. |
| **Manifest fields** | `image_id`, `path`, `split`, `label`. |
| **Image format** | 769 × 769 RGBA; anonymous IDs such as `img_00003`. |
| **Classes** | 7 classes, IDs 0–6; names are in `classes.json`. |
| **Official partitions** | `train` is labeled; `validation` + `test` contain 352 hidden images in total. The official partition is grouped by observation day. |
| **Metric** | Macro-F1: `f1_score(y, p, labels=range(7), average="macro", zero_division=0)`. All classes count equally. |
| **Submission** | CSV with columns `image_id,prediction`; predictions are integer class IDs 0–6. Include all 352 hidden images. Row order does not matter. |
| **Upload** | Use the notebook's `submit()` cell or upload the CSV on the website. Each successful upload counts as one submission. The response shows validation Macro-F1. |
| **Leaderboards** | Public validation leaderboard and final private test leaderboard. Each independently uses the best Macro-F1 from the team's 10 most recent submissions. Ties go to the earlier submission. |
| **Pitch** | The top 5 teams on the leaderboard are asked to pitch. |
| **Judging priorities** | Thought process, creative ideas, model experimentation, transparency, and explainable AI. |
| **Additional challenge** | A LightningChart challenge is mentioned; its exact requirements need confirmation. |

### 2.2 Questions to confirm

- Are pretrained models and external datasets allowed?
- May unlabeled validation/test images be used for unsupervised methods or pseudo-labeling?
- Is there a total submission limit in addition to the rolling 10-submission scoring rule?
- What exactly is required for the LightningChart challenge?

### 2.3 Implications for our workflow

- **Macro-F1:** every class contributes equally, regardless of its number of examples. Monitor per-class F1. Consider class weighting or balanced sampling only when local validation supports it.
- **Small labeled dataset:** the manifest implies 1,381 labeled training images and 352 hidden validation/test images. Pretrained features may be valuable if their use is permitted.
- **Local holdout:** the official hidden validation/test images have no labels. We need a separate labeled holdout made from the training partition for model development.
- **Avoid leakage:** a random local split may put near-identical frames in both training and holdout. Group exact and near-duplicate images before splitting. Use day/session metadata too if available.
- **Submission window:** the rolling best-of-10 rule makes submission discipline important. Keep a log and avoid uploading untested variations.
- **Image memory:** loading all 1,733 images at full 769 × 769 RGBA resolution can use several gigabytes of RAM. Create a resized cache for model development, while preserving compatibility with the starter notebook's prediction interface.

---

## 3. Workflow

```mermaid
flowchart TD
    A["Starter notebook · cells 0–2<br/>Setup · download · load manifest and images"]
    B["Part 1 · Shared foundation<br/>Drive · resized cache · EDA · image statistics · duplicate groups · local split · Macro-F1 · baseline"]

    subgraph M["Part 2 · Independent model candidates"]
      direction LR
      M1["P2<br/>Fine-tuned CNN"]
      M2["P3<br/>Frozen pretrained features"]
      M3["P4<br/>Alternative architecture / ViT"]
      M4["Optional<br/>Physical features + classical ML"]
    end

    C["Part 3 · Evaluate and explain<br/>Holdout Macro-F1 · per-class scores · errors · XAI"]
    D["Part 4 · Select<br/>Rank completed candidates · retain up to three · choose the best"]
    E["Part 5 · Predict and submit<br/>Starter notebook cells 4–5 · CSV · submission log · pitch visuals"]

    A --> B --> M
    M --> C --> D --> E

    classDef starter fill:#E2ECFC,stroke:#7297D1,color:#1C3458,stroke-width:1.5px
    classDef prep fill:#DDF4EC,stroke:#57A98B,color:#173D32,stroke-width:1.5px
    classDef models fill:#EEE7FC,stroke:#9A7ACB,color:#39275A,stroke-width:1.5px
    classDef optional fill:#F4F1EA,stroke:#B5AE9E,color:#4A4538,stroke-width:1.5px,stroke-dasharray:4 3
    classDef compare fill:#FFF0D9,stroke:#D6A34D,color:#5B3D12,stroke-width:1.5px
    class A,E starter
    class B,D prep
    class M1,M2,M3 models
    class M4 optional
    class C compare
```

---

## 4. Google Drive layout

Part 1 writes shared artifacts; each model owner reads them and writes only to their own model folder.

```text
MyDrive/SkyVision/
├── data/
│   └── skyclass-dataset.zip
└── shared/
    ├── cache_384.npy
    ├── local_split.csv
    ├── image_stats.csv
    ├── figures/
    ├── models/
    │   ├── cnn/
    │   ├── frozen_features/
    │   ├── alternative/
    │   └── physics_ml/
    ├── submissions/
    ├── submission_log.csv
    └── experiment_log.csv
```

**Security:** never commit or share the team access code or a LightningChart license key. Enter credentials locally in the notebook only.

---

## 5. Notebook plan, cell by cell

Legend: **[S]** = existing starter cell (keep) · **[+]** = cell we add.

### 5.1 Starter notebook cells

| Cell | Purpose | Action |
|---|---|---|
| **[S] 0 — Install/configure** | Install packages and set URLs, `TEAM_PASSWORD`, and `BATCH_SIZE`. | Keep. Add `scikit-learn`; add `torch`/`timm` only if needed and compatible. Enter the access code locally. |
| **[+] D0 — Google Drive** | Mount Drive and prepare shared folders. | Add before data loading. |
| **[S] 1 — Download/load** | Read `manifest.csv` and `classes.json`; build train, validation, test, and hidden partitions. | Keep. |
| **[S] 2 — Load images** | Load `image_cache` (full-size RGBA), class distribution, and examples. | Keep. Inspect memory use before creating copies. |
| **[S] 3 — `predict_batch`** | Model inference interface. | Each model owner replaces the dummy implementation in their own notebook copy. |
| **[S] 4 — Create submission** | Build the submission CSV. | Keep and verify its schema. |
| **[S] 5 — Submit** | Upload predictions and receive the validation score. | Keep; log every successful upload. |

### 5.2 Drive setup cell

```python
from google.colab import drive
drive.mount("/content/drive")

import os
import shutil
from pathlib import Path

DRIVE = Path("/content/drive/MyDrive/SkyVision")
SHARED = DRIVE / "shared"

for folder in ("figures", "models", "submissions"):
    (SHARED / folder).mkdir(parents=True, exist_ok=True)

WORK = Path("/content/work")
WORK.mkdir(parents=True, exist_ok=True)
os.chdir(WORK)

archive = DRIVE / "data" / "skyclass-dataset.zip"
if not Path("skyclass-dataset.zip").exists():
    shutil.copy2(archive, WORK / "skyclass-dataset.zip")
```

### 5.3 Part 1 — Shared foundation

P1 coordinates this once. The outputs are saved to Drive and reused by everyone.

| Cell | Task | Output |
|---|---|---|
| **P1.1 — Data overview** | Counts by official partition and class; manifest columns; image dimensions; missing/corrupt files. | Summary |
| **P1.2 — Resized cache** | Create a 384 × 384 RGBA cache in manifest order. Record image-ID-to-index mapping. | `cache_384.npy` and cache metadata |
| **P1.3 — Alpha and gallery** | Inspect what the alpha channel represents; display six examples per class against a dark background. | `alpha_check.png`, `sky_gallery.png` |
| **P1.4 — Image statistics** | Calculate red/blue ratio, brightness, saturation, and selected texture statistics; compare labeled training and hidden-image distributions. | `image_stats.csv`, physics and shift figures |
| **P1.5 — Duplicate analysis** | Find exact duplicates using hashes; inspect near-duplicate candidates using centered thumbnails or image similarity. Review representative pairs. | Duplicate-group manifest and figure |
| **P1.6 — Local split** | Create one reproducible labeled train/holdout split, keeping duplicate groups together and preserving class representation as far as possible. | `local_split.csv` |
| **P1.7 — Shared evaluation** | Implement the exact official Macro-F1, accuracy, per-class metrics, confusion matrix, and experiment logging. | Reusable evaluation functions |
| **P1.8 — Baseline** | Train a simple classifier on P1.4 image statistics; evaluate on the local holdout and verify the `predict_batch`/submission path. | Baseline score, predictions, and first verified submission if ready |

**Local split rule:** the official hidden validation/test partitions remain untouched and unlabeled. The local holdout is carved only from labeled training data. Group exact and near-duplicate images so that a group cannot cross the local train/holdout boundary. Freeze and publish the split before comparing models. Do not claim that a near-duplicate split reproduces the official day-based split when timestamps are unavailable.

Use a group-aware stratified method only if duplicate groups and class counts make it feasible. Check that every class has enough independent groups to appear in both local training and holdout. If not, document the limitation and choose a defensible split rather than forcing an invalid one.

### 5.4 Part 2 — One model per teammate

Each teammate makes their own copy of the starter notebook, loads the shared artifacts, and implements their model. No one recreates the shared split or evaluation code.

Example shared-artifact loading pattern (adapt manifest column names to the starter notebook):

```python
import numpy as np
import pandas as pd

cache = np.load(SHARED / "cache_384.npy", mmap_mode="r")
split = pd.read_csv(SHARED / "local_split.csv")

# Join stable image IDs to cache indices using the mapping
# saved by Part 1. Do not assume row order without checking it.
```

| Model | Owner | Training approach | Explanation output |
|---|---|---|---|
| **1 — Fine-tuned CNN** | P2 | Fine-tune a permitted pretrained CNN (e.g. ConvNeXt-T, EfficientNet, or ResNet). Use early stopping; consider class weights. | Grad-CAM on correct and incorrect examples. |
| **2 — Frozen features** | P3 | Extract permitted pretrained features once (e.g. DINOv2 or CNN features); fit logistic regression or another classifier on local training data. | Similar training images and feature-space map (UMAP/t-SNE). |
| **3 — Alternative / ViT** | P4 | Test a genuinely different permitted pretrained family (e.g. ViT, Swin, or another CNN family). | Attention visualizations, interpreted cautiously. |
| **4 — Physics + classical ML (optional)** | Whoever has capacity | Use `image_stats.csv`, optionally add ring/texture features, and train gradient boosting or another classical classifier. | Feature importance and physical-feature analysis. |

**Inference interface:** the starter notebook's `predict_batch` expects an RGBA batch shaped `(B, 769, 769, 4)` and returns class IDs. Each model implementation must preserve that external contract. It may resize or preprocess internally, or use a verified cache/index lookup where appropriate. Test the interface with a small batch before running the full hidden set.

**Model rules:** use only permitted pretrained weights and data; test rotation/flip augmentation rather than assuming it helps; keep color changes small; avoid aggressive crops; check for shortcuts such as sun/glare patterns.

### 5.5 Part 3–5 — Compare, choose, submit

| Cell/task | What happens |
|---|---|
| **C1 — Compare** | Read each model's saved results and build a ranking table: local holdout Macro-F1, accuracy, weakest class, inference time, and model size. |
| **C2 — Explain** | Produce the selected model's confusion matrix, representative confident mistakes, and appropriate XAI outputs. |
| **[S] 4 — Create submission** | Use the selected model through `predict_batch` to create the required CSV for all hidden image IDs. |
| **[S] 5 — Submit** | Upload the CSV. Append the result to `submission_log.csv` and copy the exact submitted file to `shared/submissions/`. |
| **V1 — Pitch visuals** | Prepare the image gallery, class statistics, confusion matrix, error examples, and useful XAI figures. Add LightningChart only if its requirements are confirmed. |

---

## 6. Creative experiments

Each idea is an experiment, not an assumed improvement. Keep it only if it improves local holdout Macro-F1 or provides useful, honest explainability.

| # | Idea | Why it may help |
|---|---|---|
| **C1** | Rotation-aware augmentation and optional test-time averaging | Uses all-sky geometry. Verify orientation invariance first. |
| **C2** | Physics as evidence: red/blue ratio, brightness, texture by class | Helps explain why classes differ. |
| **C3** | Sun/glare analysis using saturated-area statistics | Checks whether the sun creates a shortcut. |
| **C4** | Zenith-to-horizon ring statistics | Tests whether cloud appearance differs between the center and edge of the sky image. |
| **C5** | Feature-space sky map (UMAP/t-SNE) | Shows which cloud types have similar learned features. |
| **C6** | Pseudo-labeling hidden images | Only if organizers explicitly permit it; validate carefully. |
| **C7** | Similar-skies explanations | Shows the most similar labeled training examples for a prediction. |
| **C8** | Uncertainty/confusion view | Highlights ambiguous images and commonly confused classes. |
| **C9** | Class weighting or balanced sampling | May help Macro-F1 when classes are imbalanced; decide using local holdout results. |
| **C10** | LightningChart visualizations | Only if the separate challenge requirements are confirmed. |

---

## 7. Rules for fair and transparent experiments

1. **One frozen local split:** all model comparisons use the same `local_split.csv`.
2. **One official metric:** use the exact seven-class Macro-F1 implementation above. Other metrics are diagnostics.
3. **No leakage:** duplicate groups must not cross local train/holdout; fit learned preprocessing only on the local training partition.
4. **One main change per experiment:** log who ran it, model, change, reason, configuration, and holdout score.
5. **Comparable evaluation:** same holdout image IDs, class mapping, and scoring code for every model.
6. **Submission discipline:** submit considered candidates; do not tune repeatedly against public leaderboard feedback. Track the rolling last-10 window.
7. **Honest explainability:** heatmaps and attention maps show model responses, not proof of human-like understanding.
8. **Credential safety:** keep team access codes and license keys private.

### Training budget and priorities

- First, get a valid baseline and a working submission pipeline.
- Then complete a basic run for each core model that is feasible.
- Prioritize the fine-tuned CNN and frozen-feature classifier if compute or time becomes tight.
- Model 4 is optional; do not let it delay core models or final submission.
- Agree on a time/trial budget before tuning. Stop weak refinements early.
- Save the best checkpoint and a resumable latest checkpoint.

---

## 8. Model selection

| Rank | Model | Owner | Local holdout Macro-F1 | Public validation F1 | Accuracy | Weakest class | Inference time | Notes |
|---|---|---|---:|---:|---:|---|---:|---|
| 1 |  |  |  |  |  |  |  | **Final candidate** |
| 2 |  |  |  |  |  |  |  | Backup |
| 3 |  |  |  |  |  |  |  | Backup |
| 4 |  |  |  |  |  |  |  | Optional |

- Rank completed, valid candidates by **local holdout Macro-F1**.
- Treat small differences cautiously; prefer a simpler or more stable model when results are effectively tied.
- Keep up to three strongest eligible checkpoints. The highest-ranked model makes the final predictions.
- Public validation F1 is a secondary generalization check, not the main tuning target.
- Do not use the hidden test leaderboard to select hyperparameters.
- An optional full-training-data retrain must preserve the selected configuration and be completed and checked before replacing a verified submission.

---

## 9. Team responsibilities

| Person | 4-person team | 3-person team | 5-person team |
|---|---|---|---|
| **P1** | Coordinate Drive, Part 1, split, scorer, comparison, and submission log. | Same; may also own Model 2 if manageable. | Same. |
| **P2** | Model 1: fine-tuned CNN + Grad-CAM. | Model 1; Model 3 only if time allows. | Model 1. |
| **P3** | Model 2: frozen features + feature map/similar-skies. | Model 2 or Model 4, depending on skills and time. | Model 2. |
| **P4** | Model 3: alternative architecture/ViT + attention visualization. | Own data-quality/XAI/pitch tasks or support a model owner. | Model 3. |
| **P5** | — | — | Model 4 (optional), XAI, visualizations, pitch, and LightningChart if confirmed. |

Whoever finishes their core model first can take Model 4 or help with pitch visuals. P1 coordinates the shared foundation, but should publish stable shared artifacts early so the whole team is not blocked.

---

## 10. What every model must save

1. Model name and exact pretrained checkpoint used.
2. Training settings, hyperparameters, and random seed.
3. Preprocessing and augmentation settings.
4. Dataset version, class mapping, and local split ID.
5. Best model checkpoint.
6. Training history.
7. Local holdout Macro-F1, accuracy, and per-class metrics.
8. Holdout predictions keyed by image ID, in the shared order.
9. Predictions for official hidden images when generated.
10. XAI outputs where applicable (heatmaps, feature importance, or examples).
11. A short summary: what was tried, why, and what happened.

---

## 11. Final deliverables

- Shared starter notebook/code and Drive artifacts used by all teammates.
- Independent model implementations with reproducible checkpoints.
- One comparable local holdout evaluation for each completed model.
- Up to three strongest model checkpoints, with the selected model identified.
- A valid submission CSV containing all required hidden image IDs.
- Submission and experiment logs.
- Visuals: sky gallery, class distribution, training curves, confusion matrix, per-class results, and typical mistakes.
- Explainability evidence appropriate to the selected model.
- A concise account of the process, alternatives, why the winner wins, and known limitations.
- LightningChart output only if the organizers confirm the separate challenge requirements.

---

## Core principle

**One shared foundation · same local holdout · independent model candidates · official Macro-F1 · transparent experiments · explainable, best validated model wins.**
