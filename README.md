# ☁️ SkyVision

### Cloud type classification from 180° all-sky camera images · TU Berlin ML Hackathon

> **One notebook · one shared split · four model ideas · Macro-F1 · explainable winner.**

---

## 1. What we're building

A classifier that predicts one of **7 cloud types** for each all-sky image.
We work **inside the official starter notebook** (`skyclass_starter.ipynb`): we keep its cells and **add our own cells step by step**.
Every teammate uses a copy of the same notebook, the same data on Google Drive, the same local split and the same metric,
then puts **their own model** into `predict_batch`. The best model on our shared holdout gets submitted.

Judges value **thought process, creative ideas, experimentation with models, transparency and explainable AI**,
so each part of the notebook also produces figures and notes we can show.

---

## 2. Facts (from the challenge slide + starter notebook)

| Item | Fact |
|---|---|
| Data | `skyclass-dataset.zip`: **1,733** images + `manifest.csv` (`image_id`, `path`, `split`, `label`) + `classes.json` |
| Images | **769 × 769 RGBA**, anonymous ids (`img_00003`) |
| Classes | **7**, ids 0–6 (names in `classes.json`) |
| Splits | `train` = labeled · `validation` + `test` = **352 hidden images** (no labels) · **official split grouped by observation day** |
| Metric | **Macro-F1**: `f1_score(y, p, labels=range(7), average="macro", zero_division=0)`. All classes count equally. |
| Submission | CSV `image_id,prediction` (int 0–6) for **all 352 hidden images** (validation + test together). Row order doesn't matter. |
| Submit | `submit()` cell in the notebook, or drag and drop on the website. **Every successful upload = 1 submission.** The response shows the validation Macro-F1. |
| Leaderboards | Validation (public) and test (final, after the close). **Both use the best Macro-F1 of our 10 most recent submissions, independently.** Ties → the earlier submission wins. |
| Pitch | The top 5 on the leaderboard pitch |
| Extra | **LightningChart challenge**: the notebook installs `lightningchart` (Python) and has an optional license-key field. Requirements to be clarified. |

**Open questions for the organizers:** (1) Are pretrained models / external data allowed? (2) May we use the unlabeled hidden images (e.g. pseudo-labels)? (3) Is there a total submission limit? (4) What exactly is the LightningChart challenge?

### What follows from the facts
- **Macro-F1:** a rare class counts as much as a big one. Watch per-class F1 and use class weighting.
- **The official split is by day, but we have no timestamps.** A random local split would put near-identical frames from the same day on both sides and inflate our local scores. → We **group near-duplicates** before splitting (cell P1.4).
- **The test leaderboard also takes the best of the last 10 submissions**, and we can't see test scores. → **Our final 10 submissions must all be strong models.**
- **~1,381 labeled images:** small data. Pretrained models (if allowed) and regularization matter more than big architectures.
- **RAM:** the starter loads every image at full size (~4 GB RGBA). Fine on Colab, but models should use a **resized copy** (cell P1.2).

---

## 3. Workflow

```mermaid
flowchart TD
    A["Starter cells 0-2<br/>Setup · download · load images"]
    B["Part 1 · Shared foundation (P1)<br/>Drive · resized cache · EDA · physics · near-duplicates · shared split · F1 · baseline"]

    subgraph M["Part 2 · One model per teammate (own notebook copy)"]
      direction LR
      M1["Model 1<br/>Fine-tuned CNN"]
      M2["Model 2<br/>Frozen pretrained features"]
      M3["Model 3<br/>Alternative architecture / ViT"]
      M4["Model 4 - optional<br/>Physics features + classical ML"]
    end

    C["Part 3 · Evaluate and explain<br/>Holdout Macro-F1 · per-class · confusion · XAI"]
    D["Part 4 · Select<br/>Rank · top three · best model"]
    E["Starter cells 4-5 + Part 5<br/>Submission CSV · submit · log · pitch visuals"]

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

```text
MyDrive/SkyVision/
├── data/skyclass-dataset.zip        ← official archive (already on our Drive)
└── shared/                          ← written by Part 1, read by everyone
    ├── cache_384.npy                ← resized images (manifest order)
    ├── local_split.csv              ← THE local split (fold 0 = holdout)
    ├── image_stats.csv              ← physics statistics per image
    ├── figures/                     ← EDA + result figures for the pitch
    ├── models/<name>/               ← each teammate's checkpoint, holdout predictions, notes
    ├── submissions/                 ← every uploaded CSV
    ├── submission_log.csv           ← time · model · holdout F1 · public F1
    └── experiment_log.csv           ← every run: who · model · change · why · holdout F1
```

**🔒 Never commit or share the team access code or the LightningChart key.**

---

## 5. The notebook, cell by cell

Legend: **[S]** = starter cell (keep) · **[+]** = cell we add · owner in brackets.

### Starter part (keep, with one change)
| Cell | What | Change |
|---|---|---|
| [S] 0 `%pip install …` | packages | add `scikit-learn` (+ `torch timm` for deep models) |
| [S] Config | URLs, `TEAM_PASSWORD`, `BATCH_SIZE` | fill in `TEAM_PASSWORD` locally only |
| **[+] D0 Drive** (P1) | mount Drive, work in a fast local folder, reuse the ZIP from Drive | see the snippet below |
| [S] 1 Download & load | reads `manifest.csv`, `classes.json`, builds `train` / `validation` / `test` / `hidden` | — |
| [S] 2 Load images | `image_cache` (full size RGBA) + class distribution + examples | — |

```python
# [+] D0 · put this BEFORE starter cell 1
from google.colab import drive; drive.mount("/content/drive")
import os, shutil
from pathlib import Path
DRIVE = Path("/content/drive/MyDrive/SkyVision"); SHARED = DRIVE / "shared"
for d in ("figures", "models", "submissions"): (SHARED / d).mkdir(parents=True, exist_ok=True)
os.makedirs("/content/work", exist_ok=True); os.chdir("/content/work")          # fast local disk
if not Path("skyclass-dataset.zip").exists():
    shutil.copy(DRIVE / "data" / "skyclass-dataset.zip", ".")                   # starter cell 1 then unzips it here
```

### Part 1: shared foundation (P1 runs it once, results go to Drive)
| Cell | What | Output |
|---|---|---|
| **[+] P1.1 Data overview** | counts per split and class, image size, `manifest` columns, missing files | short summary in chat |
| **[+] P1.2 Resized cache** | resize `image_cache` to 384 px (keep alpha) → `cache_384.npy` | teammates skip the 4 GB load |
| **[+] P1.3 Alpha + gallery** | what the alpha channel contains (sky mask?), 6 images per class on a dark background | `figures/alpha_check.png`, `figures/sky_gallery.png` |
| **[+] P1.4 Physics + shift** | red/blue ratio, brightness, saturation (sun), texture per class · train vs. hidden distributions | `image_stats.csv`, `figures/physics_per_class.png`, `figures/split_shift.png` |
| **[+] P1.5 Duplicates** | exact duplicates (hash) + near-duplicate groups (centred thumbnail similarity, capped group size) + most similar pairs shown | `figures/near_duplicates.png` |
| **[+] P1.6 Shared split** | `StratifiedGroupKFold` (5 folds) on class + near-duplicate group. Fold 0 = holdout. Every class on both sides. **Frozen.** | `local_split.csv` |
| **[+] P1.7 Shared evaluation** | `official_f1()`, `evaluate()` (Macro-F1, accuracy, per-class, confusion), `log_experiment()` | the same functions for everyone |
| **[+] P1.8 Baseline** | logistic regression on the P1.4 physics stats → holdout Macro-F1 → `predict_batch` → starter cells 4–5 → **first submission** | proves the format, gives a reference score |

### Part 2: one model per teammate (own copy of the notebook)
Each teammate runs **[S] 0–2 + [+] D0**, then **loads the shared files** instead of re-doing Part 1:

```python
# [+] M0 · every model notebook starts here
import numpy as np, pandas as pd
cache = np.load(SHARED / "cache_384.npy")                        # (1733, 384, 384, 4), manifest order
split = pd.read_csv(SHARED / "local_split.csv")                  # image_id, label, group, fold
split["image_index"] = split.image_id.map(dict(zip(manifest.image_id, manifest.image_index)))
tr, ho = split[split.fold != 0], split[split.fold == 0]          # the SAME holdout for everyone
```

| Cell | Model 1: fine-tuned CNN | Model 2: frozen features | Model 3: alternative / ViT | Model 4 *(opt.)*: physics + ML |
|---|---|---|---|---|
| **[+] M1 Prepare** | RGBA → RGB with alpha mask, normalize, augment (rotations/flips, light color) | same preprocessing, no augmentation | as Model 1 | load `image_stats.csv`, add ring/texture features |
| **[+] M2 Train** | fine-tune a pretrained CNN (e.g. ConvNeXt-T / EfficientNet / ResNet) · class weights · early stopping on holdout Macro-F1 | extract features once (e.g. DINOv2 / CNN), logistic regression on `tr` | a different pretrained family (e.g. ViT / Swin / another CNN) | gradient boosting on `tr` |
| **[+] M3 Evaluate** | `evaluate(ho)` → log | same | same | same |
| **[+] M4 Explain** | Grad-CAM on right/wrong cases | similar-skies (nearest neighbours) + feature map (UMAP/t-SNE) | attention maps | feature importance |
| **[+] M5 Save** | checkpoint + holdout predictions + notes → `shared/models/<name>/` | same | same | same |
| **[S] 3 `predict_batch`** | replace the dummy with the model's inference (must accept RGBA `(B,769,769,4)` and return class ids) | same | same | same |

*Architectures are examples, pending the answer on pretrained models.* **Rules for all models:** rotations and flips are fine (the sky has no "up") but test them, color changes stay small, no aggressive cropping, try a larger resolution only if holdout F1 improves, and check for sun/glare shortcuts.

### Part 3–5: compare, choose, submit (P1)
| Cell | What |
|---|---|
| **[+] C1 Compare** | read every `shared/models/*/` → selection table (holdout Macro-F1, accuracy, weakest class, time) + per-class chart |
| **[+] C2 Explain** | confusion matrix of the best model, most confident mistakes, uncertainty view |
| **[S] 4 Create submission** | `create_submission(predict_batch)` with the chosen model → `submission.csv` |
| **[S] 5 Submit** | `submit(...)` → **[+]** append to `submission_log.csv` + copy the CSV to `shared/submissions/` |
| **[+] V1 Pitch visuals** | gallery, physics per class, confusion matrix, Grad-CAM, (optional) LightningChart charts |

---

## 6. Creative ideas

**Committed:** C1, C2, C5, C8. **Bonus** if time allows. Each idea is kept only if it improves holdout Macro-F1 or explainability.

| # | Idea | Why |
|---|---|---|
| **C1** | Rotation-aware augmentation + test-time averaging over rotations | All-sky geometry. Often a free gain. |
| **C2** | Physics as evidence (red/blue ratio, brightness, texture per class) | Explains *why* classes differ |
| **C3** | Sun/glare analysis (saturated area) | Checks a likely shortcut |
| **C4** | Zenith-to-horizon ring statistics | Clouds look different overhead vs. at the horizon |
| **C5** | Feature-space sky map (UMAP/t-SNE) | Shows which cloud types look alike to the model |
| **C6** | Pseudo-labels on hidden images *(only if allowed)* | More training data |
| **C7** | "Similar skies" explanations | An intuitive reason for a prediction |
| **C8** | Uncertainty / confusion view | Shows genuinely ambiguous cases |
| **C9** | Class weighting for Macro-F1 | Every class counts equally |
| **C10** | LightningChart visuals *(if confirmed)* | Extra prize, reuses our data |

---

## 7. Rules that keep it fair and transparent

1. **One split** (`local_split.csv`, fold 0 = holdout), never changed after P1.6.
2. **One metric:** `official_f1()`. All other numbers are diagnostics.
3. **One change per run**, and every run goes into `experiment_log.csv` (who · model · change · **why** · holdout F1).
4. **Submit only real improvements.** Don't tune against the public score. **Keep the last 10 submissions strong.**
5. **Honest XAI:** heatmaps show where attention is, not "understanding".
6. **Keys stay private.**

---

## 8. Selection

| Rank | Model | Owner | Holdout Macro-F1 | Public val F1 | Accuracy | Weakest class | Notes |
|---|---|---|---:|---:|---:|---|---|
| 1 | | | | | | | **Final model** |
| 2 | | | | | | | Backup |
| 3 | | | | | | | Backup |
| 4 | | | | | | | |

Rank by **holdout Macro-F1** (the holdout is ~20%, so small gaps can be noise; prefer the stabler, simpler model).
The top three are kept as checkpoints. The best one is submitted, optionally retrained on all labeled data. **No ensembles** unless the team decides otherwise.

---

## 9. Team

| Person | 4 people | 3 people | 5 people |
|---|---|---|---|
| **P1** | D0, Part 1, comparison, submissions, logs | same + Model 2 | same |
| **P2** | Model 1 (fine-tuned CNN) + Grad-CAM | Model 1 (+ Model 3) | Model 1 |
| **P3** | Model 2 (frozen features) + feature map, similar skies | Model 4 (opt.), XAI, pitch | Model 2 |
| **P4** | Model 3 (alternative / ViT) + attention maps | — | Model 3 |
| **P5** | — | — | Model 4, XAI, pitch, LightningChart |

Whoever finishes first takes **Model 4** and the **pitch visuals**.

---

## 10. Order of work

1. **P1:** D0 + Part 1 → shared files on Drive → **baseline submission accepted**
2. **Everyone (in parallel):** set up their notebook copy with M0 while Part 1 runs, then train their model as soon as `local_split.csv` exists
3. **Each model:** quick sanity run → improve one change at a time → evaluate → explain → save
4. **P1:** compare (C1/C2) → submit the best model → keep the last 10 submissions strong
5. **All:** pitch visuals + story: what we tried, why the winner wins, where it fails

**Done when:** the best model is submitted and logged, the top three are saved, the figures are ready, and the experiment log tells the story.
