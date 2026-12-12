# Armen's SkyVision solution

Cloud-type classification of 180° all-sky images (7 classes, Macro-F1).
**Final: 7-model ensemble, 0.937 Macro-F1** in grouped 5-fold cross-validation over all 1,381 labelled images.
Which CSV to upload: see [SUBMISSIONS.md](SUBMISSIONS.md). Full walkthrough with figures: [armen.ipynb](armen.ipynb).

## Key findings
- **The alpha channel** is the same circular fisheye mask on every image. Black out the outside and drop alpha.
- **Validation:** `StratifiedGroupKFold(5)` with near-duplicate frames grouped (union-find on mean-subtracted
  32 px thumbnails, cosine > 0.95). Hidden images are no farther from train than train is from itself, and random and
  grouped CV scored the same, so local CV is a fair estimate. The public leaderboard uses only 175 images, with ~8 per
  rare class, so its score is noisy.
- **Rotation is free data.** Sky images have no orientation. Training on rotated copies and averaging predictions over
  rotations / 8 dihedral views gave +0.01 to +0.03.
- **Resolution matters for thin cirrus.** Fine-tuned ConvNeXt-T scored 0.907 / 0.913 / 0.918 at 224 / 288 / 448 px.
- **Fine-tuning beats frozen features.** Best frozen model (DINOv2-L + logreg): 0.917. Best fine-tuned (ConvNeXt-S 288):
  0.926. With pseudo-labels (ConvNeXt-T 448): 0.929.
- **Physics features** (red/blue ratio, brightness, texture, zenith→horizon rings) reach 0.71 alone. They help explain
  the classes but add nothing once deep features are present.
- **Main confusions:** Stratocumulus/Altostratus ↔ Stratus, and Clear ↔ Cirrus/Cirrostratus.

## Final ensemble (`final_ensemble.json`): unweighted mean of probabilities
| Member | Type | CV Macro-F1 |
|---|---|---|
| `ft_cnxt_t448_ps` | ConvNeXt-T fine-tuned, 448 px, + 149 pseudo-labelled hidden images | 0.929* |
| `ft_cnxt_s288` | ConvNeXt-S fine-tuned, 288 px | 0.926 |
| `ft_cnxt_b224` | ConvNeXt-B fine-tuned, 224 px | 0.920 |
| `ft_cnxt_t448` | ConvNeXt-T fine-tuned, 448 px | 0.918 |
| `ft_dino_b448` | DINOv2-B fine-tuned, 448 px | 0.915 |
| `fr_dinov2l_C0.05_nocw` | frozen DINOv2-L + logistic regression | 0.917 |
| `fr_eva02b_C0.05_nocw` | frozen EVA02-B + logistic regression | 0.910 |

\* Slightly optimistic: the pseudo-labels came from models that had seen all training images.

Fine-tune recipe (`finetune.py`): AdamW, lr 1e-4 (CNN) / 2e-5 (ViT), wd 0.05, cosine schedule with 5 % warm-up, label
smoothing 0.1, square-root-balanced class weights, bf16, 15–20 epochs, any-angle rotation + flip + mild
brightness/contrast jitter. Each model trains 5 fold models; hidden-image predictions average all 5.

## Files
| File | Purpose |
|---|---|
| `common.py` | Paths, CV folds, Macro-F1, physics features, frozen `Embedder`, preprocessing |
| `prep_cache.py`, `make_physics.py` | Masked, resized image caches (384/512 px); physics features + near-duplicate groups |
| `extract_features.py`, `run_extract_all.sh` | Frozen backbone embeddings at 4 rotations |
| `frozen_eval.py` | Frozen embeddings → logistic regression, OOF + hidden probabilities |
| `finetune.py`, `run_ft_queue*.sh` | Grouped 5-fold fine-tuning (optional pseudo-labels), OOF + hidden probabilities, checkpoints |
| `ensemble.py`, `run_final_steps.sh` | Greedy blend search; pseudo-label run; final 7-model average |
| `inference.py` | `EnsemblePredictor`: raw RGBA batch → final ensemble probabilities (powers `predict_batch`) |
| `build_notebook.py` → `armen.ipynb` | Generates the analysis/submission notebook |
| `cv_eval.py`, `diag_split.py` | Early CPU experiments; check that hidden images are not farther from train than train is from itself |

## Reproduce
Data goes in `../skyclass-dataset/` (not in git). Use a GPU with ≥ 20 GB; on the team's MIG GPU, set `CUDA_VISIBLE_DEVICES`.
```sh
uv venv -p 3.12 .venv && uv pip install -p .venv/bin/python -r requirements.txt
.venv/bin/python prep_cache.py 512      # 512 px cache for the 448 px models (384 px is built by the next script)
./run_extract_all.sh                    # caches, physics features, groups, frozen embeddings
.venv/bin/python frozen_eval.py convnext dinov2 dinov2b dinov2l eva02b convnext+physics   # frozen baselines
./run_ft_queue.sh A; ./run_ft_queue.sh B; ./run_ft_queue_c.sh; ./run_ft_queue_d.sh       # fine-tuning
./run_final_steps.sh                    # no-class-weight frozen models, pseudo-labels, final ensemble
.venv/bin/python build_notebook.py && .venv/bin/jupyter nbconvert --to notebook --execute --inplace armen.ipynb
```
Generated data, embeddings, OOF predictions and checkpoints (`cache/`, `features/`, `checkpoints/`) are not in git.
A complete copy lives in `~/SkyVision/armen` on the team GPU server. Teammates can blend with these predictions
(`features/*_oof.npy` / `*_test.npy`, same folds via `common.cv_folds`).
