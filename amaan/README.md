# Amaan's SkyVision work

Cloud-type classification of all-sky images (7 classes, Macro-F1).
Approach: **frozen DINOv2 features + logistic regression**, scored on Armen's grouped 5-fold CV folds so the
numbers compare directly with [armen/](../armen/README.md).

## Files
| File | What it is |
|---|---|
| `Amaan.ipynb` | Data preparation and EDA: cleaning, fisheye mask, near-duplicate groups, local splits, figures |
| `Amaan_training_dinov2.ipynb` | Full training notebook: extracts DINOv2 ViT-S/B/L/g features at 224 and 448 px, CV search over settings, writes a submission |
| `quick.py` | Short script for a fast result on the already-extracted features (few settings, ensemble, submission) |
| `blend.py` | Refits the best DINOv2 settings on **Armen's folds**, saves OOF/hidden probabilities in his format, and tests a greedy blend with his saved models (read-only) |
| `results/blend_results.json`, `results/blend_run.txt` | Output of `blend.py` |
| `finetune_v2.py` | Round 2: fine-tunes timm backbones end-to-end on Armen's grouped 5-fold split |
| `blend_v2.py` | Blends the round-2 models with the team's saved models; greedy blend plus a nested (honest) CV check |
| `fixed_blends.py` | Scores fixed member lists (Armen's final 7, greedy 3, + new models) for comparison |
| `results/round2/` | Training logs and blend results of round 2 |
| `submissions/` | Submission CSVs and `submission_log.csv` (every leaderboard upload) |

Features, caches and probability files (`.npy`/`.npz`) are not in git (see `.gitignore`). On the Nebius server they
are in `~/amaan/outputs/features/` and `~/amaan/blend_out/`.

## Results (grouped 5-fold CV Macro-F1, Armen's folds)
Logistic regression trained on 8 dihedral views of the image, 8-view TTA, class-balanced, CLS + mean-patch tokens.

| Backbone | Resolution | CV Macro-F1 |
|---|---|---|
| DINOv2 ViT-B/14 | 448 | 0.916 |
| DINOv2 ViT-g/14 | 448 | 0.916 |
| DINOv2 ViT-g/14 | 224 | 0.913 |
| DINOv2 ViT-L/14 | 448 | 0.907 |
| **Greedy blend of the above** | | **0.921** |

Adding these to Armen's ensemble did not help: the greedy blend kept only Armen's 3 models
(`ft_cnxt_t448_ps + fr_dinov2_C0.3 + ft_dino_b448`, CV 0.9389). Fine-tuned models beat frozen features here.

## Round 2: fine-tuning (`finetune_v2.py`)
Same folds and recipe as `armen/finetune.py`, with these changes:
- **Augmentation (training only):** rotation by any angle (0-360 deg), mirror flip, +-7.5 % zoom, stronger brightness/contrast jitter (+-20 % instead of +-10 %)
- **Prediction:** average of 8 fixed views (4 x 90 deg rotations x mirror)
- **Pseudo-labels** (`ps2` model only): 266 confident hidden images labelled by the team's 7-model ensemble and added to training
- AdamW, low learning rate (2e-5 for CLIP), 12-18 epochs, grouped 5-fold CV; hidden predictions are the mean of the 5 fold models

| Model | Backbone | Res | Epochs | CV Macro-F1 / acc | Time |
|---|---|---|---|---|---|
| `clip_b16_224` | CLIP ViT-B/16 (OpenAI) | 224 | 15 | 0.9124 / 0.9261 | 3.4 min |
| `clip_l14_224` | CLIP ViT-L/14 (OpenAI) | 224 | 12 | 0.9235 / 0.9363 | 9.6 min |
| `clip_l14_224_s1` | CLIP ViT-L/14, second seed | 224 | 12 | 0.9194 / 0.9327 | 9.6 min |
| `clip_l14_224_avg` | average of the two CLIP-L seeds | 224 | | 0.9285 | |
| `cnxt_t448_ps2` | ConvNeXt-Tiny + pseudo-labels | 448 | 18 | 0.9271 / 0.9377 | 14.4 min |

Best earlier single model: `ft_cnxt_t448_ps` at 0.9286.

**Blending (`blend_v2.py`):** greedy forward selection over averaged OOF probabilities. To check for
optimism, the blend is also selected on 4 folds and scored on the 5th (nested CV).

| Candidates | Greedy CV | Nested CV | Members |
|---|---|---|---|
| Previous models only | 0.9389 | 0.9321 | ft_cnxt_t448_ps, fr_dinov2_C0.3, ft_dino_b448 |
| Previous + round 2 | **0.9410** | **0.9347** | ft_cnxt_t448_ps, fr_dinov2_C0.3, ft_amaan_clip_l14_224 |
| Round 2 only | 0.9314 | 0.9292 | clip_l14_224_avg, cnxt_t448_ps2 |

Swapping CLIP-L in for `ft_dino_b448` gives a small gain (70 instead of 75 OOF errors). It changes only 4 of the
352 hidden predictions compared with the uploaded 0.9580 file. Adding all new models to Armen's final 7 does not
help (0.9359 vs 0.9372); see `results/round2/fixed_blends.log`.

## Leaderboard uploads
| Server time | File | CV | Validation Macro-F1 |
|---|---|---|---|
| 2026-12-12 17:16 | `submissions/submission_blend_armen_amaan.csv` | 0.9389 | **0.9580** |

That file is identical to `armen/submission_v4b_greedy3_0.9389.csv` (0 of 352 predictions differ) and differs from
Armen's recommended `submission_v4_final_ens7_0.9372.csv` on 1 image.
