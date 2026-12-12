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

## Leaderboard uploads
| Server time | File | CV | Validation Macro-F1 |
|---|---|---|---|
| 2026-12-12 17:16 | `submissions/submission_blend_armen_amaan.csv` | 0.9389 | **0.9580** |

That file is identical to `armen/submission_v4b_greedy3_0.9389.csv` (0 of 352 predictions differ) and differs from
Armen's recommended `submission_v4_final_ens7_0.9372.csv` on 1 image.
