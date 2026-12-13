# ☁️ SkyVision · Team 45

**Cloud-type classification from 180° all-sky camera images** · TU Berlin ML Hackathon, 12 December 2026

## 🏆 We won the hackathon!

After finishing 3rd on the leaderboard, we pitched to the judges and won the hackathon.

| Result | |
|---|---|
| 🏆 **Overall** | **Winner** |
| Final (private test) leaderboard | 3rd place · 92.09 % Macro-F1 |
| Public validation leaderboard | 95.80 % Macro-F1 |
| Best validation upload | 3-model ensemble, 0.939 grouped 5-fold CV Macro-F1 |

![Final leaderboard](top-3-btw.png)

Pitch: [SkyVision_Team45_pitch.pdf](SkyVision_Team45_pitch.pdf)

---

## The task

- **1,733 images** (769 × 769 RGBA fisheye skies): 1,381 labelled for training, 352 hidden (validation + test).
- **7 classes:** Clear sky · Cumulonimbus/Nimbostratus · Cumulus · Stratocumulus/Altostratus · Stratus · Cirrostratus/Cirrus · Altocumulus/Cirrocumulus.
- **Metric:** Macro-F1, so every class counts equally even though the classes are heavily imbalanced.
- **Difficulty:** the hidden images come from **other observation days** than the training images.

---

## What worked: key findings

1. **Look at the data first.** The alpha channel is the same circular fisheye mask on every image, so we black out the area outside the sky and drop alpha.
2. **Honest validation.** Neighbouring frames are near-duplicates. We grouped them (cosine similarity of thumbnails) and used **grouped 5-fold CV** over all 1,381 labelled images. A single random holdout looked great (0.94) but the leaderboard was much lower (0.88).
3. **A sky has no "up".** Training on random rotations at any angle plus flips, and averaging predictions over 8 views (4 rotations × mirror), gave **+0.01 to +0.03**.
4. **Pretrained models win by a mile.** ResNet-18 trained from scratch scored 0.62, while pretrained backbones scored above 0.90.
5. **Resolution matters for thin cirrus.** ConvNeXt-T scored 0.907, 0.913 and 0.918 at 224, 288 and 448 px.
6. **Fine-tuning beats frozen features** (0.929 vs 0.917 at best).
7. **Pseudo-labels help a little.** Confident predictions on the unlabelled hidden days were added to training.
8. **Physics features are good for explaining the classes but not for scoring.** Red/blue ratio, brightness, texture and zenith→horizon rings reach 0.55–0.71 alone and add nothing next to deep features.
9. **Ensembling different model families** (CNN + ViT, frozen + fine-tuned) gave the final boost.

**Main confusions:** Stratocumulus ↔ Stratus, and Cirrostratus ↔ Clear sky.

---

## Models we tried

All scores are grouped 5-fold CV Macro-F1 unless marked otherwise.

### Fine-tuned (whole network trained)
| Model | Resolution | CV Macro-F1 | Who |
|---|---|---|---|
| ConvNeXt-T + pseudo-labels | 448 | **0.929** | Armen |
| CLIP ViT-L/14, 2 seeds averaged | 224 | 0.929 | Amaan |
| ConvNeXt-T + pseudo-labels (round 2) | 448 | 0.927 | Amaan |
| ConvNeXt-S | 288 | 0.926 | Armen |
| ConvNeXt-B | 224 | 0.920 | Armen |
| ConvNeXt-T | 448 | 0.918 | Armen |
| DINOv2 ViT-B/14 | 448 | 0.915 | Armen |
| CLIP ViT-B/16 | 224 | 0.912 | Amaan |
| ResNet-18 (ImageNet) | 128 | 0.835 *(test split)* | Sarah |
| ResNet-18 from scratch | 224 | 0.62 *(holdout)* | Salah |

### Frozen features + logistic regression
| Backbones | CV Macro-F1 | Who |
|---|---|---|
| SigLIP SO400M + DINOv2 ViT-L | 0.919 | Salah |
| DINOv2 ViT-L | 0.917 | Armen |
| DINOv2 ViT-B/g/L blend (448 px) | 0.921 | Amaan |
| EVA02-B | 0.910 | Armen |
| CLIP-B + DINOv2-B @ 448 | 0.901 | Salah |
| Physics features only | 0.55–0.71 | Salah / Armen |

### Training recipe (fine-tuning)
AdamW, lr 1e-4 (CNNs) / 2e-5 (ViTs), weight decay 0.05, cosine schedule with warm-up, label smoothing 0.1,
square-root-balanced class weights, bf16, 12–20 epochs. Augmentation: any-angle rotation, flip, mild zoom and
brightness/contrast jitter. Each model trains 5 fold models, and hidden predictions average all 5 over 8 views.

---

## Final ensemble

We averaged probabilities and chose members with greedy forward selection on out-of-fold predictions.

| Ensemble | CV Macro-F1 | Validation LB |
|---|---|---|
| **Greedy 3:** ConvNeXt-T 448 + pseudo-labels · frozen DINOv2 · fine-tuned DINOv2-B 448 | **0.939** | **0.958** |
| All 7 of Armen's models (5 fine-tuned + 2 frozen) | 0.937 | |

Swapping in the round-2 CLIP-L model gave 0.941 CV (0.935 in nested CV), but it changed only 4 of 352 predictions.

---

## Repository

| Folder | Owner | Contents |
|---|---|---|
| [`armen/`](armen/README.md) | Armen | Main pipeline: caches, frozen features, fine-tuning, ensembling, inference, submissions |
| [`amaan/`](amaan/README.md) | Amaan | Data prep/EDA, DINOv2 frozen features, round-2 fine-tuning (CLIP, ConvNeXt) and blends |
| [`shassani/`](shassani/shassani.ipynb) | Salah | Shared data foundation, sky visualisations, frozen-feature search (SigLIP, DINOv2, CLIP), XAI (occlusion maps, confusions) |
| [`sarah/`](sarah/README-resnet.md) | Sarah | ResNet-18 baseline |
| `submission/` | | Official starter notebook |

Images, feature caches, checkpoints and probability files are not in git.
