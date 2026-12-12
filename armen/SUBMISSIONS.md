# Armen's submission files

All files use the required format: header `image_id,prediction`, 352 rows (the
`validation` and `test` images from `manifest.csv`), and integer predictions 0–6.
Scores are grouped-CV Macro-F1 on the training set, not leaderboard scores.

**Upload first:** `submission_v4_final_ens7_0.9372.csv`

| File | What it is | CV Macro-F1 |
|------|------------|-------------|
| `submission_v4_final_ens7_0.9372.csv` | **Final, recommended.** 7-model ensemble | 0.9372 |
| `submission_v4b_greedy3_0.9389.csv` | Alternative: 3-model greedy-selected ensemble. Differs from v4_final on 1 of 352 images | 0.9389 |
| `submission_v3_ens_0.9355.csv` | Earlier ensemble (fallback) | 0.9355 |
| `submission_v2_ens_0.9325.csv` | Earlier ensemble (fallback) | 0.9325 |
| `submission_v1_frozen_ens.csv` | First baseline: ensemble on frozen backbone features (fallback) | not recorded |

v4_final is the recommended upload even though v4b's CV score is a little
higher. v4b's 3 models were picked greedily using the same CV folds that
produced its score, so that score is likely a bit optimistic.

## How to upload

Upload through the competition website or with the starter notebook's `submit()`
function. Every upload uses one of the team's 10 rolling submission slots, so
check with the team before you upload.
