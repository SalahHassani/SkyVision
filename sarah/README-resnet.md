# SkyVision ResNet-18

Train and evaluate the seven-class cloud classifier from the repository root.

```powershell
python -m pip install -r sarah/requirements-resnet.txt
python sarah/train_resnet.py
```

The runner reads the PNGs referenced by the labeled rows in
`skyclass-dataset/manifest.csv` and verifies the IDs, paths, and labels against
`train_clean.csv`. Use `--data PATH` for another extracted copy of the dataset,
or `--weights PATH` for a local copy of the torchvision ImageNet ResNet-18 weights.

The fixed, stratified 70/15/15 split has 967 training, 207 validation, and 207 test
images. The runner verifies that images decode and hashes their RGBA pixels.
If exact duplicates exist in another copy of the dataset, it keeps copies in the
same partition. The manifest has no observation-day field. Nearby frames may
therefore appear in separate partitions, so test performance measures this
image-level split.

The runner composites transparency onto a neutral background, resizes the full
sky frame to 128 × 128, and applies ImageNet normalization. Training includes a
horizontal mirror of each training image. Four configurations compare frozen
and fine-tuned ResNet stages, learning rates, weight decay, and class weighting.
The runner selects an epoch using validation macro F1, with accuracy as a
tiebreaker. It evaluates that checkpoint once on the held-out labeled test set.

- `resnet_results.json` records validation history, test accuracy, macro F1,
  per-class F1, and the confusion matrix in class-ID order. Matrix rows are true
  labels and columns are predicted labels.
- `resnet_split.csv` records each labeled image's partition.
- `checkpoints/resnet18_best.pt` is the local trained checkpoint. The repository
  ignores checkpoint files.

## Results

| Split | Images | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| Validation | 207 | 91.30% | 0.8765 |
| Test | 207 | 87.92% | 0.8354 |

The selected checkpoint fine-tuned the last ResNet stage for four epochs with a
head learning rate of 0.0001, a stage learning rate of 0.0000333, and AdamW
weight decay of 0.001. It classified 182 of the 207 test images correctly.
