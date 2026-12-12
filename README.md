# ☁️ SkyVision
### Cloud type classification from 180° all-sky camera images

---

## 1. Goal

Build a model that looks at an all-sky camera image and predicts the **cloud type**.

We train **four different models separately**, compare them fairly on the same validation data,
keep the **three best**, and use the **single best model** for the final predictions.

---

## 2. Workflow

```text
1. DATA PREPARATION
   Load data → Inspect → Visualize → Clean → Preprocess → Split (train / validation)
                                  │
2. FOUR MODELS (trained separately)
   Model 1: Fine-tuned CNN        Model 2: Frozen features + classifier
   Model 3: Alternative architecture / Vision Transformer
   Model 4: Physical image features + classical ML
                                  │
3. EVALUATION (same validation images for every model)
   Official metric · accuracy · per-class performance · errors · inference time
                                  │
4. SELECTION
   Rank the models → keep the top three → best model = final model
                                  │
5. FINAL OUTPUT
   Predict test images → visualize results → create and check the submission
```

---

## 3. Data preparation

| Step | What we do |
|---|---|
| **Load** | Read the images and labels (folder per class, or a CSV file) |
| **Inspect** | Number of images, classes, images per class, image sizes and format |
| **Visualize** | Example images per class, class distribution, color and brightness per class |
| **Clean** | Find missing, corrupted and duplicate images. Check for near-identical frames taken close together in time. |
| **Preprocess** | Same steps for all models: keep the circular sky area, mask the dark corners, resize, normalize |
| **Label mapping** | One fixed list of class names → numbers, used by everyone |
| **Split** | One train/validation split, shared by all models. If images have timestamps or sessions, split by day/session so that near-identical images don't end up in both parts. Every class must appear in both parts. |

**Rule:** all four models use the **same data, the same class mapping, the same split and the same evaluation code**. Otherwise the comparison isn't fair.

---

## 4. The four models

| # | Model | Idea | Good for | Weakness |
|---|---|---|---|---|
| **1** | **Fine-tuned CNN** (e.g. ConvNeXt, EfficientNet, ResNet) | Start from a pretrained image model and retrain it on our cloud images | Usually the strongest single model with enough data | Needs a GPU and more training time. Can overfit on small data. |
| **2** | **Frozen features + classifier** (e.g. DINOv2 or CNN features + logistic regression) | Use a pretrained model only to turn each image into numbers, then train a simple classifier on them | Fast, stable, very good on small datasets | Can't adapt the features to clouds |
| **3** | **Alternative architecture / Vision Transformer** | A different type of pretrained model (e.g. a transformer or another CNN family) | Captures global sky context. Might be the best model. | Needs pretraining and enough data. Heavier. |
| **4** | **Physical features + classical ML** (red/blue ratio, brightness, texture, cloud fraction → gradient boosting) | Hand-made, physically meaningful measurements | Explainable, cheap, shows *which* physics separates the clouds | Usually less accurate than deep models |

**Image-specific choices (all models):**
- **Rotation and flips** are used as augmentation, because an all-sky image has no natural "up". They're turned off if orientation matters for the labels.
- **Color changes** are kept small or skipped, because color carries real information (blue sky vs. white or grey cloud).
- **No aggressive cropping.** The whole sky circle stays visible.
- **Resolution** is only increased if it measurably improves results, since thin clouds need detail but bigger images train slower.

---

## 5. Training approach

1. **Quick test runs first** for each model, to see which ones are promising.
2. **Drop clearly weak models early** and spend the time on the promising ones.
3. **Improve step by step**, changing one thing at a time: learning rate → image size → class weights (if classes are imbalanced).
4. **Save checkpoints** regularly (best model + latest state), so training can resume after an interruption.

---

## 6. Evaluation

Every model is evaluated on the **same validation images** and reports:
- the **official metric** (main criterion)
- accuracy and macro-F1
- performance per class, plus a confusion matrix
- the most common mistakes (with example images)
- inference time and model size

Small score differences can be noise. If two models are very close, we prefer the more **stable** and **simpler** one.

---

## 7. Selection

| Rank | Model | Official metric | Accuracy | Macro-F1 | Weakest class | Notes |
|---|---|---|---|---|---|---|
| 1 | | | | | | **final model** |
| 2 | | | | | | backup |
| 3 | | | | | | backup |
| 4 | | | | | | |

- **The best model by the official metric becomes the final model.**
- Models 2 and 3 are kept as **backups**, with predictions ready.
- **We don't merge models.** Each model stands on its own.

---

## 8. What every model must save

So that results can be compared and reused, every finished model saves:
1. Model name and pretrained weights used
2. Training settings (hyperparameters, preprocessing, augmentation)
3. Class mapping and split ID
4. Best checkpoint
5. Training history (loss and score per epoch)
6. Validation results (official metric, accuracy, macro-F1, per class)
7. Validation predictions (in the shared image order)
8. Test predictions
9. A one-line summary: what was tried and what came out

---

## 9. Team

| Person | Responsibility |
|---|---|
| **P1** | Data loading, split, evaluation code, model comparison, final predictions and submission |
| **P2** | Model 1: fine-tuned CNN |
| **P3** | Model 2: frozen features, then Model 3: alternative architecture |
| **P4** | Data quality checks, Model 4: physical features (if time allows), visualizations and presentation |

---

## 10. Final output

- Predictions for the test images from the **best model**
- A checked submission file in the required format
- Visualizations:
  - example images per class
  - training curves
  - confusion matrix
  - per-class results
  - typical mistakes
  - optionally, a timeline of predicted cloud types over one day
- A short explanation of what we built, which model won and why

---

*Same data · same split · four models · fair comparison · best single model wins.*
