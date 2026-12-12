# ☁️ SkyVision

### Cloud type classification from 180° all-sky camera images

> **Same data · same split · four candidates · fair comparison · best
> single model wins.**

------------------------------------------------------------------------

## 1. Goal

Build a model that looks at an all-sky camera image and predicts the
**cloud type**.

We plan to train **four different models separately**, compare them on
the same validation data, and keep up to **three eligible models**. The
highest-ranked model makes the final predictions.

------------------------------------------------------------------------

## 2. Workflow

The workflow below shows the shared preparation stage, independent model
training, common evaluation, and final model selection.

``` mermaid
flowchart TD
    A["<b>1. Shared data preparation</b><br/>Load · inspect · visualize · clean · preprocess · split"]
    B["<b>2. Shared code and evaluation</b><br/>Same train/validation split · labels · dataloader · metric"]

    subgraph M["3. Independent model training"]
      direction LR
      M1["<b>P2</b><br/>CNN fine-tuning"]
      M2["<b>P3</b><br/>Frozen pretrained features"]
      M3["<b>P1</b><br/>Alternative architecture"]
      M4["<b>P4</b><br/>Physical features + ML"]
    end

    C["<b>4. Compare all models</b><br/>Official metric · per-class performance · confusion matrix · inference speed"]
    D["<b>5. Select the winner</b><br/>Rank completed models · keep up to three · select one"]
    E["<b>Final output</b><br/>Predict test images · visualize results · create and check submission"]

    A --> B --> M
    M --> C --> D --> E

    classDef prep fill:#DDF4EC,stroke:#57A98B,color:#173D32,stroke-width:1.5px
    classDef shared fill:#E2ECFC,stroke:#7297D1,color:#1C3458,stroke-width:1.5px
    classDef models fill:#EEE7FC,stroke:#9A7ACB,color:#39275A,stroke-width:1.5px
    classDef compare fill:#FFF0D9,stroke:#D6A34D,color:#5B3D12,stroke-width:1.5px
    classDef finish fill:#DDF4EC,stroke:#57A98B,color:#173D32,stroke-width:1.5px
    class A prep
    class B shared
    class M1,M2,M3,M4 models
    class C compare
    class D,E finish
```

------------------------------------------------------------------------

## 3. Data preparation

Before building the shared loader and scorer, record the challenge rules
in the shared run configuration:

-   Dataset source and version, official partitions, and stable image IDs.
-   Class definitions and label rules, including how mixed-cloud images
    are labeled if applicable.
-   Official metric, scoring implementation, whether higher or lower is
    better, and the expected prediction type.
-   Submission schema, including the sample submission, required
    columns, image IDs, row order, and prediction format.

  -----------------------------------------------------------------------
  Step                                What we do
  ----------------------------------- -----------------------------------
  **Load**                            Read the images and labels (folder
                                      per class, or a CSV file).

  **Inspect**                         Count images and classes; inspect
                                      images per class, image sizes, and
                                      formats.

  **Visualize**                       Display example images per class;
                                      inspect class distribution, color,
                                      and brightness per class.

  **Clean**                           Find missing, corrupted, and
                                      duplicate images. Check for
                                      near-identical frames taken close
                                      together in time.

  **Preprocess**                      Use consistent preprocessing: keep
                                      the circular sky area, mask dark
                                      corners where appropriate, resize,
                                      and normalize.

  **Label mapping**                   Create one fixed mapping from class
                                      names to numbers, used by everyone.

  **Split**                           Freeze one shared split and publish
                                      its manifest before training.
  -----------------------------------------------------------------------

Honor the official partitions. For splits the team controls, keep each
capture session or day in a single partition when metadata is available.
Keep near-duplicate frames together even when timestamps are missing.
Check for overlap across partitions and balance class coverage at the
group level. Publish image ID, class, group ID, and partition in the
manifest, along with image and group counts per class in each partition.
Fit any learned preprocessing on the training partition.

If there are enough independent groups for usable class coverage in
training, validation, and holdout, reserve a labeled holdout during
splitting. Use the shared validation partition for model development and
selection.

All models use the same data, class mapping, split, and evaluation code.
Document model-specific preprocessing differences.

------------------------------------------------------------------------

## 4. The four models

  ---------------------------------------------------------------------------------
  \#             Model             Idea            Good for         Weakness
  -------------- ----------------- --------------- ---------------- ---------------
  **1**          **Fine-tuned      Start from a    Potentially      Needs a GPU and
                 CNN**             pretrained      strong single    more training
                 (e.g. ConvNeXt,   image model and model when       time; can
                 EfficientNet,     fine-tune it on enough data and  overfit on
                 ResNet)           our cloud       compute are      small datasets.
                                   images.         available.       

  **2**          **Frozen          Use a           Fast baseline;   The feature
                 features +        pretrained      often useful on  extractor does
                 classifier**      model to        small datasets.  not adapt to
                 (e.g. DINOv2 or   convert each                     the cloud
                 CNN features +    image into                       dataset.
                 logistic          features, then                   
                 regression)       train a simple                   
                                   classifier.                      

  **3**          **Alternative     Test a          Tests whether    May require
                 architecture /    different       another          more compute
                 Vision            pretrained      architecture     and suitable
                 Transformer**     architecture,   captures useful  pretrained
                                   such as a       global sky       weights.
                                   transformer or  context.         
                                   another CNN                      
                                   family.                          

  **4**          **Physical        Extract image   Lightweight and  Hand-designed
                 features +        statistics and  interpretable;   features may
                 classical ML**    train a         offers a         not capture
                 (e.g. color       classical ML    different        complex cloud
                 ratios,           model.          approach from    patterns.
                 brightness,                       deep learning.   
                 texture, cloud                                     
                 fraction +                                         
                 gradient                                           
                 boosting)                                          
  ---------------------------------------------------------------------------------

### Image-specific considerations

-   **Rotation and flips:** use only when orientation is irrelevant to
    the labels. Disable them if labels depend on sun position, compass
    direction, or another orientation cue.
-   **Color changes:** keep them small or skip them because color
    carries information (for example, blue sky versus white or grey
    cloud).
-   **Cropping:** avoid aggressive crops; keep the whole sky circle
    visible.
-   **Resolution:** increase it only if validation results show a
    meaningful improvement. Thin clouds may need detail, but larger
    images train more slowly.

------------------------------------------------------------------------

## 5. Training approach

1.  **Run quick tests first.** Check that each model trains and produces
    valid predictions through the shared scorer.
2.  **Complete one baseline per model.** Before training, agree on a
    baseline deadline and compute budget for each owner. A baseline is
    complete when it produces a checkpoint, validation predictions, and
    an official validation score.
3.  **Tune within agreed limits.** Record the time and trial budget
    before tuning. Change one factor at a time and stop weak refinements
    early.
4.  **Save checkpoints regularly.** Keep the best checkpoint and the
    latest resumable training state.

If the deadline puts the four-model comparison at risk, prioritize the
fine-tuned CNN and frozen-feature classifier. Rank completed candidates
and report the status of each planned run.

------------------------------------------------------------------------

## 6. Evaluation

Every model is evaluated on the **same validation images** and reports:

-   The **official metric** (main selection criterion).
-   Accuracy and macro-F1.
-   Per-class performance and a confusion matrix.
-   Common mistakes, with example images.
-   Inference time and model size.

Before tuning, agree on a near-tie tolerance in the official metric's
units. Use zero unless there is evidence to justify a wider tolerance.
Measure end-to-end inference time, including preprocessing, with the
same hardware and batch size. Report the median.

------------------------------------------------------------------------

## 7. Selection

  -------------------------------------------------------------------------
  Rank     Model       Official    Accuracy    Macro-F1 Weakest   Notes
                         metric                         class     
  -------- -------- ----------- ----------- ----------- --------- ---------
  1                                                               **Final
                                                                  model**

  2                                                               Backup

  3                                                               Backup

  4                                                               
  -------------------------------------------------------------------------

-   Rank completed models by the **official validation metric**. Among
    models within the agreed tolerance of the best score, prefer lower
    median inference time, then smaller model size, then the better
    official score.
-   Use the highest-ranked checkpoint for final predictions. Keep up to
    two runners-up as backups.
-   If a labeled holdout was reserved, score the selected checkpoint on
    it once after selection and report that result separately. Use the
    validation score as a development result when it is the only labeled
    evaluation available.

------------------------------------------------------------------------

## 8. What every model must save

Each completed model should save:

1.  Model name and exact pretrained weights/checkpoint used.
2.  Training settings, hyperparameters, and random seed.
3.  Preprocessing and augmentation settings.
4.  Dataset version, class mapping, and split ID.
5.  Best model checkpoint.
6.  Training history (loss and score per epoch).
7.  Validation results (official metric, accuracy, macro-F1, and
    per-class metrics).
8.  Validation predictions keyed by image ID.
9.  Test predictions, when generated for the final comparison/submission
    workflow.
10. A one-line summary of what was tried and what happened.

------------------------------------------------------------------------

## 9. Team responsibilities

| Person | Model | Shared responsibility |
| ------ | ----- | --------------------- |
| **P1** | **Model 3** — Alternative architecture | Dataset version, split manifest, and class mapping |
| **P2** | **Model 1** — Fine-tuned CNN | Shared data loader and final test predictions |
| **P3** | **Model 2** — Frozen features | Shared scorer and model comparison |
| **P4** | **Model 4** — Physical features | Data quality checks, submission, and visualizations |

P1 and P4 record the dataset and submission rules. P3 confirms the
official scorer and prediction type. Each model owner completes the
baseline and saves the shared artifacts.

------------------------------------------------------------------------

## 10. Final output

-   Predictions for the test images from the **best individual model**.
-   A submission file checked against the sample for required columns,
    image IDs, row count, row order where required, and prediction format.
-   Visualizations:
    -   Example images per class.
    -   Training curves.
    -   Confusion matrix.
    -   Per-class results.
    -   Typical mistakes.
    -   Optionally, a timeline of predicted cloud types over one day, if
        suitable timestamps exist.
-   A short explanation of what we built, which model won, and why.

------------------------------------------------------------------------

## Core principle

**Same data · same split · four candidates · fair comparison · best
single model wins.**

