# ☁️ SkyVision: Hackathon Plan v3.3

**TU Berlin Machine Learning Hackathon · Saturday 12 December 2026**
**Scope: Target A only**: run **four candidate model branches**, rank them fairly, identify the **top three individual models**, compare single vs. ensemble strategies, and submit the **best validated solution**.
*Out of scope (Target B):* a user-facing SkyVision application. Postponed, not part of this plan.

**Status:** pre-event plan. Decisions marked **⏳ 13:00** wait for the official challenge information. Nothing here is a fact about the dataset.

> **Principle:** build several candidates intelligently, select three based on evidence, and submit the best validated solution,
> not necessarily the most complicated one.

### Main workflow
```text
SHARED DATA PREPARATION  (P1 + P4)
  load → inspect → visualize → data-quality checks → preprocessing & label mapping → shared split
  → 🔒 FREEZE EVALUATION PROTOCOL (split ID · class mapping · validation order · metric code)
                │
FOUR CANDIDATE BRANCHES  (parallel, section 11)
  B1 Fine-tuned CNN (P2) │ B2 Frozen features + classifier (P3) │ B3 Alternative architecture / ViT (P3, then P2) │ B4 Physical features + ML (P4, optional)
                │
SHARED VALIDATION & COMPARISON  (P1)
  official metric (+ noise) · per-class performance · errors · inference time · stability
                │
TOP THREE INDIVIDUAL MODELS  (ranked by the official metric; diversity NOT required here)
                │
FINAL STRATEGY COMPARISON  (diversity matters HERE)
  best single · best two-model ensemble · three-model ensemble → simplest one that wins beyond noise
                │
FINAL SOLUTION
  predict official test set → visualize → verify submission → submit → preserve artifacts
```
**The official test set is never used to tune or select models.** All decisions come from the shared validation set.

---

## 0. Quick-start checklist (one page)

**Before 12:40 (check-in deadline)**
- [ ] Everyone has read sections 0, 3, 4, 6, 9 and 15
- [ ] Laptops + chargers, Luma QR code. Shared Drive folder + team chat (`#results`, `#problems`) ready.
- [ ] Colab works for everyone (backup compute)

**12:00–12:55: arrival and team formation** (section 3)
- [ ] Check in (by 12:40 at the latest), ask the team questions T1–T7, register, assign roles, name the submission owner

**13:00–13:25: challenge analysis**: **no modeling decisions yet** (section 4)
- [ ] Ten-step procedure, template (section 19) filled in, scenario chosen → **v3.4** posted in chat

**13:25–14:05: foundations** (section 6)
- [ ] Rapid data checks → **split frozen** (~13:50) → **M0 first valid submission** (≤ 14:05)

**14:05–16:45: candidates → top three** (sections 9–11)
- [ ] Screening of branches B1–B4 (14:05–14:45) → **continue / drop each branch** (14:45) → full evaluation → **top-three ranking** (16:15)

**16:45–18:30: selection, submission, pitch** (sections 13–16)
- [ ] Final prediction strategy chosen (16:45) → **final submission accepted by 17:30** → 🔒 **17:45 freeze** → pitch rehearsals

---

## 1. Version history and change summary

| Version | Time | Summary |
|---|---|---|
| v1 | 09:05 | Large software framework. **Rejected** (infrastructure built on guesses). |
| v2 / v2.1 | 10:20 / 10:45 | Lean plan: sanity submission → baselines → fine-tuning → ensemble *(kept in `README.md`)* |
| v3 | 11:30 | Reliability revision: team formation, challenge procedure, M0 milestone, validation protocol, artifact contract *(kept in `HACKATHON_PLAN_v3.md`)* |
| v3.2 | 12:05 | Target A focus: three-model selection, experiment cards, parallel work, ensemble rigor, timeline fixes *(kept in `HACKATHON_PLAN_v3.2.md`)* |
| **v3.3** | 12:40 | **Four explicit branches · individual ranking separated from ensemble selection · task-dependent output contract · screening vs. eligible vs. final · experiment claiming · main workflow** *(this document; last pre-event revision)* |
| v3.4 | ~13:25 | Merge with the official challenge information *(to do)* |

**v3.2 → v3.3 in short:** four named branches B1–B4 with owners (B4 optional) · **top three = best individual models by the official metric (diversity no longer required)** · diversity/complementarity used only for **ensemble** selection · probability contract per task type · three run stages (screening → eligible candidate → final) · experiment claiming to avoid duplicates · workflow diagram.

**v3 → v3.2 in short:** three explicit levels (candidates → top three → final prediction strategy) · experiment cards with conditions, outputs, stop rules and next decisions ·
pre-split vs. post-split work separated · permissions split into four questions · selection rules that resist overfitting a small validation set ·
an ensemble decision procedure allowing 1-, 2- or 3-model outcomes · a split-revision procedure · timeline contradictions fixed (section 1b).

### 1b. Contradictions found in v3 and resolved
| v3 issue | Resolution in v3.2 |
|---|---|
| Team formation was scheduled 12:00–12:45, but check-in closes at 12:40 | Check-in comes first. Team formation runs 12:00–12:55 and must be finished before the 13:00 announcement. |
| The split was frozen at ~14:00 while integrity checks ran 13:25–14:30 | **Rapid** checks happen before the freeze (~13:50). **Deep** checks continue afterwards, with a controlled revision procedure (section 8d). |
| M0 at 13:25–14:00 sat in parallel with "start fine-tuning", which needs the split | Pre-split work is limited to setup/inspection. Validation-dependent training starts after the freeze (section 10b). |
| "Final submission checklist 17:15–17:45" and "freeze at 17:45" left no buffer | Final submission accepted by **17:30**. 17:30–17:45 is optional safe tweaks only, if the final is already accepted. |
| Pitch rehearsals were squeezed into the final 45 minutes while P4 also verified the submission | P1 owns verification. P4 builds the pitch from 14:45 and stops technical work at 17:15. |

---

## 2. Confirmed facts vs. assumptions

### 2a. Confirmed (official event page)

| Fact | Implication |
|---|---|
| Task: **classify cloud types** from real **180° sky camera images** from TU Berlin's Chair of Lighting Technology | Image classification on all-sky images |
| Agenda: 12:00 doors & team building · **13:00 announcement** · **13:30–18:30 hacking** · 18:45 pitches · 19:15 awards | All concrete details are unknown before 13:00 |
| **Check-in by 12:40** (spots guaranteed until then) | Arrive by ~12:15 |
| **Live leaderboard**. **Top 5** pitch for **2 minutes**. Non-first teams can still win via the pitch. | Leaderboard rank and pitch both matter |
| Mentors, jury, partner "surprises" | Ask the mentors early. Expect a possible twist. |
| Per participant: $100 Anthropic API credits, n8n Pro, "GPU by Nebius and more" | GPU *announced*. **Access method and timing unconfirmed.** |
| ~100 participants incl. meteorology, geosciences, physics | Domain insight is a differentiator |

### 2b. Assumptions (⏳ verify at 13:00, mark ✅/❌)

| # | Assumption | Confidence | If wrong → |
|---|---|---|---|
| A1 | Labeled training images + unlabeled test images | High | Partial labels → scenario D |
| A2 | One label per image | Medium | Multi-label → scenario B |
| A3 | Roughly 3–11 classes | Medium | Ordinal/cover → scenario C |
| A4 | Circular fisheye frames with dark corners | High | Normal photos → no masking |
| A5 | Hundreds to a few thousand images | Medium | Section 9a size rules |
| A6 | Timestamps or sessions available | Medium | Stratified split + duplicate grouping |
| A7 | Imbalanced classes | High | Simpler handling |
| A8 | Submission = predictions file (format **not** assumed) | Medium | Adapt M0 |
| A9 | Metric unknown (accuracy / macro-F1 are common) | — | Select by the official metric, whatever it is |
| A10 | Submission limits / public-private split unknown | — | Ask (section 18) |

**Permissions: four separate questions (⏳ 13:00, never assumed):**

| Permission | If allowed | If not allowed |
|---|---|---|
| **P-a: pretrained weights** (e.g. ImageNet-pretrained models) | Frozen-feature and fine-tuning candidates | Physical features + small models from scratch (scenario F) |
| **P-b: external labeled data** | Optional extra training data (only if clearly beneficial and quick) | Official data only |
| **P-c: external unlabeled data** | Rarely worth it in 5 h. Ignore unless trivial. | — |
| **P-d: external APIs / hosted models** (e.g. vision APIs, LLMs on images) | Possible zero-shot comparison, not a core plan item | Local models only |

Research hint (unconfirmed): a public TU Berlin "CloudClass" set (443 images, 5 classes) *may* be related. Usable only if P-b allows it.

---

## 3. Team formation and registration (12:00–12:55)

**Preference:** four members with fixed roles. **Everything below is a question to confirm. Don't assume.**

| # | Question | Answer |
|---|---|---|
| T1 | Can an existing team participate together? | |
| T2 | Is team registration required? Where and when? | |
| T3 | Permitted team size? | |
| T4 | Can members join or leave during team building? Will people be assigned to us? | |
| T5 | Who registers the team? | |
| T6 | Submission account: per team or per person? One designated submitter? | |
| T7 | Are GPU/API credits claimed per person? | |

**Checklist (first 10–15 minutes after check-in)**
1. P1 + P4 ask T1–T7.
2. Agree on members. Ask any newcomer about their background (meteorology/physics is valuable).
3. Register the team. Record the team name and submission account.
4. Assign roles for the actual team size (section 10a).
5. Everyone in the chat and the shared folder. Everyone claims their personal credits and compute.
6. Submission owner = P1, backup = P4.

---

## 4. Challenge-analysis procedure (13:00–13:25)

**Rule: no model-specific decision is final until steps 1–8 are done.** Allowed meanwhile: data download/access checks only.

| Step | Action | Owner |
|---|---|---|
| 1 | Read the official task description completely | all |
| 2 | Exact prediction target (label type, granularity, one or several labels) | P1 |
| 3 | Input data and labels (format, size, label source, extra data, official split?) | P1 + P4 |
| 4 | **Official metric** → one shared implementation (P1 owns the code; nobody computes it differently) | P1 |
| 5 | Sample submission (format, ids, label spelling, probabilities or labels?) | P1 |
| 6 | Submission procedure (platform, account, limits, public/private scoring, final-choice rule) | P1 |
| 7 | **Permissions P-a to P-d** + any other restrictions | P4 |
| 8 | Compute actually accessible now (GPU type, memory, time limits) | P2 |
| 9 | Task scenario (section 7) + data-size regime (section 9a) | team |
| 10 | Re-order the experiment cards and confirm which branches run (section 11) → publish **v3.4** | P1 |

---

## 5. Milestones (and what happens if one is missed)

| Milestone | Target | Done when | If missed |
|---|---|---|---|
| **M0** first valid submission | ≤ 14:05 | Platform accepted a trivial/baseline prediction | Everyone helps P1 (gate G1). Nothing else continues. |
| **M1** trusted baseline | ≤ 14:45 | First learned model submitted + scored on the shared split | Submit the best working thing. Drop one screening candidate. |
| **M2** branch decision | 14:45 | Each branch B1–B4 marked continue / drop based on screening | Continue with the branches that have results. Drop B4 first. |
| **M3** top three ranked | ≤ 16:15 | Eligible candidates ranked. Top three individual models identified. | Proceed with however many are eligible. Never wait for an unfinished run. |
| **M4** final submission | **≤ 17:30** | Final strategy (section 13) submitted, accepted, logged | The last accepted best-so-far stands. No panic changes. |
| **M5** pitch ready | ≤ 18:15 | Rehearsed ≥ 3× under 2 minutes | Shorten to 3 slides: problem, result, one insight |

**Standing rule: the best validated model so far is always submitted.** At every sync, if a better eligible model exists, P1 submits it.

---

## 6. Foundations block (13:25–14:05): rapid checks, split, M0

These three run **in parallel**. Each has one owner.

| Track | Owner | Steps | Output |
|---|---|---|---|
| **M0 submission** | P1 | load train/test → read sample submission → trivial baseline (e.g. most frequent class) → match ids and label names → check row count, columns, file type → submit → **confirm acceptance** → log it | Accepted submission |
| **Rapid data checks** | P4 | class counts · image sizes/format · a look at ~30 images per class · exact-duplicate check · timestamps/sessions present? · fisheye circle visible? | 5-line data summary in chat |
| **Split & evaluation** | P1 (with P4's summary) | choose the split (section 8b) → check class representation → **freeze at ~13:50** → publish: split file + split ID + class mapping + metric code + validation image order | Shared evaluation package |
| **Pre-split prep** | P2, P3 | environment, GPU access, load candidate pretrained models, measure time per batch and memory, prepare preprocessing (circle mask, resize) | "Ready to train" + timing estimates |

**Don't assume** a CSV format or immediate scoring. Follow the official procedure. The same submission steps apply to every later submission.

---

## 7. Task scenarios (⏳ 13:00)

| Case | Task | Approach |
|---|---|---|
| **A** (expected) | Single-label multiclass | Main plan |
| **B** | Multi-label | Per-class probabilities + thresholds tuned on validation. Label-wise metric. |
| **C** | Ordinal / cloud cover | Classification first. Ordinal-aware methods only if the metric rewards near misses. |
| **D** | Partially labeled | Train on the labeled data. Pseudo-labeling only if time allows and validation improves. |
| **E** | Images + measurements | Image probabilities + measurements in a tabular second stage. Check for shortcuts. |
| **F** | No pretrained weights (P-a ❌) | Physical features + gradient boosting. Small CNN from scratch with justified augmentation. |
| **G** | Other task type | Re-plan at 13:25 with this document's principles |
| **H** | Surprise twist / extra prize | P4 evaluates it. Pursue only once M1 is safe. |

---

## 8. Data and validation protocol

### 8a. One shared evaluation package (published by P1 at the split freeze)
1. **Dataset version** (file list + count)
2. **Class mapping** (name → index, fixed order)
3. **Split file + split ID** (or the official validation protocol)
4. **Validation image order** (a list of ids; every model's validation probabilities follow this order)
5. **Official metric code** (one implementation, used by everyone)

### 8b. Split decision rules
1. **Official split provided → use it.**
2. Otherwise **one defensible shared split**:
   - **Group-aware** (by day / session / time block) if timestamps or sessions exist **and** every class keeps enough examples in both train and validation.
   - If a group split would remove or starve a class, use **smaller groups** (e.g. half-days, time blocks) or fall back to stratified + **duplicate grouping**, and document the limitation.
3. Size: about 15–25% for validation. Keep enough validation images per class to be meaningful, and note the per-class counts.
4. **Cross-validation is optional.** Use it only if the data is small **and** time allows, and **never before M1**. A practical middle ground: re-train only the *final* candidates on a second fold if time remains.

### 8c. Integrity checks
| Check | Before freeze (rapid, P4) | After freeze (deep, P4) |
|---|---|---|
| Exact duplicates | ✅ hash check | — |
| Near-duplicates / sequential frames | quick look at file names/timestamps | visual or embedding-similarity check on a sample |
| Sessions / days | detect if present | verify that no group crosses the split |
| Class representation | counts per split | per-class validation counts in the report |
| Train/test overlap | — | compare test vs. train timestamps/duplicates if possible |
| Shortcut risks | — | class vs. time-of-day, class vs. sun position or artifacts (section 9d) |

### 8d. Split-revision procedure (only for serious leakage)
Serious = evidence that validation is systematically contaminated (e.g. duplicates or the same session across the split), not just a "too good" score.
1. P4 shows the evidence to P1. 2. P1 decides within 10 minutes. 3. If revised: new split ID, **all prior scores are marked invalid for comparison**, and the top candidates are re-evaluated (frozen-feature models are cheap to redo).
**Not after 16:15.** After that, document the limitation instead.

### 8e. Evaluation rules
- **The primary selection criterion is the official metric** on the shared validation set. Accuracy, macro-F1, per-class F1 and the confusion matrix **explain** performance. They don't replace the objective.
- Class imbalance: monitor per-class recall/F1. Use class weighting or balanced sampling only if it improves the official metric.
- **Validation vs. leaderboard discrepancy:** investigate with evidence (overlap, distribution shift, a public subset). Never use a fixed score threshold to "prove" leakage. Selection stays validation-based.
- **Prediction output contract (task-dependent, ⏳ confirmed at 13:00):**

| Task | Shape | Values | Extra rules |
|---|---|---|---|
| Single-label multiclass | (n_validation, n_classes) | finite softmax probabilities in [0, 1] | rows sum ≈ 1 · shared validation order + class order |
| Multi-label | (n_validation, n_classes) | finite sigmoid probabilities in [0, 1] | rows **don't** need to sum to 1 · thresholds chosen per the official metric on validation, recorded in the artifacts |
| Ordinal / other | defined by P1 at 13:25 | | must allow fair comparison and combination, documented in the evaluation package |

  Models without native probabilities (e.g. some classical models) must output calibrated scores in the same contract, or they're excluded from averaging (they can still win as a single model).

---

## 9. Model strategy: candidates → top three → final prediction

### Three levels (keep them distinct)
| Level | Definition | Who decides |
|---|---|---|
| **Screening run** | Short, cheap run to decide whether a branch is worth pursuing. **May reject a branch. Can't be selected.** | branch owner |
| **Eligible candidate** | Fully evaluated run with the complete artifact contract on the frozen protocol (section 9e) | P1 confirms eligibility |
| **Top three** | The three best **individual** eligible candidates **by the official metric** (with noise and stability considered). Diversity is **not** required. | P1 at 16:15 |
| **Final prediction strategy** | Best single model **or** a validated 2- or 3-model combination. **Diversity and complementarity matter here.** (section 13) | P1 at 16:45 |

Don't fully train weak branches: if screening shows a branch clearly below the others (beyond noise) with no complementary strength, stop it.

### 9a. Decisions driven by the data (⏳ after rapid checks)
| Observation | Decision |
|---|---|
| < ~500 labeled images | Frozen-feature models are strong final candidates. Fine-tune cautiously (frozen backbone first, few epochs). |
| ~500 – 20k | Compare frozen features vs. fine-tuning early. Fine-tuning is likely, not guaranteed, to win. |
| > ~20k or very large files | Pre-resize once. Screen on a subsample (~20%) and confirm the winner on the full data. |
| Screening data size < ~5k | Screen on the **full** training data with few epochs (subsets give noisy rankings) |
| Low native resolution | Don't upscale beyond native detail |
| High resolution + fine cloud texture | Test a larger input **only if** validation improves enough to justify the cost |
| Limited GPU memory | Smaller model/batch first |
| < 90 min left | No new architectures. Only tuning, combination and verification. |

### 9b. Candidate approaches (alternatives, not a fixed list)
| Family | Typical role | Requires |
|---|---|---|
| **Frozen pretrained features + linear classifier** (CNN or self-supervised ViT features) | Fast, robust baseline. Strong on small data. Cheap to re-run. | P-a ✅, GPU helpful |
| **Fine-tuned pretrained CNN** | Often the strongest single model on medium data | P-a ✅, GPU |
| **Alternative architecture** (different CNN family or a pretrained vision transformer) | Diversity and a possibly stronger model | P-a ✅, GPU |
| **Physical/image-statistical features + gradient boosting** (color ratios, brightness, texture, cloud fraction) | Explainable, CPU-cheap, different errors. Mandatory in scenario F. | nothing |
| *Other, justified by the data* (e.g. metadata model in scenario E) | Case-specific | depends |

Exact architectures are chosen at 14:45 from screening results, **not in advance**.

### 9c. The four branches and the 14:45 branch decision
The four branches are **candidate approaches, adapted to the official data, rules, metric and compute**. Different branches naturally give
different kinds of models, which helps a later ensemble, but **branch identity never overrides individual performance** in the ranking.

At 14:45 each branch is marked **continue** (promising, or complementary) or **drop** (clearly weaker beyond noise and no complementary strength).
Within a continued branch, seeds/learning rates/resolutions are **tuning steps**, not new branches.

### 9d. All-sky image handling (justify each choice)
| Aspect | Guidance |
|---|---|
| **Circular sky + dark corners** | Mask or ignore the corners. Verify visually on samples. Don't crop into the sky circle. |
| **Full-sky context** | Keep the whole circle in view. Avoid random crops that remove large sky regions. |
| **Rotation / flip invariance** | Usually justified for cloud *type* (the sky has no natural "up"). **Avoid** if orientation matters: labels tied to sun position or compass direction, or a fixed north-up layout used by the labels. Test-time rotation averaging follows the same rule. |
| **Color and brightness** | Carry real information (blue sky vs. white/grey cloud). Only small changes, or none. |
| **Fine structures** (thin cirrus) | Resolution matters. Measure whether a larger input helps before paying for it. |
| **Resizing** | Resize the circle uniformly. Keep the aspect ratio. Cache resized images to save time. |
| **Shortcut learning** | Check whether classes correlate with **time of day, season, sun position, overexposure, lens dirt/raindrops or metadata**. If they do, prefer group-aware validation and be careful in the pitch. Never feed timestamps as features unless the rules allow it and it isn't a leak. |

### 9e. Eligibility, rejection and complementarity
**A candidate is eligible for the top three only if:** it passes the artifact contract (section 10c), uses the current split ID and class mapping,
uses allowed resources (P-a to P-d), and its inference on the full test set fits the remaining time.

**Reject (or demote) a candidate despite a competitive score if:**
- it was evaluated on a different split, preprocessing or class order
- its validation probabilities are invalid (NaN, wrong order/shape)
- it shows evidence of shortcut use or leakage
- it's unstable (scores swing strongly between adjacent epochs or near-identical runs)
- inference is too slow or it uses disallowed resources
- it collapses on a class that matters for the official metric, unless the ensemble compensates

**Not a rejection reason:** resembling another model or coming from the same branch. A strong model stays in the top three. Redundancy only matters when choosing ensemble members.

**Complementarity check (P1, for ensemble selection only):**
1. **Disagreement rate** between two models on validation (how often their top predictions differ). Very low = redundant.
2. **Per-class strengths:** does model B do better on the classes where A is weak?
3. **Ensemble gain:** does the equal-weight average of A + B beat A alone on the official metric?

### 9f. Selecting without overfitting a small validation set
- Treat small score differences as **noise**. Estimate it quickly: a bootstrap over validation images (P1), or at least compare the gap with what flipping a few predictions would change.
- **Limit the number of compared variants** per branch. Tune at most 2–3 settings, mainly the learning rate.
- When scores are within noise: prefer the **simpler, more stable, more diverse** model.
- Don't tune ensemble weights on a small validation set. **Equal weights by default.**
- Don't choose by the public leaderboard. It may be a small or partial test subset.

---

## 10. Team execution

### 10a. Roles and branch ownership
| Role | Name | Primary (protected) | Branch work |
|---|---|---|---|
| **P1: Competition, evaluation & submissions** | ______ | Challenge analysis, M0/M1, evaluation package, **all submissions**, submission log, eligibility checks, ranking, ensemble decision | none required. May run cheap jobs only if they never delay a submission. |
| **P2: Primary fine-tuning** | ______ | Main GPU experiments | **B1** fine-tuned CNN. Takes **B3** if P3 is overloaded. |
| **P3: Frozen features & alternative architecture** | ______ | GPU/CPU experiments | **B2** frozen features + classifier (fast, starts first), then **B3** alternative architecture / ViT |
| **P4: Data integrity, error analysis & pitch** | ______ | Data checks, leakage evidence, error analysis, visuals, **pitch**, backup submitter | **B4** physical features + ML **only when practical** (CPU, ≤ 30 min of work, never at the cost of data checks or the pitch) |

**Branch B4 is optional.** It's dropped first if time or people are short. **No one trains at the expense of their primary duty.**

**3 people:** P1 = competition, evaluation, submissions (+ B2 if cheap). P2 = B1, then B3 if time allows. P3 = data integrity + pitch (+ B4 only if trivial). Expect 2–3 eligible candidates.
**5 people:** P5 owns **B3** on its own GPU, P3 keeps B2, P4 stays fully on data and the pitch (B4 optional). A 6th person: deep integrity checks + visuals. A domain expert pairs with P4.

**Avoiding duplicate experiments:** before starting any run, **claim it** in `#results` (`CLAIM P3 B3 vit_small 224 lr1e-4`). P1 keeps the claim list. Nobody starts an already-claimed configuration.

### 10b. What can start before the split freeze, and what must wait
| ✅ Before the freeze (any time after 13:25) | ⏳ Only after the freeze (~13:50) |
|---|---|
| Environment, GPU access, package installs | Any training whose score will be compared |
| Loading pretrained models, measuring speed and memory | Hyperparameter choices based on validation |
| Looking at images, preprocessing design (masking, resizing) | Frozen-feature classifier fitting + evaluation |
| Caching resized images | Fine-tuning runs, early stopping |
| Writing the submission routine (P1) | Model comparison, top-three decisions |
| Feature extraction for **all** images (it doesn't depend on the split) | Fitting anything on "train" vs. "validation" |

### 10c. Experiment artifact contract (required for eligibility)
Saved in the shared folder under a unique run name `<person>_<branch>_<change>_<v>`:

| # | Artifact | Practical form |
|---|---|---|
| 1 | Architecture + **exact pretrained checkpoint name** | text in summary |
| 2 | Training configuration + hyperparameters | config file |
| 3 | Class mapping + dataset version + **split ID** | in config |
| 4 | Preprocessing + augmentation + test-time augmentation | in config |
| 5 | Best checkpoint (or fitted classifier) | file |
| 6 | Training history | small table |
| 7 | Official metric + accuracy + macro-F1 + per-class metrics | small table |
| 8 | **Validation probabilities in the shared order** | array file |
| 9 | Test probabilities (once available) | array file |
| 10 | Inference time (full test set) + model size | numbers in summary |
| 11 | One-line summary: what changed, result, observation | text |

### 10d. Handover process (every finished run)
0. Owner **claimed** the run before starting (section 10a).
1. Owner saves the artifacts.
2. Owner posts one line in `#results`: `P2_cnnA_lr_v2 | official 0.812 | +0.015 vs v1 | split S1 | class X↔Y confused | artifacts ✅`.
3. P1 checks the artifacts and adds the run to the selection table (section 13).
4. P1 replies "eligible ✅" or "missing: …". Only eligible runs count.

---

## 11. Experiment cards (⏳ re-ordered at step 10)

**Run stages:** screening (decides whether to continue) → eligible candidate (full evaluation + artifacts) → final (selected at 16:45).

| Card | Branch / experiment | Owner | Conditions | Screening (14:05–14:45) | Full evaluation (14:45–16:15) | Stop if | Next decision |
|---|---|---|---|---|---|---|---|
| E0 | Trivial submission (M0) | P1 | data access | — | — | — | proceed |
| **B1** | **Fine-tuned CNN** | P2 | P-a ✅, GPU | 1–2 pretrained architectures, short runs, moderate input, time per epoch measured | iterate one change at a time: LR → resolution (if justified) → class weighting (if imbalanced) → TTA (if justified) | screening run > 25 min, or 2 changes without gain, or a run > 45 min | best version → eligible candidate |
| **B2** | **Frozen pretrained features + classifier** | P3 | P-a ✅ (GPU helpful) | 1–2 feature extractors + linear classifier. **Usually the M1 submission.** | regularization tuning, rotation-averaged features (if justified) | extraction too slow → smaller model/input | strong → candidate. Weak → one other extractor, then stop. |
| **B3** | **Alternative architecture / vision transformer** | P3 (P2 if P3 is busy, P5 if present) | P-a ✅, GPU, ≥ 2 h left at start | one short run | as B1 | redundant and weaker than B1 beyond noise, or a run > 45 min | candidate, or drop |
| **B4** *(optional)* | **Physical features + gradient boosting** | P4 (only when practical) | none (mandatory if P-a ❌) | features + model in ≤ 30 min | light tuning only | > 30 min of work, or it competes with data checks or the pitch | candidate (explainable, often complementary) or pitch material only |
| E6 | Optional: second fold for top candidates | owner | small data, time | — | variance estimate | after 16:15 | informs ranking |
| E7 | Optional advanced: weight averaging of compatible checkpoints | P2 | same architecture + pretrained start + settings, spare time | — | vs. prediction ensemble | any complexity | usually skip |
| E8 | Optional: full-data retrain of the final model | P1/P2 | **final submission already accepted**, runtime fits before 17:15 | — | can't be validated, so the recipe must be stable | anything late | submit only if done and verified |

**Parallelism:** B2 and B4 (CPU-friendly) run alongside B1 and B3 (GPU). **At most one running GPU job per person.**
**Mandatory:** E0, B1 or B2 (whichever is permitted). **Optional/alternatives:** B3, B4, E6, E7, E8.

## 12. Compute and checkpointing

| Resource | Status | Use |
|---|---|---|
| Nebius GPU | ⏳ announced, **unconfirmed** | Primary, once confirmed |
| Colab GPU | Backup (quotas, disconnects) | Training if Nebius is delayed |
| Laptops (CPU) | Confirmed | Data checks, feature models on small data, analysis, slides |
| Claude credits | Announced | Coding/debugging assistant |

**Checkpointing (every training run):** save locally → copy to persistent storage → **verify** the copy (exists, size matches) before counting the epoch as saved.
Keep **best** (official metric), **latest** (every epoch) and a **periodic backup** (~every 20 min).
Resumable state: weights, optimizer, scheduler, mixed-precision scaler (if used), epoch, best score, random states, config, class mapping, split ID.
**Test resuming once early.** Drive writes aren't instantaneous. Never assume GPU access before step 8 confirms it.

---

## 13. Final selection and ensemble (16:15–17:30)

### 13a. Selection table (P1 maintains it, P4 cross-checks)
| Run | Branch | Official val metric | ± noise | Accuracy | Macro-F1 | Weakest class | Inference time | Size | Disagreement with best | Ensemble gain | Eligible |
|---|---|---|---|---|---|---|---|---|---|---|---|
| | | | | | | | | | | | |

**16:15: top-three ranking:**
1. Rank all eligible candidates by the official validation metric.
2. Where differences are within noise, prefer the more stable run (consistent across epochs/folds) and the simpler model.
3. The top three are the **three strongest individual models**, even if two come from the same branch. Others stay as alternatives.

### 13b. Ensemble decision procedure (16:45)
1. **Compatibility checks:**
   - identical validation ids and order
   - identical class order
   - finite, valid probabilities
   - compatible preprocessing and output semantics
   - same split ID
2. **Is averaging appropriate for the metric?** For label-based metrics (accuracy, F1), averaging probabilities and taking the top class is standard. For multi-label, thresholds must be re-tuned. For rank or probability metrics, check calibration.
3. Evaluate on validation with the official metric:
   - **best single**
   - **every 2-model equal-weight average** of the top three
   - the **3-model equal-weight average**

   If two of the top three are near-duplicates (high agreement, no gain together), **one model from outside the top three** with clear complementarity may replace one ensemble member. It must be eligible and still evaluated on the same validation set.
4. **Choose the simplest option whose gain over the best single model exceeds the noise estimate.** Otherwise choose the best single model.
5. Weighted averaging only with clear validation evidence, and never fine-grained weight tuning on a small validation set.

**All outcomes are acceptable:** best single · two-model · three-model · and the remaining top-three models stay available as alternatives.
**Never pick a complicated ensemble just because it has three models.**

### 13c. Submission timing
- **≤ 17:00:** the current best eligible strategy is submitted (if not already).
- **≤ 17:30:** the final strategy is submitted, **accepted** and logged (M4).
- **17:30–17:45:** only safe tweaks, and only if M4 is done (e.g. test-time augmentation confirmed on validation). Otherwise nothing.
- **Optional full-data retrain (E8)** never replaces an accepted submission unless it's finished and verified before 17:30.

---

## 14. Final submission checklist (P1, with P4 cross-checking)

- [ ] The final strategy is recorded in the selection table, with complete artifacts for every member model
- [ ] Test predictions use the **same preprocessing and test-time augmentation** as validation
- [ ] Ids complete and correct. Row count correct.
- [ ] Format, columns, label spelling or probability format exactly as specified
- [ ] Prediction class distribution plausible (compare with the training distribution)
- [ ] Submitted via the official procedure. **Acceptance confirmed.**
- [ ] Submission log updated (time, strategy, validation score, platform score)
- [ ] If the platform requires choosing the final submission: it matches our decision
- [ ] A backup copy of the final file + artifacts is in persistent storage

---

## 15. Timeline and decision gates

| Time | P1 · Competition & evaluation | P2 · B1 (+B3) | P3 · B2 → B3 | P4 · Data, B4 (opt.) & pitch |
|---|---|---|---|---|
| 12:00–12:40 | check in · T1–T7 | check in · compute access | check in · environment | check in · T1–T7 |
| 12:40–12:55 | registration, roles, re-read sections 4–6 | | | |
| 13:00–13:25 | **challenge analysis** steps 1–6, 9–10 | step 8 compute | data access | step 7 permissions · template |
| 13:25–13:50 | M0 routine + split proposal | pre-split prep (section 10b) | pre-split prep, feature extraction | **rapid data checks** |
| **13:50** | 🔒 **split + evaluation package frozen** | | | |
| 13:50–14:05 | **M0 accepted** | B1 screening starts | B2 fitting | B4 setup (if practical), deep checks |
| 14:05–14:45 | M1 submission (usually B2), claim list, selection table | B1 screening | B2 variants → B3 short run | near-duplicate/shortcut checks (+ B4 if practical) |
| **14:45** | 🗣 **sync 1: continue/drop each branch** (M2) | | | |
| 14:45–16:15 | eligibility checks, ranking, best-so-far submissions | B1 full evaluation | B2 / B3 full evaluation | error analysis · pitch storyline (+ B4 light tuning) |
| 15:30 | 🗣 **sync 2:** status, stop non-improving work | | | |
| **16:15** | 🗣 **sync 3: top-three ranking** (M3), stop new experiments | finish artifacts + test probabilities | finish artifacts + test probabilities | slides draft |
| 16:45 | **ensemble decision** (section 13b) | support | support | visuals from the selected models |
| 16:45–17:30 | **final submission + checklist** (M4) | test inference support | test inference support | **pitch only from 17:15** |
| 17:30–17:45 | optional safe tweak only if M4 is done | | | rehearsal 1 |
| **17:45–18:30** | 🔒 **freeze:** verify, prepare technical Q&A | pitch feedback | pitch feedback | rehearsals 2–3 (M5) |
| 18:45 | | | | 🎤 pitch |

| Gate | Condition | Action |
|---|---|---|
| **G1 · 14:05** | M0 not accepted | Everyone helps P1 |
| **G2 · 14:45** | No learned model submitted | Submit the best working model. Drop one screening candidate. |
| **G3 · any time** | An experiment hits its stop condition (section 11) | Stop or simplify it |
| **G4 · 14:45** | B1 doesn't beat B2 in screening | B2/B3 get priority. B1 gets one more targeted try. |
| **G5 · any time** | Strong validation/leaderboard disagreement | Investigate with evidence (section 8e). Selection stays validation-based. |
| **G6 · 16:15** | Fewer than three eligible candidates | Rank and combine what's eligible. No last-minute new models. |
| **G7 · 16:45** | No ensemble beats the best single model beyond noise | Submit the best single model |
| **G8 · 17:45** | Freeze | Verification and pitch only |

---

## 16. Pitch (evidence-based, 2 minutes)

| # | Slide | Content | Time |
|---|---|---|---|
| 1 | Why clouds matter | Solar power, forecasting, Earth observation | 15 s |
| 2 | What we built | Four branches → top three → final strategy (the workflow diagram). Official validation + leaderboard result. | 20 s |
| 3 | **Our insight** | One finding backed by evidence: real images, validation numbers, before/after | 40 s |
| 4 | What's hard | Confusion matrix + example mistakes. Genuinely ambiguous classes. | 25 s |
| 5 | What's next | A realistic next step | 20 s |

**Evidence rules:** every claim is backed by our validation results or real images. **Grad-CAM shows where the model's attention concentrates. It doesn't prove physical understanding.**
**One strong visual:** a chronological **"Day in the Sky"** prediction timeline *if suitable timestamps exist*. Otherwise, a gallery of correct vs. incorrect predictions.
"Our three models disagree mostly on X vs. Y" is a strong, honest story if the data shows it.

---

## 17. Risks and mitigations

| Risk | Mitigation |
|---|---|
| No valid submission early | Foundations block, M0 owner, G1 |
| Team composition changes | Section 3, role variants for 3/4/5+ |
| Misread task, metric, format or permissions | Section 4, four permission questions |
| Leaky or unrepresentative validation | Sections 8b–8d, evidence-based investigation |
| Ensemble of near-identical models | Complementarity check, outside-top-three substitution (section 13b) |
| Duplicate work between teammates | Experiment claiming (section 10a) |
| Overfitting a small validation set | Noise estimate, equal weights, limited variants (section 9f) |
| Compute delayed | Confirmed vs. backup table, CPU-feasible candidates |
| Lost progress | Verified checkpointing |
| Late final retrain breaks things | E8 optional, never replaces an accepted submission |
| Pitch unrehearsed | P4 on pitch only from 17:15, freeze at 17:45 |
| Shortcut learning | Section 9d checks, careful pitch wording |

---

## 18. Unresolved questions (ask at the event)

**12:00, team:** T1–T7 (section 3).
**13:00, challenge:**
1. Exact target. One or several labels? How were labels created?
2. Data format, size. **Official split?** Extra data (metadata, measurements, unlabeled)?
3. **Official metric** and how it's computed
4. **Submission format and procedure**, limits, public/private scoring, final-submission choice rule
5. **Permissions:** P-a pretrained weights · P-b external labeled data · P-c external unlabeled data · P-d external APIs/hosted models
6. Timestamps/sessions? Are test images from different days or periods?
7. **Compute:** exact Nebius access and timing
8. Pitch criteria, special prizes
9. For the lab: which classes do experts find hardest to distinguish?

---

## 19. Challenge facts template (fill in at 13:00 → v3.4)

| Item | Official answer |
|---|---|
| Team rules (size, registration, submitter) | |
| Prediction target / task type | |
| Classes (names, count, mapping) | |
| Training data (count, format, label source) | |
| Test data (count, format) | |
| Official split? | |
| Extra data | |
| Image format / resolution / fisheye? | |
| Timestamps / sessions? | |
| **Official metric** | |
| **Submission format, procedure, limits, public/private, final choice** | |
| Permissions P-a / P-b / P-c / P-d | |
| Confirmed compute | |
| Pitch criteria / prizes | |
| Surprises | |

**Merge checklist (by 13:25):** assumptions ✅/❌ · scenario · size regime (section 9a) · split rule (section 8b) · **output contract** (section 8e) · metric code owner · roles for the actual team size ·
which branches run (B1–B4) · version → v3.4.

---

## 20. Prompts for AI reviewers

**Plan review:**
```text
Review this 5-hour hackathon plan (cloud-type classification from all-sky images; details revealed at start).
Focus on Target A: four candidate branches, ranking the top three individual models, and choosing the best validated single or ensemble submission.
List the 5 most important weaknesses, contradictions or risky assumptions, with concrete fixes.
Do not redesign the plan, add software architecture or invent dataset facts. Keep it short.
[PASTE PLAN]
```

**13:00 merge:**
```text
Here is our plan and the official challenge information. Within 10 minutes we must decide:
(1) confirmed/wrong assumptions incl. permissions P-a..P-d, (2) task scenario, (3) re-ordered experiment cards
for a team of [N], (4) the split rule, (5) new risks. Be brief and actionable.
[PASTE PLAN] [PASTE OFFICIAL INFO]
```

---

## Appendix

**Prepared tools (optional):** a draft notebook exists from earlier preparation. It's adopted only if it fits v3.4. **If they conflict, the plan wins.**
**Learning goals:** watch the train/validation gap, the effect of the split choice, frozen vs. fine-tuned vs. data size, whether combinations beat single models, and what the error analysis shows.
*"How do I know this score is real?"* comes before *"How do I make it higher?"*


#   S k y V i s i o n  
 #   S k y V i s i o n  
 