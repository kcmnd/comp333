# Stage 5: Testing (final model on the fixed test set)

Produced by `uv run python -m steam_success.claude.run_all --stages 5` (`src/steam_success/claude/stage5_testing.py`).
The final model was fitted **once** on the full training split (65,033 games) and scored **once** on the fixed
test split (16,259 games, `data/splits/test_appids.csv`).

**What the final model is:**
- Data: stage 1 cleaning and stage 2 transformation.
- Features: stage 3 feature set A, 60 features.
- Model: tuned HistGradientBoosting from stage 4 (`hgb_rs_00`), threshold **0.764**.

Every choice, including the threshold, was made with training-split cross-validation before this stage.

## 1. Final metrics

| Model (all on the same 16,259 test games) | threshold | **F1** (95% CI) | **Precision** (95% CI) | **Recall** (95% CI) | Accuracy | ROC-AUC | AP |
|---|---|---|---|---|---|---|---|
| Baseline (raw data, HGB default) | 0.5 | 0.7655 [0.752, 0.779] | 0.870 [0.855, 0.885] | 0.683 [0.664, 0.702] | 0.937 | 0.923 | 0.835 |
| After cleaning | 0.5 | 0.7645 [0.750, 0.778] | 0.866 | 0.685 | 0.937 | 0.927 | 0.838 |
| After transformation | 0.5 | 0.7897 [0.776, 0.802] | 0.877 | 0.718 | 0.943 | 0.966 | 0.886 |
| After feature selection (A, k = 60) | 0.5 | 0.7915 [0.778, 0.804] | 0.880 | 0.719 | 0.943 | 0.965 | 0.884 |
| **Final model (tuned HGB)** | **0.764** | **0.7940 [0.781, 0.806]** | **0.836 [0.820, 0.850]** | **0.756 [0.739, 0.773]** | **0.941** | **0.966** | **0.884** |
| Final model at the default 0.5 (reference) | 0.5 | 0.7606 | 0.675 | 0.871 | 0.918 | 0.966 | 0.884 |

The confidence intervals are percentile intervals from a paired bootstrap of the test rows (2,000 resamples).
Paired differences in F1 (`stage5_bootstrap_deltas.csv`):

| Comparison | ΔF1 | 95% CI | P(Δ ≤ 0) |
|---|---|---|---|
| Final model − baseline | **+0.0285** | [+0.019, +0.038] | 0.000 |
| Feature selection step − baseline (preparation steps only) | +0.0261 | [+0.017, +0.035] | 0.000 |
| Final model − feature selection step (tuning + threshold) | +0.0023 | [−0.005, +0.010] | 0.26 |

**Confusion matrix** at threshold 0.764 (`figures/stage5_confusion_matrix.png`):

|  | Predicted unsuccessful | Predicted successful |
|---|---|---|
| **Actually unsuccessful** (13,815) | 13,452 TN (97.4%) | **363 FP** (2.6%) |
| **Actually successful** (2,444) | **596 FN** (24.4%) | 1,848 TP (75.6%) |

**How to read these:**
- The data preparation steps are what improve the model: +0.026 F1 over the baseline, and the CI excludes 0.
- Modelling adds +0.002 more on the test set, which is **not significant**. Stage 4 predicted this: CV showed a +0.003 gain, which is smaller than the test set's sampling error.
- What modelling does change is the **balance between precision and recall**. The tuned threshold gives up about 4 points of precision (0.880 → 0.836) to gain 4 points of recall (0.719 → 0.756).
- The model still misses about 1 in 4 successful games, but only 2.6% of unsuccessful games are flagged as successful.

## 2. Overfitting and threshold checks

- **Fit on training data vs CV vs test:**
  - F1 on the training data it was fitted on: 0.853
  - stage 4 cross-validated F1: 0.7946
  - test F1: **0.7940**

  The test score matches the CV estimate. Tuning did not overfit the CV folds, and the CV folds were not optimistic. The in-sample score is higher, as it always is for boosted trees.
- **Threshold sensitivity** (`figures/stage5_threshold_curve.png`): on the test set, F1 is flat between thresholds 0.6 and 0.85 (0.777–0.795).
  - With hindsight, the best test threshold is 0.72, which gives F1 0.7945.
  - The threshold chosen from CV, 0.764, gives 0.7940, which is 0.0005 lower.
  - The CV threshold was not changed after seeing the test set.

## 3. Leakage audit (`stage5_sanity_checks.json`)

| Check | Result |
|---|---|
| Label-derived columns among the features | none |
| appid overlap between training and test | 0 |
| Test set is exactly the fixed split; labels equal the Phase One labels | yes / yes |
| Zenodo reviews used that were written after the 2025-03-13 snapshot | 0 (latest review used: 2025-03-12 23:53) |
| Developer target encoding on test rows equals a table built from training rows only | yes |
| Any single feature with test ROC-AUC ≥ 0.95 | no (highest: `log_negative` 0.903, `log_positive` 0.902) |
| Test games whose name also appears in training (editions and re-releases) | 511. F1 on these is **0.654**, against 0.797 on the rest, so near-duplicates make prediction harder, not easier. |

**Shuffled-label check:** the training labels were randomly permuted and the whole pipeline (stage 2, stage 3 and the model) was refitted. Results, in `stage5_shuffled_labels_seeds.csv` and `stage5_shuffled_labels_diagnosis.csv`:
- **F1 never beats a trivial classifier.** Across 6 shuffle seeds, the F1 at the chosen threshold is 0.000 every time; nothing gets predicted successful. Even at the best threshold picked with hindsight, the maximum F1 is 0.255–0.260, below the 0.261 that predicting "successful" for every game would get.
- **Test AUC is 0.40–0.49 (mean 0.45)**, so it sits slightly *below* chance rather than scattering around it. I investigated this:
  - Default HGB on shuffled labels scatters on both sides (0.45–0.58, mean 0.51), with or without the developer/publisher target encoding.
  - Removing the target encoding from the tuned model does not remove the tendency (mean 0.47).
  - The wide spread in both directions comes from a model trained on noise that splits on a few very strong features (the review counts). Its random ranking is then correlated with the real label, in a random direction.
  - The tendency to land below 0.5 is specific to the tuned configuration (balanced class weights, feature subsampling). **Its exact cause is not established.**
  - It does not indicate leakage. Leakage would push AUC *above* 0.5, and no shuffled model shows any skill.

## 4. Error analysis

The full per-game test predictions are in `data/processed/claude/stage5_test_predictions_detailed.parquet`; the breakdowns are in `stage5_error_breakdown.csv`.

### Where the errors are
- **Most errors are at the 50,000-owner boundary.** 283 of the 363 false positives (78%) are labelled `20,000–50,000`, the bin just below the threshold. 447 of the 596 false negatives (75%) are labelled `50,000–100,000`, the bin just above it.
  - Half of the successful games in the `50,000–100,000` bin are missed (48.6%). In `200,000–500,000` only 5.3% are missed, and above 500,000 almost none.
  - SteamSpy's owner figures are estimated ranges, so a one-bin error in the estimate flips the label. The model cannot do better than the label is accurate.
- **Review count decides most errors.**
  - Successful games with fewer than 50 reviews are almost always missed: 271 of 297, or 91%.
  - Unsuccessful games with 1,000–5,000 reviews are usually flagged: 65 of 98, or 66%.
- **Release year:**
  - Recent successful games are missed more often: 30–40% for 2019–2024 releases, against 17% for 2015–2018.
  - Old unsuccessful games are flagged more often: 16% for releases up to 2014, against 0.7–5% later.
  - A plausible explanation is that reviews per owner change with a game's age and over Steam's history; this was not tested.
- Free and paid games miss successful games at similar rates (22% vs 25%), but free games are flagged as successful more often (5.5% vs 2.4% of unsuccessful games).

### Concrete examples (`stage5_errors_fp.csv`, `stage5_errors_fn.csv`)

"Drivers" are a simple local explanation. Each of the 60 features is replaced, one at a time, by its training median, and the change in P(successful) is recorded. A positive number means the feature's actual value pushed the prediction towards "successful".

**False positives: predicted successful, labelled unsuccessful (the 10 most confident are all in the 20k–50k bin)**

| Game (appid) | Released | Label (owners) | P(success) | Reviews | Peak CCU | Main drivers |
|---|---|---|---|---|---|---|
| Project: Gorgon (342940) | 2018 | 20k–50k | 0.998 | 2,348 | 126 | log_negative +0.10, log_positive +0.06 |
| METAL GEAR SOLID 2 – Master Collection (2131640) | 2023 | 20k–50k | 0.996 | 2,144 | 62 | log_positive +0.15, log_negative +0.09 |
| Avatar: Frontiers of Pandora (2840770) | 2024 | 20k–50k | 0.996 | 3,165 | 1,113 | log_negative +0.37, log_positive +0.21 |
| Beat Hazard 2 (618740) | 2019 | 20k–50k | 0.993 | 2,195 | 0 | log_positive +0.37, log_negative +0.22 |
| Sabbat of the Witch (888790) | 2018 | 20k–50k | 0.993 | 2,492 | 8 | log_positive +0.29, log_negative +0.16 |
| Secret Ponchos (265750) | 2015 | 20k–50k | 0.990 | 1,314 | 0 | log_negative +0.47, log_positive +0.14 |
| *Borderline:* Nyctophobia: Fear the Dark (2678230) | 2024 | 0–20k | 0.766 | 4 | 0 | log_tag_votes_max +0.71, tag_indie +0.28 |

Why these were missed:
- All of the confident false positives have **1,300–3,200 reviews**. Successful training games usually have about 130 owners per review, so that many reviews implies at least 100,000 owners.
- Their labels imply 6–38 owners per review, an unusually engaged audience. Either:
  - SteamSpy's estimate is too low or lagging. Avatar, for example, is a 2024 AAA game with a peak of 1,113 concurrent players and a 20k–50k owner label.
  - Or the game has a small, very vocal audience, as an MMO (Project: Gorgon) or a visual novel (Sabbat of the Witch) might.
- We **cannot verify** which, because we have no independent sales data. These look more like label noise than model mistakes, and the model's confidence is consistent with all the other evidence it has.
- The borderline false positive is a different kind of error: very few reviews, but unusually high tag-vote counts pushed it over the threshold.

**False negatives: predicted unsuccessful, labelled successful**

| Game (appid) | Released | Label (owners) | P(success) | Reviews | Recommendations | Peak CCU | Price |
|---|---|---|---|---|---|---|---|
| Barbie Project Friendship (2478330) | 2024 | 100k–200k | 0.003 | 15 | 0 | 1 | $39.99 |
| Lazy Climbers (2814950) | 2025 | 50k–100k | 0.005 | 33 | 0 | 0 | $3.99 |
| Nofrills Solitaire (1342270) | 2020 | 50k–100k | 0.013 | 11 | 0 | 2 | $1.99 |
| Zombie Birds First Encounter Halloween (521110) | 2016 | 50k–100k | 0.015 | 1 | 0 | 0 | $6.99 |
| Drift racing car (2143770) | 2022 | 200k–500k | 0.017 | 151 | 147 | 0 | $1.99 |
| PhotoVidShow (909460) | 2018 | 50k–100k | 0.019 | 13 | 0 | 0 | free |
| *Borderline:* Mechs V Kaijus – Tower Defense (809540) | 2022 | 50k–100k | 0.763 | 499 | 469 | 3 | $12.99 |

Why these were missed:
- Every confident false negative has **essentially no engagement**: 1–151 reviews, zero recommendations, and zero or one concurrent players. Yet each is labelled 50,000–500,000 owners, which implies roughly 1,300 to more than 50,000 owners per review, far outside the normal range.
- Plausible explanations are ownership without play (bundles, giveaways, keys, free software such as PhotoVidShow) or an overestimate by SteamSpy. Neither can be checked with our data.
- The local drivers are all close to 0. No single feature is responsible; every popularity signal agrees that the game is small, so changing one of them can't flip the prediction.
- With these features this kind of error can't be fixed. It would need data on bundles or giveaways.
- The borderline false negatives (about 500 reviews, P ≈ 0.76) are ordinary boundary cases, just below the threshold.

**What the errors tell us:** the model has learned "reviews and engagement → owners" well. Its errors are games where SteamSpy's owner estimate doesn't follow that relationship. Some of those are probably label noise from an unverified, model-based estimate. Others are real ownership without engagement, which public signals can't capture.

## 5. Supplementary: popularity dependence with the final configuration

The same tuned HGB settings were applied to each feature set. Each threshold was chosen by CV on that feature set's own out-of-fold predictions (`stage5_supplementary_variants.csv`).

| Feature set | CV F1 (cross-fitted thr) | Test F1 | Test precision | Test recall | Test ROC-AUC |
|---|---|---|---|---|---|
| **A (main)** | 0.795 | **0.794** | 0.836 | 0.756 | 0.966 |
| B: no review volume | 0.740 | 0.746 | 0.742 | 0.750 | 0.951 |
| C: no popularity indicators | 0.674 | 0.673 | 0.673 | 0.674 | 0.922 |

The final configuration improves B and C by about 0.012–0.017 CV F1 over stage 3's default HGB. The order and the gaps stay the same: popularity indicators are worth about +0.12 F1. See §5 of `stage3_popularity_findings.md` for why A is kept.
