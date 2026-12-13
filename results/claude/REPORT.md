# Phase Two report (Claude track): Steam game success prediction

**Task:** binary classification. A game is *successful* if SteamSpy's estimated owners are at least 50,000; 15.03% of the 81,292 labelled games are.
**Main metric:** binary **F1** on the successful class, always measured on the fixed test set `data/splits/test_appids.csv` (16,259 games) with `steam_success.evaluate.scores`. Precision and recall are reported with it.
**Code:** `src/steam_success/claude/`, one module per stage. **Notebook:** `notebooks/claude/phase2_final_pipeline.ipynb`. **Detailed stage reports:** `stage3_popularity_findings.md`, `stage4_modeling.md`, `stage5_testing.md`.

This report covers the pipeline built with Claude: data preparation, modeling and testing. The team runs the direct LLM prediction (requirements §3) and the two-LLM comparison separately. The notebook has a cell that scores direct-prediction files on the same test set with the same metric.

## 1. Summary

| | Test F1 | Precision | Recall |
|---|---|---|---|
| Baseline (raw data, default HGB) | 0.7655 | 0.870 | 0.683 |
| After cleaning | 0.7645 | 0.866 | 0.685 |
| After transformation | 0.7897 | 0.877 | 0.718 |
| After feature selection (feature set A, 60 features) | 0.7915 | 0.880 | 0.719 |
| **Final model** (tuned HGB, threshold 0.764) | **0.7940** [95% CI 0.781–0.806] | **0.836** | **0.756** |

- **Gain over the baseline:** the final model gains **+0.029 F1** (paired bootstrap 95% CI +0.019 to +0.038). Nearly all of it comes from the **transformation** step.
- **Cleaning** doesn't change F1. Its value is correctness: it removes data from the test rows that had leaked into the outlier step, and drops rows whose label is missing.
- **Model tuning** adds +0.002, which is within noise on the test set. What it changes is the balance, trading precision for recall.
- **Generalisation:** the test F1 (0.794) matches the cross-validated estimate made before the test set was touched (0.795).
- **Dependence on popularity:** the model depends heavily on popularity indicators. Without them, F1 falls to about 0.67 (§5). The team kept them on purpose (§5.3).

### Improvement table (required format; `improvement_table.csv`)

Test F1 on the fixed test set. Each step is cumulative, and the baseline is the same model on the raw data.

| Data preparation step | Model | Baseline score | New score | Delta (New − Baseline) |
|---|---|---|---|---|
| Cleaning | **HGB (main)** | 0.7655 | 0.7645 | −0.0010 |
| Transformation | **HGB (main)** | 0.7655 | 0.7897 | **+0.0242** |
| Feature selection | **HGB (main)** | 0.7655 | 0.7915 | **+0.0260** |
| Cleaning | LR | 0.7227 | 0.6633 | −0.0594 |
| Transformation | LR | 0.7227 | 0.7682 | +0.0455 |
| Feature selection | LR | 0.7227 | 0.7632 | +0.0405 |
| Cleaning | RF | 0.7583 | 0.7583 | 0.0000 |
| Transformation | RF | 0.7583 | 0.7810 | +0.0227 |
| Feature selection | RF | 0.7583 | 0.7801 | +0.0218 |

The final model (stage 4: tuned HGB, threshold 0.764) reaches **0.7940, +0.0285 over the HGB baseline**.
LR numbers before the transformation step are reproducible only to about ±0.01 (see stage 0).

## 2. Ground rules used in every stage

1. **One fixed test set and one metric.** Every reported score uses the same 16,259 test appids. Test rows are never removed, re-labelled or used for fitting; the code checks this (`StageData.check`).
2. **Every decision is made on training data only**, using 5-fold stratified CV on the 65,033 training games (seed 42; the same folds in every stage, and the code checks this). These decisions include:
   - which cleaning sub-steps to keep
   - which transformations to keep
   - the number of features k
   - the model, its hyper-parameters, and the threshold

   The test set is only used for reporting, and the final model is scored on it once.
3. **Fixed models for the improvement table.** The same three models are refitted after every preparation step, so the changes in F1 measure the data, not the model:
   - HistGradientBoosting (HGB, main model)
   - LogisticRegression
   - RandomForest
4. **Nothing learned from data comes from test rows.** Quantiles, scalers, top-k categories, frequencies and target encodings are learned inside the featurizer from the training rows, or from the training folds inside CV.
5. **The Phase One code is reused, not modified.** `steam_success.prep` (`clean_games`, `treat_outliers`, `clean_reviews`, `add_date_features`, `aggregate_reviews`, `join_reviews`) is imported as is. All new code lives in `src/steam_success/claude/`.
6. **Resource limits.** At most 4 of the 8 CPU cores, low priority (`nice`), and a 6 GB memory cap (`systemd-run`). Peak memory was about 2.2 GB.

## 3. Review of the Phase One implementation

| Phase One decision | Verdict | Evidence or reason |
|---|---|---|
| Drop the 13,656 `"0 - 0"` owner rows as missing labels | **Correct, now verified** | In the Kaggle scraper's code, `"0 - 0"` is the default written when SteamSpy returns nothing. All 13,656 rows have every SteamSpy field at those defaults (`owner_provenance_checks.md`). |
| Detect disguised missing values (-1, 0, `[]`); rebuild `num_reviews_total` from positive + negative | Correct, kept | |
| Don't impute with the class mean (it would leak the label) | Correct, kept | |
| F1 as the metric, because the classes are imbalanced | Correct, kept | |
| LEFT JOIN of the per-game review aggregates on `appid` | Correct, kept | |
| Winsorizing caps, min-max / z-score / decimal scaling, top-k encodings and developer/publisher frequencies **fitted on all rows, test rows included** | **Changed** | This leaks the test distribution into training. All of these are now fitted on training rows (stages 1e and 2). |
| Up to 6 representations of each numeric column (raw, `_w`, `log_`, `mm_`, `z_`, `dec_`) | **Changed** | Redundant, with ρ ≈ 1 between copies. Now there is one representation per variable. |
| Developer/publisher **label encoding** (arbitrary integer codes) | **Changed** | The codes have no order. Replaced by the developer/publisher's number of training games plus an out-of-fold target encoding (their "track record"). |
| `positive = negative = 0` treated as "no reviews" | **Fixed** (1d) | 2,870 labelled games have `num_reviews_total` > 0 (up to 124k) but zero positive and negative counts. The counts are now rebuilt from the total and the percentage positive. |
| Playtime = 0 kept as 0 hours | **Fixed** (1f) | 90% of games have 0, meaning SteamSpy has no data. It is now missing, plus a flag. |
| Every review in `reviews.csv` aggregated | **Fixed** (stage 2) | 41% of the reviews were written **after** the 2025-03-13 snapshot the labels come from, i.e. future information. Only reviews written on or before the snapshot are used now. |
| `rv_count` treated as a popularity measure | **Clarified** | The Zenodo sample keeps at most 100 reviews per game, so this is a sample size. |
| Editions and re-releases (e.g. Rainbow Six Siege ×4, Call of Duty Black Ops III ×3) | **Flagged** (1g) | They share one review pool but have separate owner counts. Only 70 rows are affected, and stage 3 filters the flags out as near-constant. |
| Information that was dropped: tag **vote counts**, screenshot/movie/package counts, language counts, description length, Metacritic score | **Recovered** as new features (2e) | +0.002 CV F1 (2d → 2e) |
| README: "owner estimates are commonly derived from review counts" | **Should be reworded** | Unverified for SteamSpy (§5.1). |
| Phase One report, dataset summary | Minor documentation error | The row counts of the two datasets are swapped: the Kaggle file has 94,948 rows and `reviews.csv` has 1,048,148. |

## 4. Stages and measured effects

### Stage 0: Baseline (`stage0_baseline.py`)

The baseline is the raw Kaggle table with its 23 numeric columns, untouched. Disguised missing values (-1, 0) are left in.

- The `"0 - 0"` rows are kept and labelled 0, as a naive analysis would do. Removing them is a *cleaning* decision, so it gets measured in stage 1.
- `reviews.csv` isn't used, because it can only be joined after aggregation, which is a transformation.
- The code checks that the test labels match the Phase One labels.

Baseline test F1: **HGB 0.7655, LR 0.7227, RF 0.7583**.

**Note on LR reproducibility.** The baseline LR works on raw, unscaled columns (values up to 8.6 million) and stops at its 1,000-iteration limit without converging. Its result therefore depends on numerical details such as the BLAS thread count: test F1 was 0.715, 0.725 and 0.723 with 1, 2 and 4 threads. Every LR number before the transformation step (baseline and stage 1) is reproducible only to about ±0.01. All saved results were produced with 4 threads. HGB (the main model) and RF are bit-for-bit reproducible. LR was kept unchanged so that the improvement-table comparison stays controlled.

### Stage 1: Cleaning (`stage1_cleaning.py`, `stage1_cleaning.csv`)

The sub-steps are cumulative. CV is 5-fold on the training split; HGB is the main model.

| Sub-step | CV F1 ± SE (HGB) | Test F1 HGB / LR / RF | Decision |
|---|---|---|---|
| 1a drop `"0 - 0"` rows (Phase One) | 0.7657 ± 0.003 | 0.764 / 0.700 / 0.756 | keep (labels are missing) |
| 1b null handling `prep.clean_games` (Phase One) | 0.7676 ± 0.002 | 0.764 / 0.713 / 0.756 | keep. Its two global statistics were checked to be identical when computed on training rows only. |
| 1c outliers `prep.treat_outliers` (Phase One) | 0.7669 ± 0.002 | 0.765 / 0.726 / 0.755 | keep the error fixes and flags |
| 1d recover hidden review counts | 0.7673 ± 0.003 | 0.760 / 0.709 / 0.754 | keep (data error) |
| 1e remove winsorized copies fitted on test rows | 0.7669 ± 0.003 | 0.760 / 0.667 / 0.759 | keep (leakage) |
| 1f playtime 0 → missing | 0.7678 ± 0.003 | 0.766 / 0.674 / 0.758 | keep |
| 1g flag edition duplicates | 0.7672 ± 0.003 | **0.7645 / 0.6633 / 0.7583** | keep (**chosen state**) |
| 1h exclude inconsistent rows from fitting | 0.7631 ± 0.003 | 0.763 / 0.730 / 0.754 | **rejected**: CV −0.004, more than 1 SE |

- For HGB, every sub-step is within about one standard error. Cleaning fixes errors and leakage; it doesn't add predictive signal.
- **Rejecting 1h:** these rows have label 0 but at least 2,000 reviews. The test set contains rows like them too, so removing them from training only takes away information the model needs.
- **LR drops** after 1e (0.726 → 0.667). The fixed baseline LR has no scaling, and the winsorized copies were the only bounded columns it could use. The transformation step brings it back (0.768).

### Stage 2: Transformation (`stage2_transformation.py`, `stage2_transformation.csv`)

| Sub-step (cumulative) | CV F1 ± SE | Test F1 HGB / LR / RF | Features |
|---|---|---|---|
| *Reference: Phase One prepared table, unchanged* | 0.7800 ± 0.004 | 0.775 / 0.733 / 0.774 | 188 |
| 2a dates (`prep.add_date_features`) | 0.7736 ± 0.004 | 0.776 / 0.680 / 0.771 | 36 |
| 2b reviews aggregated and LEFT JOINed, up to the snapshot only | 0.7745 ± 0.004 | 0.776 / 0.685 / 0.769 | 47 |
| 2c log1p, winsorizing and z-scores, all fitted on training rows | 0.7742 ± 0.004 | 0.774 / 0.758 / 0.770 | 47 |
| 2d genre, category (top 30) and tag (top 60) encodings, developer/publisher frequency | 0.7839 ± 0.003 | 0.787 / 0.758 / 0.780 | 173 |
| 2e new features (tag votes, media/language counts, review velocity, Wilson score, Metacritic) | 0.7860 ± 0.003 | 0.790 / 0.762 / 0.779 | 192 |
| 2f developer/publisher out-of-fold target encoding | **0.7888 ± 0.003** | **0.7897 / 0.7682 / 0.7810** | 194 |

- All sub-steps are kept.
- The largest gain comes from the categorical encodings: +0.010 CV.
- Scaling (2c) is what LR needs: 0.685 → 0.758.
- The train-only pipeline beats the Phase One table, which was fitted on all rows, by about +0.009 CV F1 and +0.014 test F1.

### Stage 3: Feature selection (`stage3_feature_selection.py`)

**Procedure:**
- **Filter:** remove near-constant columns (one value in at least 99.9% of rows) and one column from each pair with |Spearman ρ| ≥ 0.95.
- **Ranking:** rank the rest by HGB permutation importance (Δ average precision).
- **Choosing k:** keep the top k, with k chosen by 5-fold CV. The filter and ranking are re-learned inside each fold, so the scores aren't biased by the selection. The 1-SE rule picks the smallest k within one standard error of the best.

**Result for A:** k = **60** of 175 filtered features. CV F1 0.7882, against 0.7900 with all features; test F1 0.7915 (HGB), 0.7632 (LR), 0.7801 (RF).

Selection cuts the feature count by two thirds at no measurable cost. It doesn't raise F1.

### Stage 4: Modeling (`stage4_modeling.py`, `stage4_modeling.md`)

- **Candidates (41):** default HGB, 24 random-search HGB configurations, 8 LR, 8 RF and 2 averaging ensembles.
- **Matrices:** each candidate is scored on fold matrices where the feature selection was re-learned inside each fold.
- **Threshold:** each fold is scored with a threshold chosen on the other four folds (a "cross-fitted" threshold).
- **Guard against a lucky pick:** the leading configurations were re-validated on a fresh, independent 5-fold split.
- **Simplicity rule:** a more complex model or an ensemble must win by more than one paired standard error on both splits.

**Chosen:** HGB with learning_rate 0.119, 63 leaves, min_samples_leaf 50, L2 2.7, max_features 0.5, balanced class weights, early stopping, **threshold 0.764**.
- CV F1 is 0.7946 on split 1 and 0.7932 on split 2, against 0.7923 and 0.7898 for default HGB.
- Ensembles didn't help.
- The best configuration on split 1 didn't hold up on split 2, which shows why the re-validation was needed.

### Stage 5: Testing (`stage5_testing.py`, `stage5_testing.md`)

The final model was fitted once on the full training split and scored once on the test set. Results are in §1, and the confusion matrix is below.

|  | Predicted unsuccessful | Predicted successful |
|---|---|---|
| **Actually unsuccessful** (13,815) | 13,452 | **363 false positives** (2.6%) |
| **Actually successful** (2,444) | **596 false negatives** (24.4%) | 1,848 |

The threshold curve is flat: test F1 stays between 0.777 and 0.795 for thresholds 0.6–0.85.

## 5. Popularity indicators: findings and decision

### 5.1 Where the label comes from (verified vs unverified)

| Claim | Status |
|---|---|
| `estimated_owners` is SteamSpy's estimate; the Kaggle dataset was built with the *Steam Games Scraper* from the Steam API and SteamSpy | **Verified**: Kaggle metadata and the scraper's source code |
| `positive`, `negative`, `peak_ccu`, the playtime columns and `tags` come from **the same SteamSpy API response** as `estimated_owners` | **Verified**: scraper source, `AddSteamSpyData` |
| Since April 2018 SteamSpy estimates owners with an unpublished model; it no longer counts public profiles | **Verified**, secondary source (Engadget, 2018) |
| SteamSpy's owner estimates are **derived from review counts** | **Unverified.** No accessible source documents the model's inputs. |

**What our data shows:**
- The label is **not** a fixed multiple of the review count:
  - games with almost the same number of reviews span 6–7 owner bins
  - the implied owners per review ranges from 32 to 721 (5th–95th percentile)
  - in 6.6% of game pairs where one has at least twice the reviews of the other, it is in a *lower* owner bin
- Review count is still the strongest single correlate of the label (Spearman 0.59).

### 5.2 How much comes from game characteristics vs existing popularity

The selection procedure was applied separately to three feature sets, all on the same CV folds:

| Feature set | What's removed | CV F1 (stage 3, default HGB) | CV / test F1 (final configuration) |
|---|---|---|---|
| **A, all features (main)** | nothing | 0.788 | 0.795 / **0.794** |
| B, no review volume | 13 review-count features and anything derived from them | 0.728 (paired Δ −0.060 ± 0.002) | 0.740 / 0.746 |
| C, no popularity | B, plus peak CCU, SteamSpy playtime, tag-vote counts, helpful votes | 0.657 (Δ −0.131 ± 0.005) | 0.674 / 0.673 |

Every excluded feature, and the reason it was excluded, is in `stage3_feature_groups.csv`.

- Game characteristics alone (C) still reach ROC-AUC 0.92 and keep about 75% of A's improvement over a trivial classifier.
- The strongest characteristics are time on the market, the publisher's track record, price, language count and DLC count.
- **Popularity indicators add about +0.12–0.13 F1.**
- When review counts are removed, the model switches to other popularity measures: peak CCU and tag votes become B's top features.
- Two of C's top features turned out to be popularity effects as well:
  - "has no tags" means SteamSpy returned no data
  - trading cards are only granted to games that meet Valve's player-engagement thresholds

  Removing both changed CV F1 by only −0.003 (variant C2).

### 5.3 Decision: keep feature set A

Claude leaned towards C. **The team chose A**, for these reasons:

1. **The task allows it.** The Phase One task is to predict success "based on its characteristics and available historical data", and it names "player reviews, ratings" among the factors to analyse. The task classifies games already on the store; it isn't a pre-launch forecast.
2. **No leakage.** No feature is computed from the label, and everything is available at the snapshot date: reviews written after the snapshot are excluded, and everything learned from data is fitted on training rows. The leakage audit in §6 checks this.
3. **The goal is maximum F1 without overfitting,** and A gives the highest F1 with a stable CV-to-test match.
4. **The dependence is reported, not hidden.** B and C are kept as supplementary results (`supplementary_popularity_table.csv`, `stage5_supplementary_variants.csv`).

**How to read the result:** A's F1 measures how well public signals at the snapshot classify games against SteamSpy's 50,000-owner threshold. It is **not** a measure of how well game design predicts commercial success; variant C measures that.

### 5.4 What the error analysis shows about relying on popularity indicators

The final model has essentially learned **"engagement → owners"**. Its errors are exactly the games where that relationship breaks down:

- **Its signal comes from reviews.** For every one of the most confident false positives, the main drivers are `log_negative` and `log_positive`. These games have 1,300–3,200 reviews but are labelled 20,000–50,000 owners, for example *Avatar: Frontiers of Pandora*, *Metal Gear Solid 2 Master Collection*, *Project: Gorgon* and *Sabbat of the Witch*. That is 6–38 owners per review, against about 130 for typical successful games. A model that relies on reviews **inherits the 22× spread of the owners-per-review ratio** (§5.1). Some of these labels may be SteamSpy underestimates, which would be label noise. Others may be genuinely small, very vocal audiences. **We cannot verify which**, because we have no independent sales data.
- **It can't see ownership without engagement.** The most confident false negatives have 1–151 reviews, no recommendations and almost no concurrent players, yet they are labelled 50,000–500,000 owners. Examples are *Barbie Project Friendship*, *Drift racing car*, *Zombie Birds First Encounter Halloween* and the free tool *PhotoVidShow*. Bundles, giveaways and free downloads create owners without reviews, or SteamSpy overestimates. Every popularity feature agrees the game is small, and no feature could change the prediction. **91% of the successful games with fewer than 50 reviews are missed.**
- **Popularity signals have to accumulate.** 30–40% of successful games released in 2019–2024 are missed, against 17% for 2015–2018 releases. A model built on popularity signals inherits the lag in those signals. It can't classify a game before launch at all: that is variant C's job, at F1 0.67.
- **Errors sit at the label's own resolution.** 78% of false positives are in the 20k–50k bin and 75% of false negatives in the 50k–100k bin. Half of the successful games in that 50k–100k bin are missed. The label is an estimated range, so a one-bin error in SteamSpy's estimate flips it. SteamSpy's own documentation warns that small owner counts are unreliable ("I wouldn't trust any number below 30,000").
- **Shared source.** The review counts, peak CCU, playtime and tags come from the same API response as the label. A high F1 therefore partly measures how consistent SteamSpy is with itself, and that consistency is exactly what breaks down in the cases above.

## 6. Verification process

1. **Recheck Phase One.** `results/phase1_reproduction_check.csv` reproduces 45 of the 46 numbers in the Phase One report. The test labels used here are checked to match the Phase One labels.
2. **Built-in checks in the code:**
   - the test set is exactly the fixed split in every stage
   - no training/test overlap
   - no label-derived features (`assert_no_label_leak`)
   - the same CV folds in stages 3, 4 and 5
   - Phase One's whole-table statistics equal their training-only values
3. **Decisions on CV only.** The test set was used once per reported number and never for a choice. Stage 4 re-validated the leading configurations on a fresh CV split.
4. **Leakage audit** (stage 5):
   - no label columns among the features
   - 0 reviews after the snapshot used (latest 2025-03-12 23:53)
   - test target encodings equal a table built from training rows only
   - no single feature with test AUC ≥ 0.95 (highest 0.90)
   - near-duplicate games across the split are predicted *worse*, not better
5. **Uncertainty.** A paired bootstrap (2,000 resamples) gives CIs for F1, precision, recall and every difference reported in §1.
6. **Generalisation check.** Train F1 0.853 (in-sample), CV 0.795, test 0.794: no sign of overfitting to the CV folds.
7. **Shuffled-label check (unexplained result).** The training labels were permuted and the whole pipeline refitted (stages 2–4 configuration), over 6 seeds.
   - **As expected,** the model never beats the trivial classifier: F1 at the chosen threshold is 0.000, and the best F1 at any threshold is 0.255–0.260, below the all-positive 0.261.
   - **Unexpectedly,** the test AUC was **consistently slightly below 0.5** (0.40–0.49, mean 0.45).
   - **Diagnosis:**
     - With default HGB settings, AUC scatters on both sides (0.45–0.58, mean 0.51), with or without the developer/publisher target encoding.
     - With the tuned settings but no target encoding, the tendency is still there (mean 0.47 over 3 seeds).
     - The wide spread is consistent with a model trained on noise that splits on a few very strong features.
   - **The cause of the below-chance tendency in the tuned configuration is not established.** Possible contributors include the balanced class weights and feature subsampling, but none of them was isolated or confirmed.
   - It is not evidence of leakage, which would push AUC above 0.5. It is reported as an open observation (`stage5_shuffled_labels_seeds.csv`, `stage5_shuffled_labels_diagnosis.csv`).
8. **Source checks for claims about the data.** Each claim was traced to the scraper's code, the Kaggle metadata or published articles, and marked verified or unverified (§5.1).

## 7. Limitations and recommendations

- **The label is an unverified, model-based estimate.** We can't separate model errors from label noise. Independent sales data for a sample of games would be needed to measure this.
- **Popularity dependence.** For any use before a game has reviews and players, use variant C (F1 0.67) and not A.
- **Small effects.** The cleaning and tuning effects (±0.003) are below the test set's sampling error (about ±0.006 F1). Only the transformation step's gain is clearly larger.
- **Unresolved shuffled-label result** (§6.7). Worth isolating, for example by varying class weights and feature subsampling separately, if time allows.
- **Not covered in this track:** direct LLM prediction, the two-LLM comparison, and the dataset-awareness check. The team does these; the notebook scores direct-prediction files on the same test set.

## 8. Reproduce

```bash
uv run steam-download                                       # raw data (~1.1 GB)
uv run python -m steam_success.claude.run_all --stages 0 1 2 3 --extra   # ~25 min (4 cores)
uv run python -m steam_success.claude.stage3_report
uv run python -m steam_success.claude.owner_provenance
uv run python -m steam_success.claude.run_all --stages 4    # ~16 min
uv run python -m steam_success.claude.run_all --stages 5    # ~7 min
uv run python -m steam_success.claude.build_notebook
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/claude/phase2_final_pipeline.ipynb   # ~6 min
```

## 9. Files (`results/claude/`)

| File | Contents |
|---|---|
| `improvement_table.csv` | Required table: baseline → cleaning → transformation → feature selection (A), test F1, three models |
| `final_results.csv` | Baseline → each step → final model: test F1, precision, recall, CI |
| `supplementary_popularity_table.csv`, `stage5_supplementary_variants.csv` | Feature sets B and C (and C2, D) |
| `stage0_baseline.csv` … `stage2_transformation.csv` | Every sub-step: CV and test, three models |
| `stage3_*.csv`, `stage3_popularity_findings.md`, `owner_provenance_checks.md` | Feature selection, popularity experiments, label provenance |
| `stage4_candidates.csv`, `stage4_final_model.json`, `stage4_modeling.md` | Model search and the chosen specification |
| `stage5_*.csv/json`, `stage5_testing.md`, `figures/stage5_*.png` | Test metrics, bootstrap, confusion matrix, threshold curve, leakage audit, shuffled labels, error analysis |
| `data/processed/claude/predictions/*.parquet` | Per-game test predictions for every step (for paired comparisons) |
| `data/processed/claude/final_features.parquet` | `appid`, `split`, `success` and the 60 final features (written by the notebook) |
