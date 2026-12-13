# Stage 4: Modeling (feature set A, 60 features)

Produced by `uv run python -m steam_success.claude.run_all --stages 4`, using `src/steam_success/claude/stage4_modeling.py`.
Raw results are in `stage4_candidates.csv`, and the chosen model spec is in `stage4_final_model.json`. The out-of-fold probabilities are in
`data/processed/claude/stage4_oof_seed42.parquet`. **The test set was not used in this stage.**

## Protocol
- **Folds:** the same 5 folds as stage 3; the run asserts their indices match. In every fold, the stage 2 featurizer and the stage 3 selection (filter, permutation ranking, top 60) are re-learned on that fold's training rows. All candidates are scored on exactly those matrices, so the comparisons are paired and the feature selection doesn't inflate the scores.
- **Candidates (41):**
  - HGB (HistGradientBoosting) with default settings
  - 24 random-search HGB configurations: learning rate, number of leaves, minimum leaf size, L2 penalty, feature subsampling, class weight; early stopping on an internal 10% split
  - 8 logistic regression settings (C × class weight)
  - 8 random forest settings (minimum leaf size × features per split × class weight)
  - 2 ensembles that average probabilities
- **Main score, `cv_f1_tuned`:** for each fold, the F1-optimal threshold is chosen on the other four folds' out-of-fold predictions, then applied to that fold. This counts the threshold choice without letting it see the fold it is scored on.
- **Guarding against a lucky pick:** 41 configurations were compared, so the best score is likely to be optimistic. The top 4 HGB configurations, default HGB, the best RF, the best LR and the 3-model ensemble were therefore re-scored on a **new, independent 5-fold split** (seed 2025), with feature selection re-learned in each fold. The final choice uses the average over both splits.
- **Preferring the simpler model:** a tuned model or an ensemble is kept only if it beats the simpler option by more than one paired standard error on **both** splits.

## Results (CV on the training split)

| Model family | best `cv_f1_tuned` | median | n |
|---|---|---|---|
| HGB | 0.7949 | 0.7932 | 25 |
| ensemble | 0.7945 | 0.7930 | 2 |
| RF | 0.7889 | 0.7837 | 8 |
| LR | 0.7688 | 0.7619 | 8 |

| Candidate | F1 @ 0.5 | F1 @ cross-fitted threshold (split 1) | same, fresh split 2 | mean | ROC-AUC | AP |
|---|---|---|---|---|---|---|
| **hgb_rs_00 (chosen)** | 0.766 | **0.7946 ± 0.0037** | **0.7932 ± 0.0024** | **0.7939** | 0.965 | 0.884 |
| hgb_rs_02 | 0.771 | 0.7942 | 0.7935 | 0.7938 | 0.966 | 0.883 |
| hgb_rs_22 (best on split 1) | 0.769 | 0.7949 | 0.7911 | 0.7930 | 0.965 | 0.882 |
| hgb_default | 0.788 | 0.7923 | 0.7898 | 0.7910 | 0.965 | 0.883 |
| ens_hgb_rf_lr | 0.791 | 0.7916 | 0.7903 | 0.7909 | — | — |
| rf_leaf5_mf0.33 | 0.783 | 0.7889 | 0.7873 | 0.7881 | — | 0.876 |
| lr_C0.01_none | 0.753 | 0.7688 | 0.7671 | 0.7679 | — | 0.841 |

Paired difference between hgb_rs_00 and hgb_default: **+0.0024 ± 0.0018** on split 1 and **+0.0034 ± 0.0009** on split 2.

**Chosen model:** `HistGradientBoostingClassifier` with:
- learning_rate = 0.119, max_leaf_nodes = 63, min_samples_leaf = 50, l2_regularization = 2.72, max_features = 0.5
- class_weight = "balanced"
- early stopping (about 98 trees)
- **decision threshold 0.764**, the F1-optimal threshold on the pooled out-of-fold predictions. The per-fold optima range only from 0.763 to 0.769.

## Findings
1. **The choice of model family matters more than tuning.** HGB beats RF by about 0.006 and LR by about 0.025. The 25 HGB configurations all fall between 0.789 and 0.795, and their ROC-AUC is about 0.965 for all of them, so the tuning landscape is flat.
2. **Tuning gains little, but consistently.** The improvement over default HGB is about +0.003 and is positive on both independent splits. It passes the one-SE rule on both, at 1.3 SE and 3.8 SE.
3. **The threshold matters more than the class weights.** With `class_weight="balanced"`, F1 at threshold 0.5 drops (0.763 vs 0.789 on average) because predicted probabilities shift upwards. Once the threshold is tuned, balanced and unweighted models are equal (0.7934 vs 0.7926). For default HGB, lowering the threshold to 0.40 alone moves F1 from 0.788 to 0.792.
4. **Re-checking on new folds caught a lucky pick.** The best configuration on split 1, hgb_rs_22, dropped to 0.791 on split 2. The chosen configuration held at 0.793.
5. **Ensembles don't help.** Averaging HGB and RF ties the best single HGB (0.7945). Adding LR lowers the score. The simpler single model is kept.
6. **Expected test F1:** about 0.79 to 0.80. The optimistic pooled out-of-fold F1 at the pooled threshold is 0.795. A test set of 16,259 games has a sampling standard error of roughly 0.005 on F1, so the +0.003 gain from tuning may not be visible on the test set.
