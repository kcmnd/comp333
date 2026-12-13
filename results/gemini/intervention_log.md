# Human Intervention Log - Phase Two (Gemini)

## Intervention #1: Baseline Methodology & Leakage Prevention
**Observation:** The initial Gemini plan lacked a fixed test split definition and did not account for target leakage during categorical encoding.
**Intervention:** Enforced the use of `test_appids.csv` for an 80/20 split and instructed the implementation of a leak-free categorical encoding strategy where vocabularies are learned exclusively from the training set.

## Intervention #2: High-Cardinality Handling
**Observation:** `HistGradientBoostingClassifier` has a limit of 255 unique values for categorical features. Standard encoding could exceed this limit.
**Intervention:** Updated `common.prepare_datasets` to automatically drop categorical features with more than 255 unique levels in the training data, ensuring model compatibility.

## Intervention #3: Leak-Free Outlier Treatment & Split Consistency
**Observation:** Phase One outlier treatment used the entire dataset to calculate winsorization thresholds, introducing test-set leakage.
**Intervention:** Implemented `common.treat_outliers_leak_free` to derive percentiles solely from training data. Created `verify_consistency.py` to confirm that AppIDs, row counts (65,033 train / 16,259 test), and labels remained identical across all pipeline stages.

## Intervention #4: Correcting Feature Selection Strategy
**Observation:** Gemini suggested `SelectFromModel` for HGB, which fails because HGB does not expose `feature_importances_`.
**Intervention:** Revised the Stage 4 script to use model-agnostic `permutation_importance` with `scoring="f1"` on an internal 80/20 validation sub-split. Corrected the transformation order to ensure reviews were joined before log-transforming review-dependent features (resolving a `KeyError: 'rv_count'`).

## Intervention #5: Rigorous Modeling & Hyperparameter Tuning
**Observation:** The initial modeling script applied preprocessing once to the entire training set before cross-validation, leading to fold-level leakage.
**Intervention:** Implemented a manual 5-fold Stratified CV loop in `stage5_modeling.py` where all data-dependent preprocessing (outliers, scaling, encoding) and feature selection are refitted *inside* every fold. Added a `StandardScaler` for Logistic Regression and a "smoke test" flag (`--smoke`) to verify the rigorous pipeline before full execution.
