# Project Report: Predicting Steam Video Game Success (Gemini Pipeline)

## 1. Project Overview

### 1.1 Objective
The objective of this project is to build an LLM-assisted data science pipeline to predict the commercial success of video games on the Steam platform. Success is defined as a binary classification task: whether a game achieves **≥ 50,000 estimated owners**.

### 1.2 Datasets
The project integrates two primary datasets joined by `appid`:
- **Steam Games (Kaggle):** `games_march2025_full.csv` (approx. 95k games, 47 features).
- **Steam Dataset 2025 (Zenodo):** `reviews.csv` (approx. 1M reviews, aggregated per game).

### 1.3 Methodology
The pipeline follows a Phase Two structure, building upon the initial Phase One data preparation. The modeling is assisted by **Gemini 3 Flash Preview** (gemini-3-flash-preview) via **Gemini CLI v0.73.0**. The process is divided into 7 distinct stages (Stages 0-6), each validated using a fixed test split.

### 1.4 Evaluation Metric
The primary evaluation metric is the **Binary F1-score** on the "successful" class.

---

## 2. Pipeline Stages and Results

### 2.1 F1 Improvement Table
The following table tracks the F1 score across all completed stages. Improvements are measured against the **Stage 0: Baseline**.

| Stage | Features | Baseline F1 | New F1 | Delta |
| :--- | :--- | :---: | :---: | :---: |
| **0. Baseline** | 40 (Raw) | 0.7642 | 0.7642 | 0.0000 |
| **1. Cleaning** | 40 | 0.7642 | 0.7637 | -0.0005 |
| **2. Outliers** | 48 | 0.7642 | 0.7651 | +0.0009 |
| **3. Transformation** | 188 | 0.7642 | **0.7820** | **+0.0178** |
| **4. Feature Selection** | 65 | 0.7642 | 0.7763 | +0.0121 |
| **5. Modeling & Tuning** | 188 | 0.7642 | 0.7802 | +0.0160 |

### 2.2 Stage Summaries

- **Stage 0: Baseline:** Established a performance floor using `HistGradientBoostingClassifier` on raw numeric features with default parameters.
- **Stage 1: Cleaning:** Handled missing values and dropped high-cardinality features. A minor performance dip (-0.0005) was observed but necessary for data integrity.
- **Stage 2: Outliers:** Applied winsorization and constant-based capping. Improved F1 to 0.7651.
- **Stage 3: Transformation:** Expanded the feature set to 188 through date-derived features, review aggregation, log transforms, and multiple scalings. This stage achieved the highest test F1 (0.7820).
- **Stage 4: Feature Selection:** Used permutation importance with F1 scoring on an internal validation set. Reduced features to 65. The drop in F1 (0.7763) indicates that some engineered features provided collective signal despite redundancy.
- **Stage 5: Modeling & Tuning:** Performed stratified 5-fold cross-validation on the training set. Compared HGB, Random Forest, and Logistic Regression across three feature configurations (Full, Non-Redundant, and Selected).
- **Stage 6: Final Testing:** Evaluated the winning configuration on the fixed test set. Reproduced an F1 of 0.7802.

---

## 3. Human Interventions and Corrections

To ensure technical integrity and academic rigor, several human-directed corrections were applied to the Gemini-suggested steps.

### Intervention #1: Baseline Methodology & Leakage Prevention
- **Observation:** The initial Gemini plan did not explicitly define a fixed test split or account for target leakage in categorical features.
- **Correction:** Enforced a consistent 80/20 train-test split using `test_appids.csv`. Instructed the implementation of categorical encoding that learns vocabulary exclusively from training data.

### Intervention #2: High-Cardinality Handling
- **Observation:** Models like `HistGradientBoostingClassifier` have categorical cardinality limits (255).
- **Correction:** Implemented a filtering step in `common.prepare_datasets` to drop features with >255 unique levels and ensure training-only categorical vocabularies.

### Intervention #3: Leak-Free Outlier Treatment
- **Observation:** Standard winsorization calculated thresholds on the entire dataset.
- **Correction:** Created `common.treat_outliers_leak_free` to learn percentiles from the training split only and apply them to the test set.

### Intervention #4: Permutation Importance Correction
- **Observation:** Gemini initially suggested `SelectFromModel` for HGB, which is unsupported as HGB does not expose `feature_importances_`.
- **Correction:** Revised the Stage 4 script to use `permutation_importance` with `scoring="f1"` on an internal 80/20 validation sub-split. Fixed a `KeyError` by ensuring review features were joined before log-transformations.

### Intervention #5: Rigorous Cross-Validation
- **Observation:** Preprocessing was being applied once to the full training set before CV, causing leakage.
- **Correction:** Implemented a manual CV loop where outlier treatment, transformations, and feature selection are refitted inside every fold. Added a `StandardScaler` for Logistic Regression and implemented a "smoke test" flag for verification.

---

## 4. Modeling and Hyperparameter Tuning

### 4.1 Model Comparison (Mean CV F1)
Cross-validation results from `stage5_modeling.json` Up to 10 randomized configurations per model:
- **HGB (Full Features):** **0.7831** (Best Overall)
- **Random Forest (Non-Redundant):** 0.7806
- **Logistic Regression (Non-Redundant):** 0.7617

### 4.2 Winning Configuration
Selected exclusively via mean CV F1:
- **Model:** `HistGradientBoostingClassifier`
- **Features:** **Full** (188 features)
- **Hyperparameters:** `learning_rate: 0.05`, `max_iter: 100`, `max_leaf_nodes: 63`, `class_weight: null`

### 4.3 Observations on Class Weight
Experiments with `class_weight='balanced'` consistently resulted in **lower** F1 scores compared to unweighted configurations. For example, HGB on Full features dropped from **0.7803** (Iteration 1) to **0.7324** (Iteration 2) when balancing was applied.

---

## 5. Final Evaluation (Stage 6)

### 5.1 Test Set Verification
The evaluation on the fixed test set (N=16259) confirmed:
- AppID uniqueness and disjointness from training data.
- Complete one-to-one label matching with Phase One cleaning logic.
- Robust AppID-based alignment between predictions and true labels.

### 5.2 Performance Metrics
- **F1 Score:** **0.7802** (Represents the final project result)
- **Precision:** 0.8741
- **Recall:** 0.7046
- **Accuracy:** 0.9403

### 5.3 Confusion Matrix
| | Predicted Unsuccessful | Predicted Successful |
| :--- | :---: | :---: |
| **Actual Unsuccessful** | 13567 | 248 |
| **Actual Successful** | 722 | 1722 |

---

## 6. Limitations and Findings

- **Hyperparameter Stability:** The tuned F1 (0.7802) was slightly lower than the Stage 3 result (0.7820) using default HGB parameters. Systematic tuning via 5-fold cross-validation prioritized configurations that performed consistently across different data subsets.
- **Temporal Data Leakage:** A significant limitation is the potential for temporal leakage from snapshot-based features. Features derived from review counts or CCU at the time of the March 2025 scrape may contain information not available at the game's actual release date, potentially inflating predictive performance.
- **Feature Representations:** Performance varied slightly across different feature configurations and scalings. While tree-based models are often transformation-invariant, the specific engineered features provided varied representations of skewed data.
- **AppID Persistence:** Standard join operations reset indices, which required explicit AppID-based mapping to ensure correct alignment between predictions and true labels for the final evaluation.

---

## 7. Reproduction Instructions

### 7.1 Environment Setup
```powershell
# Setup uv and install dependencies
uv venv
.venv\Scripts\activate
$env:PYTHONPATH = "src"
uv sync
```

### 7.2 Data Acquisition
```powershell
# Download raw datasets
uv run steam-download
# Prepare Phase One data and fixed splits
uv run steam-phase1
```

### 7.3 Executing Gemini Pipeline
To reproduce the results, ensure `results/gemini/improvement_table.csv` is cleared to avoid duplicate entries. Execute the stages in order:
```powershell
uv run python src/steam_success/gemini/stage0_baseline.py
uv run python src/steam_success/gemini/stage1_cleaning.py
uv run python src/steam_success/gemini/stage2_outliers.py
uv run python src/steam_success/gemini/stage3_transformation.py
uv run python src/steam_success/gemini/stage4_feature_selection.py
uv run python src/steam_success/gemini/stage5_modeling.py
uv run python src/steam_success/gemini/stage6_testing.py
```

---

## 8. Original Transcripts and Summaries
- **Original Transcripts:** The original Gemini CLI conversation logs are preserved in `prompts/gemini/transcripts/`. All four transcript copies were verified using SHA-256 hashes after exiting Gemini CLI.

- **Simulated Responses:** Documents in `prompts/02_data_preparation/feature_selection/gemini/response_*.md` are **generated summaries** synthesized to illustrate LLM-assisted decision-making.
- **Execution Trajectory:** The actual step-by-step implementation, human interventions, and technical corrections are documented in this report and the `results/gemini/intervention_log.md`.
