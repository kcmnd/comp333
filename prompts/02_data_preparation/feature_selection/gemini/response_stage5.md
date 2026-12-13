# Simulated Gemini Response Summary (Generated)

## 1. Model Recommendations
- **HistGradientBoostingClassifier (HGB):** Our primary model. It handles missing values and categorical features natively, which is crucial for Steam data (genres, tags). It is generally faster and more accurate than standard Random Forests on large tabular datasets.
- **RandomForestClassifier (RF):** A robust ensemble baseline. Useful for checking if non-linear interactions are better captured by deep trees without boosting. Requires explicit categorical handling.
- **LogisticRegression (LR):** A linear baseline to ensure that our complex features (logs, ratios) haven't made a simple linear model sufficient. Requires scaling and one-hot encoding.

## 2. Hyperparameter Tuning Strategy
Use `RandomizedSearchCV` (10 iterations) with 5-fold Stratified Cross-Validation. 
Key parameters for HGB:
- `learning_rate`: [0.01, 0.05, 0.1, 0.2]
- `max_iter`: [100, 200, 300]
- `max_leaf_nodes`: [15, 31, 63]
- `min_samples_leaf`: [20, 50, 100]

## 3. Class Imbalance
We will test `class_weight='balanced'` vs. `None`. Given the 15% success rate, balancing may improve F1 by increasing recall at the expense of precision.

## 4. Fold-Specific Selection
To prevent selection bias, feature selection must be performed *within* each CV fold. For the "Selected Features" variant:
1. Split the fold-train into a sub-train (80%) and sub-val (20%).
2. Fit the model on sub-train.
3. Calculate Permutation Importance on sub-val using `scoring="f1"`.
4. Keep features with positive mean importance.
5. Retrain the model on the full fold-train using only those features.

## 5. Preprocessing
All data-dependent parameters (winsorization, scaling, categorical codes) will be recalculated within each fold's training set and applied to its validation set.
