"""Stage 4: Feature Selection.

Uses Gemini-suggested strategy:
- Drop redundant scalings (mm, z, dec).
- Use permutation importance with F1 scoring on internal validation.
- Learn selection exclusively from training data.
- Full refit on training set after selection.
"""

from __future__ import annotations

import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

from steam_success import prep, evaluate, config
from steam_success.gemini import common

def apply_full_preprocessing(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Applies the exact Stage 3 transformation pipeline in order."""
    # 1. Date features
    train_df = prep.add_date_features(train_df)
    test_df = prep.add_date_features(test_df)
    
    # 2. Review aggregation and joining
    reviews = prep.load_reviews()
    reviews = prep.clean_reviews(reviews)
    reviews = reviews[reviews.timestamp_created_dt <= config.SNAPSHOT_DATE].copy()
    rv_agg = prep.aggregate_reviews(reviews)
    train_df = prep.join_reviews(train_df, rv_agg)
    test_df = prep.join_reviews(test_df, rv_agg)
    
    # 3. Log features
    train_df = prep.add_log_features(train_df)
    test_df = prep.add_log_features(test_df)
    
    # 4. Normalization (leak-free)
    train_df, test_df = common.add_normalized_features_leak_free(train_df, test_df)
    
    # 5. Categorical encoding (leak-free)
    train_df, test_df = common.encode_categoricals_leak_free(train_df, test_df)
    
    # Prepare datasets (drops non-features, handles high-cardinality)
    return common.prepare_datasets(train_df, test_df)

def run():
    print("Running Stage 4: Feature Selection...")
    
    # 1. Initial Load and Labeling
    raw_games = prep.load_games(parse_lists=True)
    games = prep.clean_games(raw_games)
    games = prep.add_label(games)
    train_df_full, test_df_fixed = evaluate.split(games)
    
    # 2. Internal Split for Selection (80/20)
    # This ensures selection parameters are learned without seeing the fixed test set
    # and importance is measured on unseen internal validation data.
    internal_train, internal_val = train_test_split(
        train_df_full, 
        test_size=0.2, 
        random_state=config.RANDOM_STATE, 
        stratify=train_df_full["success"]
    )
    
    # 3. Preprocessing for Selection (Internal Train -> Internal Val)
    print("Preprocessing internal split for feature selection...")
    # Outliers
    it_train, it_val = common.treat_outliers_leak_free(internal_train, internal_val)
    # Full transformation pipeline
    X_it_train, y_it_train, X_it_val, y_it_val = apply_full_preprocessing(it_train, it_val)
    
    # 4. Feature Selection Logic
    # A. Redundancy Reduction (Drop redundant scalings)
    redundant_prefixes = ('mm_', 'z_', 'dec_')
    to_drop = [c for c in X_it_train.columns if c.startswith(redundant_prefixes)]
    X_red_train = X_it_train.drop(columns=to_drop)
    X_red_val = X_it_val.drop(columns=to_drop)
    print(f"Dropped {len(to_drop)} redundant scaling features.")
    
    # B. Permutation Importance
    print(f"Calculating permutation importance on {X_red_val.shape[0]} validation rows...")
    clf_selector = common.get_base_model()
    clf_selector.fit(X_red_train, y_it_train)
    
    perm_importance = permutation_importance(
        clf_selector, X_red_val, y_it_val,
        n_repeats=5,
        random_state=config.RANDOM_STATE,
        scoring='f1',
        n_jobs=-1
    )
    
    # C. Thresholding (Positive importance)
    selected_features = X_red_train.columns[perm_importance.importances_mean > 0].tolist()
    print(f"Selected {len(selected_features)} features with positive mean importance.")
    
    if not selected_features:
        print("Warning: No features selected. Falling back to all reduced features.")
        selected_features = X_red_train.columns.tolist()
        
    # 5. Full Pipeline Refit (Full Train -> Fixed Test)
    print("\nRefitting full pipeline on all training data with selected features...")
    # Outliers (Full Train -> Fixed Test)
    ft_train, ft_test = common.treat_outliers_leak_free(train_df_full, test_df_fixed)
    # Full transformation
    X_ft_train, y_ft_train, X_ft_test, y_ft_test = apply_full_preprocessing(ft_train, ft_test)
    
    # Verify Schema Consistency
    # Some features (like frequency encodings or top categories) might vary slightly 
    # when learned from 100% vs 80% of data.
    # We drop mm/z/dec from full train to match selection space.
    X_ft_train = X_ft_train.drop(columns=[c for c in X_ft_train.columns if c.startswith(redundant_prefixes)])
    X_ft_test = X_ft_test.drop(columns=[c for c in X_ft_test.columns if c.startswith(redundant_prefixes)])
    
    # Check if all selected features exist in the full refit schema
    missing = [f for f in selected_features if f not in X_ft_train.columns]
    if missing:
        print(f"Warning: {len(missing)} selected features missing in full refit: {missing}")
        selected_features = [f for f in selected_features if f in X_ft_train.columns]
        
    X_final_train = X_ft_train[selected_features]
    X_final_test = X_ft_test[selected_features]
    
    # 6. Final Evaluation
    scores = common.run_experiment(X_final_train, y_ft_train, X_final_test, y_ft_test)
    new_f1 = scores["f1"]
    
    # 7. Save Results
    res_dir = config.RESULTS_DIR / "gemini"
    
    # Permutation Importance CSV
    pi_df = pd.DataFrame({
        "feature": X_red_train.columns,
        "importance_mean": perm_importance.importances_mean,
        "importance_std": perm_importance.importances_std
    }).sort_values("importance_mean", ascending=False)
    pi_df.to_csv(res_dir / "stage4_permutation_importance.csv", index=False)
    
    # Selected Features JSON
    with open(res_dir / "stage4_selected_features.json", "w") as f:
        json.dump({
            "n_selected": len(selected_features),
            "features": selected_features,
            "missing_in_refit": missing
        }, f, indent=4)
        
    # Improvement Table
    common.log_improvement("Feature Selection", new_f1)
    
    print("\nTop 10 features by permutation importance:")
    print(pi_df.head(10).to_string(index=False))
    
    return new_f1

if __name__ == "__main__":
    run()
