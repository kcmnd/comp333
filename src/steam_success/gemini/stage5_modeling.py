"""Stage 5: Modeling and Hyperparameter Tuning (Optimized).

Rigorous Phase Two pipeline:
- Stratified 5-Fold CV on training data only.
- Preprocessing and feature selection cached per fold.
- Comparison of Full, Non-Redundant, and Selected feature sets.
- Model-specific handling (HGB native, RF/LR imputation/OHE, LR scaling).
"""

from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import numpy as np
import time
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.inspection import permutation_importance
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from steam_success import prep, evaluate, config
from steam_success.gemini import common, stage4_feature_selection

PERM_REPEATS = 5

def verify_test_integrity(train_df, test_df):
    """Verify test AppIDs, labels, and disjointness."""
    test_appids_ref = pd.read_csv(config.TEST_APPIDS).appid.tolist()
    assert set(test_df.appid) == set(test_appids_ref), "Test AppIDs mismatch!"
    assert set(train_df.appid).isdisjoint(set(test_df.appid)), "Train and Test sets are not disjoint!"
    
    # Verify labels
    raw_games = prep.load_games()
    # MUST clean before add_label to avoid NaNs in estimated_owners (same as pipeline)
    cleaned_ref = prep.clean_games(raw_games)
    ref_labels = prep.add_label(cleaned_ref)[["appid", "success"]]
    merged_test = test_df[["appid", "success"]].merge(ref_labels, on="appid", suffixes=("", "_ref"))
    assert (merged_test.success == merged_test.success_ref).all(), "Test labels inconsistency detected!"
    print("Test set integrity verified (AppIDs, labels, disjointness).")

def model_specific_prep(X_train, X_test, model_type):
    """Handles NaNs, Categoricals, and Scaling."""
    X_train = X_train.copy()
    X_test = X_test.copy()
    
    if model_type == "hgb":
        return X_train, X_test
        
    # For RF and LR: One-Hot Encoding and Imputation
    cat_cols = X_train.select_dtypes(include=["category"]).columns
    if len(cat_cols) > 0:
        X_train = pd.get_dummies(X_train, columns=cat_cols, drop_first=True)
        X_test = pd.get_dummies(X_test, columns=cat_cols, drop_first=True)
        X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
        
    imputer = SimpleImputer(strategy="median")
    X_train_imputed = imputer.fit_transform(X_train)
    X_test_imputed = imputer.transform(X_test)
    
    X_train = pd.DataFrame(X_train_imputed, columns=X_train.columns, index=X_train.index)
    X_test = pd.DataFrame(X_test_imputed, columns=X_test.columns, index=X_test.index)
    
    if model_type == "lr":
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        X_train = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        X_test = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
        
    return X_train, X_test

def get_fold_cache(train_df_full, skf):
    """Pre-compute preprocessed and selected features for each fold."""
    cache = []
    redundant_prefixes = ('mm_', 'z_', 'dec_')
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(train_df_full, train_df_full["success"])):
        print(f"Caching fold {fold+1}/5...")
        f_train_raw = train_df_full.iloc[train_idx]
        f_val_raw = train_df_full.iloc[val_idx]
        
        # 1. Preprocess
        ft_train, ft_val = common.treat_outliers_leak_free(f_train_raw, f_val_raw)
        X_ft_train, y_ft_train, X_ft_val, y_ft_val = stage4_feature_selection.apply_full_preprocessing(ft_train, ft_val)
        
        # 2. Non-Redundant
        X_nr_train = X_ft_train.drop(columns=[c for c in X_ft_train.columns if c.startswith(redundant_prefixes)])
        X_nr_val = X_ft_val.drop(columns=[c for c in X_ft_val.columns if c.startswith(redundant_prefixes)])
        
        # 3. Selected
        sub_tr_raw, sub_val_raw = train_test_split(
            f_train_raw, test_size=0.2, random_state=config.RANDOM_STATE, stratify=f_train_raw["success"]
        )
        st_train, st_val = common.treat_outliers_leak_free(sub_tr_raw, sub_val_raw)
        X_st_train, y_st_train, X_st_val, y_st_val = stage4_feature_selection.apply_full_preprocessing(st_train, st_val)
        X_st_train = X_st_train.drop(columns=[c for c in X_st_train.columns if c.startswith(redundant_prefixes)])
        X_st_val = X_st_val.drop(columns=[c for c in X_st_val.columns if c.startswith(redundant_prefixes)])
        
        sel_clf = HistGradientBoostingClassifier(random_state=config.RANDOM_STATE, categorical_features="from_dtype")
        sel_clf.fit(X_st_train, y_st_train)
        res = permutation_importance(sel_clf, X_st_val, y_st_val, n_repeats=PERM_REPEATS, random_state=config.RANDOM_STATE, scoring="f1", n_jobs=-1)
        selected = X_st_train.columns[res.importances_mean > 0].tolist()
        if not selected: selected = X_st_train.columns.tolist()
        
        # Reconcile selected features against fold-train schema
        selected = [f for f in selected if f in X_nr_train.columns]
        
        cache.append({
            "y_train": y_ft_train,
            "y_val": y_ft_val,
            "full": (X_ft_train, X_ft_val),
            "non_redundant": (X_nr_train, X_nr_val),
            "selected": (X_nr_train[selected], X_nr_val[selected]),
            "selected_features": selected
        })
    return cache

def run(smoke_test=False):
    print(f"Starting Stage 5: Modeling {'(SMOKE TEST)' if smoke_test else ''}...")
    raw_games = prep.load_games(parse_lists=True)
    games = prep.clean_games(raw_games)
    games = prep.add_label(games)
    train_df_full, test_df_fixed = evaluate.split(games)
    
    verify_test_integrity(train_df_full, test_df_fixed)
    
    grids = {
        "hgb": [{"learning_rate": lr, "max_iter": mi, "max_leaf_nodes": ml, "class_weight": cw}
                for lr in [0.05, 0.1] for mi in [100, 200] for ml in [31, 63] for cw in [None, "balanced"]],
        "rf": [{"n_estimators": ne, "max_depth": md, "class_weight": cw}
               for ne in [100, 200] for md in [10, 20, None] for cw in [None, "balanced"]],
        "lr": [{"C": c, "class_weight": cw} for c in [0.1, 1.0, 10.0] for cw in [None, "balanced"]]
    }
    
    np.random.seed(config.RANDOM_STATE)
    for k in grids:
        n = 1 if smoke_test else 10
        if len(grids[k]) > n:
            idx = np.random.choice(len(grids[k]), n, replace=False)
            grids[k] = [grids[k][i] for i in idx]

    skf = StratifiedKFold(n_splits=2 if smoke_test else 5, shuffle=True, random_state=config.RANDOM_STATE)
    fold_cache = get_fold_cache(train_df_full, skf)
    
    all_results = []
    best_overall_f1 = -1
    best_config = None

    for model_type in ["hgb", "rf", "lr"]:
        modes = ["selected"] if smoke_test else ["full", "non_redundant", "selected"]
        for feature_mode in modes:
            print(f"\nEvaluating Model: {model_type.upper()}, Features: {feature_mode.upper()}")
            for i, params in enumerate(grids[model_type]):
                fold_scores = []
                for fold_data in fold_cache:
                    X_tr, X_val = fold_data[feature_mode]
                    y_tr, y_val = fold_data["y_train"], fold_data["y_val"]
                    
                    X_tr_p, X_val_p = model_specific_prep(X_tr, X_val, model_type)
                    
                    if model_type == "hgb":
                        clf = HistGradientBoostingClassifier(**params, random_state=config.RANDOM_STATE, categorical_features="from_dtype")
                    elif model_type == "rf":
                        clf = RandomForestClassifier(**params, random_state=config.RANDOM_STATE)
                    else:
                        clf = LogisticRegression(**params, random_state=config.RANDOM_STATE, max_iter=1000)
                        
                    clf.fit(X_tr_p, y_tr)
                    y_pred = clf.predict(X_val_p)
                    fold_scores.append(evaluate.scores(y_val, y_pred)["f1"])
                
                mean_f1, std_f1 = np.mean(fold_scores), np.std(fold_scores)
                res = {"model": model_type, "feature_mode": feature_mode, "params": params, "mean_f1": mean_f1, "std_f1": std_f1, "fold_scores": fold_scores}
                all_results.append(res)
                print(f"  Iter {i+1}/{len(grids[model_type])}: Mean F1 = {mean_f1:.4f}")
                
                if mean_f1 > best_overall_f1:
                    best_overall_f1, best_config = mean_f1, res

    if smoke_test: return print("Smoke test complete.")

    print(f"\nBest Config: {best_config['model']} | {best_config['feature_mode']} | F1={best_config['mean_f1']:.4f}")
    
    # Final Refit
    ft_train, ft_test = common.treat_outliers_leak_free(train_df_full, test_df_fixed)
    X_ft_train, y_ft_train, X_ft_test, y_ft_test = stage4_feature_selection.apply_full_preprocessing(ft_train, ft_test)
    redundant_prefixes = ('mm_', 'z_', 'dec_')
    
    if best_config["feature_mode"] in ["non_redundant", "selected"]:
        X_ft_train = X_ft_train.drop(columns=[c for c in X_ft_train.columns if c.startswith(redundant_prefixes)])
        X_ft_test = X_ft_test.drop(columns=[c for c in X_ft_test.columns if c.startswith(redundant_prefixes)])
        
    final_features = X_ft_train.columns.tolist()
    if best_config["feature_mode"] == "selected":
        it_train, it_val = train_test_split(train_df_full, test_size=0.2, random_state=config.RANDOM_STATE, stratify=train_df_full["success"])
        st_train, st_val = common.treat_outliers_leak_free(it_train, it_val)
        X_st_train, y_st_train, X_st_val, y_st_val = stage4_feature_selection.apply_full_preprocessing(st_train, st_val)
        X_st_train = X_st_train.drop(columns=[c for c in X_st_train.columns if c.startswith(redundant_prefixes)])
        X_st_val = X_st_val.drop(columns=[c for c in X_st_val.columns if c.startswith(redundant_prefixes)])
        sel_clf = HistGradientBoostingClassifier(random_state=config.RANDOM_STATE, categorical_features="from_dtype")
        sel_clf.fit(X_st_train, y_st_train)
        res = permutation_importance(sel_clf, X_st_val, y_st_val, n_repeats=PERM_REPEATS, random_state=config.RANDOM_STATE, scoring="f1", n_jobs=-1)
        final_features = [f for f in X_st_train.columns[res.importances_mean > 0] if f in X_ft_train.columns]
        if not final_features: final_features = X_ft_train.columns.tolist()
        
    X_ft_train, X_ft_test = X_ft_train[final_features], X_ft_test[final_features]
    X_ft_train, X_ft_test = model_specific_prep(X_ft_train, X_ft_test, best_config["model"])
    
    if best_config["model"] == "hgb":
        final_clf = HistGradientBoostingClassifier(**best_config["params"], random_state=config.RANDOM_STATE, categorical_features="from_dtype")
    elif best_config["model"] == "rf":
        final_clf = RandomForestClassifier(**best_config["params"], random_state=config.RANDOM_STATE)
    else:
        final_clf = LogisticRegression(**best_config["params"], random_state=config.RANDOM_STATE, max_iter=1000)
        
    final_clf.fit(X_ft_train, y_ft_train)
    test_metrics = evaluate.scores(y_ft_test, final_clf.predict(X_ft_test))
    
    with open(config.RESULTS_DIR / "gemini" / "stage5_modeling.json", "w") as f:
        json.dump({"best_config": best_config, "test_metrics": test_metrics, "final_feature_count": len(final_features), "all_cv_results": all_results}, f, indent=4)
        
    common.log_improvement("Modeling & Tuning", test_metrics["f1"])
    print(f"\nFinal Test F1: {test_metrics['f1']:.4f}")

if __name__ == "__main__":
    import sys
    run(smoke_test=("--smoke" in sys.argv))
