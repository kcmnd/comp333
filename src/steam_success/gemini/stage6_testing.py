"""Stage 6: Final Testing and Evaluation.

Evaluates the winning Gemini configuration on the fixed test set:
- Comprehensive metrics (Precision, Recall, F1, Accuracy).
- Prediction alignment and integrity verification.
- Error analysis and cross-stage comparison.
"""

from __future__ import annotations

import json
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.ensemble import HistGradientBoostingClassifier

from steam_success import prep, evaluate, config
from steam_success.gemini import common, stage4_feature_selection, stage5_modeling

def run():
    print("Starting Stage 6: Final Testing and Evaluation...")
    
    # 1. Load Stage 5 Results
    res_path = config.RESULTS_DIR / "gemini" / "stage5_modeling.json"
    if not res_path.exists():
        raise FileNotFoundError(f"Stage 5 results not found at {res_path}")
        
    with open(res_path, "r") as f:
        s5_res = json.load(f)
        
    best_config = s5_res["best_config"]
    print(f"Loaded Winning Config: {best_config['model']} | {best_config['feature_mode']}")

    # 2. Data Preparation
    raw_games = prep.load_games(parse_lists=True)
    games = prep.clean_games(raw_games)
    games = prep.add_label(games)
    train_df, test_df = evaluate.split(games)
    
    # 3. Integrity Verification
    print("\nVerifying Test Set Integrity...")
    test_appids_ref = pd.read_csv(config.TEST_APPIDS).appid.tolist()
    assert set(test_df.appid) == set(test_appids_ref), "Test AppIDs mismatch!"
    assert len(test_df) == 16259, f"Test sample count mismatch! Expected 16259, got {len(test_df)}"
    assert test_df.appid.is_unique, "Test AppIDs are not unique!"
    assert set(train_df.appid).isdisjoint(set(test_df.appid)), "Train and Test sets are not disjoint!"
    
    ref_labels = prep.add_label(prep.clean_games(raw_games))[["appid", "success"]]
    merged_test = test_df[["appid", "success"]].merge(ref_labels, on="appid", suffixes=("", "_ref"))
    assert (merged_test.success == merged_test.success_ref).all(), "Test labels inconsistency detected!"
    print(f"Integrity checks passed (N={len(test_df)}).")

    # 4. Refit Preprocessing on Full Train
    ft_train, ft_test = common.treat_outliers_leak_free(train_df, test_df)
    
    # We perform the transformations but keep AppIDs for alignment
    def apply_trans_with_appid(df):
        df = prep.add_date_features(df)
        reviews = prep.load_reviews()
        reviews = prep.clean_reviews(reviews)
        reviews = reviews[reviews.timestamp_created_dt <= config.SNAPSHOT_DATE].copy()
        rv_agg = prep.aggregate_reviews(reviews)
        df = prep.join_reviews(df, rv_agg) # This resets index
        df = prep.add_log_features(df)
        return df

    ft_train = apply_trans_with_appid(ft_train)
    ft_test = apply_trans_with_appid(ft_test)
    ft_train, ft_test = common.add_normalized_features_leak_free(ft_train, ft_test)
    ft_train, ft_test = common.encode_categoricals_leak_free(ft_train, ft_test)
    
    # Verify AppID preservation before dropping them in prepare_datasets
    # prep.join_reviews uses LEFT JOIN on appid, so row order relative to input is preserved
    # but we will align explicitly using appid to be safe.
    
    # Prepare datasets
    X_ft_train, y_ft_train, X_ft_test, y_ft_test = common.prepare_datasets(ft_train, ft_test)
    # y_ft_test and X_ft_test now have the reset index from prep.join_reviews
    # We need to make sure y_ft_test aligns with test_df AppIDs.
    # We'll attach AppID back to y_ft_test for a final alignment check.
    test_appids_final = ft_test.loc[y_ft_test.index, "appid"].tolist()
    
    # Determine the feature set based on best_config
    redundant_prefixes = ('mm_', 'z_', 'dec_')
    if best_config["feature_mode"] == "full":
        final_features = X_ft_train.columns.tolist()
    elif best_config["feature_mode"] == "non_redundant":
        X_ft_train = X_ft_train.drop(columns=[c for c in X_ft_train.columns if c.startswith(redundant_prefixes)])
        X_ft_test = X_ft_test.drop(columns=[c for c in X_ft_test.columns if c.startswith(redundant_prefixes)])
        final_features = X_ft_train.columns.tolist()
    else: # selected
        final_features = s5_res.get("final_features")
            
    X_final_train = X_ft_train[final_features]
    X_final_test = X_ft_test[final_features]
    print(f"Final Feature Count: {len(final_features)}")
    
    # Model-specific preparation
    X_final_train, X_final_test = stage5_modeling.model_specific_prep(X_final_train, X_final_test, best_config["model"])
    
    # 5. Final Model Fit
    params = best_config["params"]
    if best_config["model"] == "hgb":
        model = HistGradientBoostingClassifier(**params, random_state=config.RANDOM_STATE, categorical_features="from_dtype")
    elif best_config["model"] == "rf":
        from sklearn.ensemble import RandomForestClassifier
        model = RandomForestClassifier(**params, random_state=config.RANDOM_STATE)
    else:
        from sklearn.linear_model import LogisticRegression
        model = LogisticRegression(**params, random_state=config.RANDOM_STATE, max_iter=1000)
        
    model.fit(X_final_train, y_ft_train)
    
    # 6. Evaluation
    y_pred = model.predict(X_final_test)
    y_prob = model.predict_proba(X_final_test)[:, 1] if hasattr(model, "predict_proba") else None
    
    # Align predictions with original test AppIDs
    results_df = pd.DataFrame({
        "appid": test_appids_final,
        "true_label": y_ft_test.values,
        "pred_label": y_pred,
        "pred_prob": y_prob
    })
    
    # One last safety check: ensure the AppIDs in results_df match the set of original test_df AppIDs
    assert set(results_df.appid) == set(test_df.appid), "AppID mismatch in results alignment!"
    assert len(results_df) == 16259, "Row count mismatch in results!"
    
    metrics = evaluate.scores(results_df.true_label, results_df.pred_label)
    acc = accuracy_score(results_df.true_label, results_df.pred_label)
    report = classification_report(results_df.true_label, results_df.pred_label, target_names=["Unsuccessful", "Successful"])
    cm = confusion_matrix(results_df.true_label, results_df.pred_label)
    
    print(f"\nFinal Evaluation Results:")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"Accuracy:  {acc:.4f}")
    
    s5_f1 = s5_res["test_metrics"]["f1"]
    diff = metrics["f1"] - s5_f1
    if abs(diff) > 1e-4:
        print(f"WARNING: Reproduced F1 ({metrics['f1']:.4f}) differs from Stage 5 ({s5_f1:.4f}) by {diff:.4f}")
    else:
        print(f"Reproduction verified: F1 matches Stage 5 result ({s5_f1:.4f}) exactly.")

    # 7. Comparison with Previous Stages
    imp_path = config.RESULTS_DIR / "gemini" / "improvement_table.csv"
    if imp_path.exists():
        imp_df = pd.read_csv(imp_path)
        print("\nCross-Stage Comparison:")
        print(imp_df.to_string(index=False))

    # 8. Save Predictions
    res_dir = config.RESULTS_DIR / "gemini"
    results_df.to_parquet(config.DATA_DIR / "processed" / "gemini" / "predictions" / "stage6_final_predictions.parquet")
    
    eval_res = {
        "metrics": metrics,
        "accuracy": acc,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "config": best_config
    }
    with open(res_dir / "stage6_final_evaluation.json", "w") as f:
        json.dump(eval_res, f, indent=4)
        
    print(f"\nResults saved to {res_dir}")

if __name__ == "__main__":
    run()
