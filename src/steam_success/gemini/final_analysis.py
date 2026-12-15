"""Final Analysis and Visualization Suite for Gemini Pipeline.

Generates:
- final_results.csv (Stage F1s and Final Metrics)
- stage5_model_comparison.csv (CV results by model/mode)
- stage6_confusion_matrix.csv
- error_analysis_summary.csv (Genre-level errors)
- Figures: f1_progress.png, model_comparison.png, confusion_matrix.png,
           feature_importance.png, precision_recall_curve.png
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    precision_recall_curve, average_precision_score, confusion_matrix,
    f1_score, precision_score, recall_score, accuracy_score
)

from steam_success import config, prep

def run():
    print("Starting Final Analysis...")
    res_dir = config.RESULTS_DIR / "gemini"
    fig_dir = res_dir / "figures"
    os.makedirs(fig_dir, exist_ok=True)

    # 1. LOAD DATA
    imp_df = pd.read_csv(res_dir / "improvement_table.csv")
    with open(res_dir / "stage5_modeling.json", "r") as f:
        s5_data = json.load(f)
    with open(res_dir / "stage6_final_evaluation.json", "r") as f:
        s6_data = json.load(f)
    preds = pd.read_parquet(config.DATA_DIR / "processed" / "gemini" / "predictions" / "stage6_final_predictions.parquet")
    pi_df = pd.read_csv(res_dir / "stage4_permutation_importance.csv")

    # 2. VERIFY AND RECALCULATE METRICS
    print("Verifying metrics from predictions...")
    assert preds.appid.is_unique, "Prediction AppIDs are not unique!"
    
    y_true = preds.true_label
    y_pred = preds.pred_label
    y_prob = preds.pred_prob

    rec_f1 = f1_score(y_true, y_pred)
    rec_prec = precision_score(y_true, y_pred)
    rec_rec = recall_score(y_true, y_pred)
    rec_acc = accuracy_score(y_true, y_pred)
    rec_cm = confusion_matrix(y_true, y_pred)

    # Assert against saved Stage 6 results
    s6_m = s6_data["metrics"]
    assert np.isclose(rec_f1, s6_m["f1"]), f"F1 mismatch: {rec_f1} vs {s6_m['f1']}"
    assert np.isclose(rec_prec, s6_m["precision"]), "Precision mismatch!"
    assert np.isclose(rec_rec, s6_m["recall"]), "Recall mismatch!"
    assert np.isclose(rec_acc, s6_data["accuracy"]), "Accuracy mismatch!"
    assert np.array_equal(rec_cm, np.array(s6_data["confusion_matrix"])), "Confusion Matrix mismatch!"
    print("Reproduction verified successfully.")

    # 3. EXPORT CSV SUMMARIES
    # A. Final Results
    avg_prec = average_precision_score(y_true, y_prob)
    final_res = imp_df.copy()
    # Add reproduction row
    repro_row = {
        "step": "Stage 6 (Reproduction)",
        "baseline_f1": imp_df.iloc[0]["baseline_f1"],
        "new_f1": rec_f1,
        "delta": rec_f1 - imp_df.iloc[0]["baseline_f1"]
    }
    final_res = pd.concat([final_res, pd.DataFrame([repro_row])], ignore_index=True)
    # Add extra metrics for final state
    final_res["final_precision"] = np.nan
    final_res["final_recall"] = np.nan
    final_res["final_accuracy"] = np.nan
    final_res["final_avg_precision"] = np.nan
    final_res.loc[final_res.step.str.contains("Stage 6"), ["final_precision", "final_recall", "final_accuracy", "final_avg_precision"]] = [rec_prec, rec_rec, rec_acc, avg_prec]
    final_res.to_csv(res_dir / "final_results.csv", index=False)

    # B. Model Comparison
    comp_records = []
    for r in s5_data["all_cv_results"]:
        comp_records.append({
            "model": r["model"].upper(),
            "feature_mode": r["feature_mode"].upper(),
            "mean_f1": r["mean_f1"],
            "std_f1": r["std_f1"],
            "params": str(r["params"])
        })
    comp_df = pd.DataFrame(comp_records)
    # Best per model/mode
    best_comp = comp_df.loc[comp_df.groupby(["model", "feature_mode"])["mean_f1"].idxmax()].sort_values("mean_f1", ascending=False)
    best_comp.to_csv(res_dir / "stage5_model_comparison.csv", index=False)

    # C. Confusion Matrix
    cm_df = pd.DataFrame(rec_cm, index=["Actual Unsuccessful", "Actual Successful"], columns=["Predicted Unsuccessful", "Predicted Successful"])
    cm_df.to_csv(res_dir / "stage6_confusion_matrix.csv")

    # 4. ERROR ANALYSIS
    print("Performing error analysis...")
    raw_games = prep.load_games(parse_lists=True)
    # Validate one-to-one merge
    meta = raw_games[["appid", "name", "genres"]].copy()
    preds_meta = preds.merge(meta, on="appid", how="left")
    assert len(preds_meta) == 16259, "Metadata merge row count mismatch!"
    unmatched = preds_meta[preds_meta.name.isna()]
    if not unmatched.empty:
        print(f"Warning: {len(unmatched)} test games missing metadata!")

    # Calculate indicators
    preds_meta["tp"] = ((preds_meta.true_label == 1) & (preds_meta.pred_label == 1)).astype(int)
    preds_meta["tn"] = ((preds_meta.true_label == 0) & (preds_meta.pred_label == 0)).astype(int)
    preds_meta["fp"] = ((preds_meta.true_label == 0) & (preds_meta.pred_label == 1)).astype(int)
    preds_meta["fn"] = ((preds_meta.true_label == 1) & (preds_meta.pred_label == 0)).astype(int)

    # Genre Breakdown
    genres_exp = preds_meta.explode("genres")
    # Drop duplicates for AppID-Genre pairs (safety)
    genres_exp = genres_exp.dropna(subset=["genres"]).drop_duplicates(subset=["appid", "genres"])
    
    genre_errors = genres_exp.groupby("genres").agg(
        samples=("appid", "count"),
        tp=("tp", "sum"),
        tn=("tn", "sum"),
        fp=("fp", "sum"),
        fn=("fn", "sum")
    ).reset_index()

    # Calculate rates
    # FPR = FP / (FP + TN)
    genre_errors["fpr"] = (genre_errors.fp / (genre_errors.fp + genre_errors.tn)).replace([np.inf, -np.inf], np.nan)
    # FNR = FN / (FN + TP)
    genre_errors["fnr"] = (genre_errors.fn / (genre_errors.fn + genre_errors.tp)).replace([np.inf, -np.inf], np.nan)
    
    genre_errors = genre_errors[genre_errors.samples >= 10].sort_values("samples", ascending=False)
    genre_errors.to_csv(res_dir / "error_analysis_summary.csv", index=False)

    # 5. VISUALIZATIONS
    print("Generating figures...")
    sns.set_theme(style="whitegrid")

    # A. F1 Progress
    plt.figure(figsize=(10, 6))
    plt.plot(final_res["step"], final_res["new_f1"], marker='o', linestyle='-', linewidth=2, markersize=8)
    plt.title("Gemini Pipeline Performance Progression", fontsize=14, pad=15)
    plt.ylabel("Test F1 Score", fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.ylim(0.75, 0.79)
    plt.tight_layout()
    plt.savefig(fig_dir / "f1_progress.png", dpi=300)
    plt.close()

    # B. Model Comparison (CV)
    plt.figure(figsize=(12, 7))
    # Use best_comp for plotting
    plot_df = best_comp.copy()
    plot_df["label"] = plot_df["model"] + "\n(" + plot_df["feature_mode"] + ")"
    bars = plt.bar(plot_df["label"], plot_df["mean_f1"], yerr=plot_df["std_f1"], capsize=5, color=sns.color_palette("muted"))
    plt.title("Cross-Validation Performance Comparison (Mean F1 ± Std)", fontsize=14, pad=15)
    plt.ylabel("Mean CV F1 Score", fontsize=12)
    plt.ylim(0.70, 0.80)
    plt.tight_layout()
    plt.savefig(fig_dir / "model_comparison.png", dpi=300)
    plt.close()

    # C. Confusion Matrix Heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues', cbar=False, annot_kws={"size": 14})
    plt.title("Final Evaluation Confusion Matrix", fontsize=14, pad=15)
    plt.tight_layout()
    plt.savefig(fig_dir / "confusion_matrix.png", dpi=300)
    plt.close()

    # D. Feature Importance
    plt.figure(figsize=(10, 8))
    top_20 = pi_df.sort_values("importance_mean", ascending=False).head(20)
    sns.barplot(data=top_20, x="importance_mean", y="feature", hue="feature", palette="viridis", legend=False)
    plt.title("Top 20 Features by Permutation Importance (F1-score)", fontsize=14, pad=15)
    plt.xlabel("Importance Mean", fontsize=12)
    plt.ylabel("Feature Name", fontsize=12)
    plt.tight_layout()
    plt.savefig(fig_dir / "feature_importance.png", dpi=300)
    plt.close()

    # E. Precision-Recall Curve
    plt.figure(figsize=(8, 6))
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    plt.plot(recall, precision, label=f'Avg Precision = {avg_prec:.4f}', linewidth=2)
    plt.xlabel('Recall', fontsize=12)
    plt.ylabel('Precision', fontsize=12)
    plt.title('Precision-Recall Curve (Fixed Test Set)', fontsize=14, pad=15)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "precision_recall_curve.png", dpi=300)
    plt.close()

    print(f"Analysis complete. Results saved to {res_dir}")

if __name__ == "__main__":
    run()
