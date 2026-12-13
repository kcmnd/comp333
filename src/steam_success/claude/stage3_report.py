"""Summarise the stage 3 popularity comparison from the saved CSVs.

    uv run python -m steam_success.claude.stage3_report

Writes results/claude/stage3_popularity_comparison.csv: for each variant, CV F1 at its chosen k
and at k = all, the PAIRED difference to variant A on the same five folds (mean and standard
error of the per-fold differences), and the share of A's "skill above chance" the variant keeps.

Skill above chance: a classifier that calls every game successful gets F1 = 2p / (1 + p) with
p = 15.0% positives, i.e. about 0.261, and F1 can't usefully go below that. The share
(F1_variant - F1_chance) / (F1_A - F1_chance) says how much of the achievable improvement over
that floor survives when the feature group is removed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from steam_success.claude import common as C

R = C.RESULTS_DIR
FOLDS = [f"fold{i}" for i in range(1, 6)]


def chance_f1(p: float) -> float:
    return 2 * p / (1 + p)


def build() -> pd.DataFrame:
    cv = pd.read_csv(R / "stage3_cv_by_k.csv")
    var = pd.read_csv(R / "stage3_variants.csv")
    train_p = 0.1503  # positives in the training split (stratified split: 15.03%, same as test)
    f0 = chance_f1(train_p)
    rows = []
    a_chosen = cv[(cv.variant == "A_all") & cv.chosen].iloc[0]
    a_all = cv[(cv.variant == "A_all") & (cv.k == "all")].iloc[0]
    for v in cv.variant.unique():
        ch = cv[(cv.variant == v) & cv.chosen].iloc[0]
        al = cv[(cv.variant == v) & (cv.k == "all")].iloc[0]
        d_ch = ch[FOLDS].to_numpy(float) - a_chosen[FOLDS].to_numpy(float)
        d_al = al[FOLDS].to_numpy(float) - a_all[FOLDS].to_numpy(float)
        t = var[(var.variant == v)].set_index("model")
        pred = pd.read_parquet(C.PROCESSED_DIR / "predictions" / f"3_{v}_k{ch.k}__hgb.parquet")
        rows.append({
            "variant": v, "chosen_k": ch.k, "n_features_after_filter": round(ch.n_after_filter_mean),
            "cv_f1_chosen_k": round(ch.cv_f1, 4), "cv_f1_se": round(ch.cv_f1_se, 4),
            "paired_delta_vs_A": round(d_ch.mean(), 4),
            "paired_delta_se": round(d_ch.std(ddof=1) / np.sqrt(5), 4),
            "folds_worse_than_A": int((d_ch < 0).sum()),
            "cv_f1_k_all": round(al.cv_f1, 4), "paired_delta_vs_A_k_all": round(d_al.mean(), 4),
            "share_of_A_skill_above_chance": round((ch.cv_f1 - f0) / (a_chosen.cv_f1 - f0), 3),
            "test_f1_hgb": t.loc["hgb", "f1"], "test_f1_lr": t.loc["lr", "f1"], "test_f1_rf": t.loc["rf", "f1"],
            "test_auc_hgb": round(roc_auc_score(pred.y_true, pred.proba), 4),
            "test_ap_hgb": round(average_precision_score(pred.y_true, pred.proba), 4),
        })
    out = pd.DataFrame(rows)
    out.attrs["chance_f1"] = f0
    out.to_csv(R / "stage3_popularity_comparison.csv", index=False)
    return out


def top_features(n: int = 12) -> pd.DataFrame:
    cols = {}
    for f in sorted(R.glob("stage3_selected_*.csv")):
        v = f.stem.removeprefix("stage3_selected_")
        s = pd.read_csv(f)
        cols[v] = [f"{r.feature} ({r.perm_importance_ap:.3f})" for r in s.head(n).itertuples()]
    return pd.DataFrame(cols)


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    out = build()
    print(f"chance F1 (all-positive) = {out.attrs['chance_f1']:.4f}")
    print(out.T.to_string())
    print(top_features().to_string())
