"""Run read-only checks on the local Gemini pipeline with uv run python scripts/verify_gemini.py."""

from contextlib import redirect_stdout
from io import StringIO
import json
import math
from unittest.mock import patch

import pandas as pd

from steam_success import config, evaluate, prep
from steam_success.gemini import common, stage0_baseline, stage1_cleaning, stage2_outliers

RESULTS = config.RESULTS_DIR / "gemini"


def check_features():
    raw = prep.load_games(parse_lists=True)
    stages = [
        ("Baseline", stage0_baseline),
        ("Cleaning", stage1_cleaning),
        ("Outliers", stage2_outliers),
    ]
    for name, stage in stages:
        # Capture the actual model inputs without fitting or logging results.
        with (
            patch.object(prep, "load_games", return_value=raw),
            patch.object(common, "run_experiment", return_value={"f1": None}) as fit,
            patch.object(common, "log_improvement"),
            redirect_stdout(StringIO()),
        ):
            stage.run()
        fit.assert_called_once()
        train, _, test, _ = fit.call_args.args
        if not train.columns.equals(test.columns):
            raise ValueError("Feature columns differ across the split")
        print(f"{name} features={train.shape[1]} train={len(train):,} test={len(test):,}")


def check_balancing():
    cv = json.loads((RESULTS / "stage5_modeling.json").read_text())["all_cv_results"]
    pairs = {}
    for run in cv:
        params = run["params"].copy()
        weight = params.pop("class_weight")
        key = (run["model"], run["feature_mode"], tuple(sorted(params.items())))
        score = sum(run["fold_scores"]) / len(run["fold_scores"])
        if not math.isclose(score, run["mean_f1"]) or weight in pairs.setdefault(key, {}):
            raise ValueError(f"Inconsistent CV entry for {key}")
        pairs[key][weight] = score

    print(f"Class weighting ({len(cv)} CV runs, balanced vs unweighted)")
    for name in sorted({key[0] for key in pairs}):
        diffs = [p["balanced"] - p[None] for k, p in pairs.items()
                 if k[0] == name and None in p and "balanced" in p]
        print(f"  {name.upper()} pairs={len(diffs)} improved={sum(d > 0 for d in diffs)} "
              f"declined={sum(d < 0 for d in diffs)} tied={diffs.count(0)}")


def check_predictions(ids):
    preds = pd.read_parquet(config.PROCESSED_DIR / "gemini/predictions/stage6_final_predictions.parquet")
    raw = pd.read_csv(config.GAMES_CSV, usecols=["appid", "estimated_owners"])
    labels = prep.add_label(raw[raw.appid.isin(ids)]).set_index("appid").success
    if not ids.is_unique or not preds.appid.is_unique or set(preds.appid) != set(ids):
        raise ValueError("Test IDs disagree")
    if not (labels.loc[preds.appid].to_numpy() == preds.true_label.to_numpy()).all():
        raise ValueError("Test labels disagree")
    f1 = evaluate.scores(preds.true_label, preds.pred_label)["f1"]
    saved = json.loads((RESULTS / "stage6_final_evaluation.json").read_text())["metrics"]["f1"]
    if not math.isclose(f1, saved):
        raise ValueError(f"Test F1 mismatch: saved={saved}, calculated={f1}")
    print(f"Test IDs and labels matched={len(ids):,} saved_F1={saved:.4f} calculated_F1={f1:.4f}")


def check_review_dates(ids):
    reviews = prep.clean_reviews(prep.load_reviews())
    cutoff = config.SNAPSHOT_DATE
    kept = reviews[reviews.timestamp_created_dt.le(cutoff) & reviews.appid.isin(ids)]
    print(f"Cutoff={cutoff} UTC reviews={len(kept):,} games={kept.appid.nunique():,}")
    for field in ["author_last_played_dt", "timestamp_updated_dt"]:
        later = kept[kept[field].gt(cutoff)]
        print(f"  {field} after cutoff: reviews={len(later):,} games={later.appid.nunique():,}")


if __name__ == "__main__":
    check_features()
    check_balancing()
    test_ids = evaluate.load_test_appids()
    check_predictions(test_ids)
    check_review_dates(test_ids)
