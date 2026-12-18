"""Test Claude's cutoff suggestion on the Gemini HGB using only training games."""

import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold

from steam_success import config, evaluate, prep
from steam_success.gemini import common

STAGE5 = config.RESULTS_DIR / "gemini/stage5_modeling.json"


def check_inputs():
    missing = []
    for path, url in [
        (config.GAMES_CSV, f"https://www.kaggle.com/datasets/{config.KAGGLE_DATASET}"),
        (config.REVIEWS_CSV, f"https://zenodo.org/records/{config.ZENODO_RECORD}"),
    ]:
        if not path.is_file():
            missing.append(f"Missing {path}. Download {path.name} from {url} and place it there.")
    if missing:
        missing.append("Or run the separate download command from the repository root: uv run steam-download")
    for path in (config.TEST_APPIDS, STAGE5):
        if not path.is_file():
            missing.append(f"Missing {path}. Restore with: git restore -- {path.relative_to(config.ROOT)}")
    if missing:
        raise SystemExit("\n".join(missing + ["Then rerun: uv run --offline python scripts/gemini_threshold.py"]))


def training_data():
    raw = prep.load_games()
    test_ids = evaluate.load_test_appids()
    raw = raw.loc[raw.estimated_owners.ne("0 - 0")]
    if not (test_ids.is_unique and len(test_ids) == 16259 and test_ids.isin(raw.appid).all()):
        raise ValueError("The fixed test IDs do not match the labeled games.")
    raw = raw.loc[~raw.appid.isin(test_ids)].copy()
    if not (raw.appid.is_unique and len(raw) == 65033):
        raise ValueError("Expected 65,033 unique training games and 16,259 unique excluded test IDs.")

    # Defer the two data-dependent fills in clean_games to each fit. Leave
    # recoverable -1 percentages intact so clean_games rebuilds them from counts.
    raw["required_age"] = raw.required_age.mask(raw.required_age.eq(-1))
    unknown = raw.pct_pos_total.eq(-1) & (raw.positive + raw.negative).eq(0)
    raw["pct_pos_total"] = raw.pct_pos_total.mask(unknown)
    games = prep.add_label(prep.clean_games(raw))

    # Only these per-game aggregates are shared across fits. No cross-game statistics.
    reviews = prep.clean_reviews(prep.load_reviews())
    eligible = reviews.timestamp_created_dt.le(config.SNAPSHOT_DATE)
    return games, prep.aggregate_reviews(reviews.loc[eligible], games.appid)


def probabilities(train, valid, reviews, params):
    fills = {"required_age": train.required_age.mode().iloc[0], "pct_pos_total": train.pct_pos_total.median()}
    train, valid = common.treat_outliers_leak_free(train.fillna(fills), valid.fillna(fills))

    # Gemini Stage 5, full features. Reuse the per-game review table across folds.
    def transform(frame):
        return prep.add_log_features(prep.join_reviews(prep.add_date_features(frame), reviews))

    train, valid = common.add_normalized_features_leak_free(transform(train), transform(valid))
    train, valid = common.encode_categoricals_leak_free(train, valid)
    x_train, y_train, x_valid, y_valid = common.prepare_datasets(train, valid)
    if not np.array_equal(y_valid, valid.success):
        raise ValueError("Validation labels changed during preprocessing.")
    model = HistGradientBoostingClassifier(
        **params, random_state=config.RANDOM_STATE, categorical_features="from_dtype"
    )
    model.fit(x_train, y_train)
    return model.predict_proba(x_valid)[:, 1]


def best_cutoff(y, prob):
    """Maximize pooled inner F1 over distinct scores. Break ties toward the lowest cutoff."""
    precision, recall, cutoffs = precision_recall_curve(y, prob)
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    return cutoffs[np.argmax(f1[:-1])]


def folds(games):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    return cv.split(games, games.success)


def main():
    check_inputs()
    winner = json.loads(STAGE5.read_text())["best_config"]
    if (winner["model"], winner["feature_mode"]) != ("hgb", "full"):
        raise ValueError("Expected the original full-feature HGB configuration.")
    params = winner["params"]
    games, reviews = training_data()
    print(f"{len(games):,} training games, {games.success.sum():,} successes. HGB {params}")
    print("Fold   Games    Cutoff    Default F1    Tuned F1     Change")
    default = np.zeros(len(games), dtype=bool)
    tuned = np.zeros_like(default)
    scores = []
    for fold, (fit, holdout) in enumerate(folds(games), 1):
        train, valid = games.iloc[fit], games.iloc[holdout]
        inner = np.full(len(train), np.nan)
        for inner_fit, inner_valid in folds(train):
            inner[inner_valid] = probabilities(train.iloc[inner_fit], train.iloc[inner_valid], reviews, params)
        cutoff = best_cutoff(train.success, inner)

        prob = probabilities(train, valid, reviews, params)
        default[holdout] = prob > 0.5  # HGB predict() assigns exact ties to class 0.
        tuned[holdout] = prob >= cutoff
        base, new = (f1_score(valid.success, pred[holdout]) for pred in (default, tuned))
        scores.append((base, new))
        print(f"{fold:4} {len(valid):7} {cutoff:9.6f} {base:13.6f} {new:11.6f} {new-base:+10.6f}", flush=True)

    base, new = np.mean(scores, axis=0)
    print(f"Mean fold F1: {base:.6f} -> {new:.6f} ({new-base:+.6f})")
    for name, pred in [("Default", default), ("Tuned", tuned)]:
        tn, fp, fn, tp = confusion_matrix(games.success, pred).ravel()
        print(f"{name} pooled: F1 {f1_score(games.success, pred):.6f}, TP {tp}, FP {fp}, FN {fn}, TN {tn}")


if __name__ == "__main__":
    main()
