"""Refit Gemini Stage 0 and refresh its rows in the direct prediction comparison."""

import csv

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from steam_success import config, evaluate, prep
from steam_success.gemini import common

RESULTS = config.RESULTS_DIR
LABELS = config.ROOT / "prompts/05_direct_llm_prediction/inputs/sample_300_labels.csv"
MODEL = "gemini_pipeline_baseline_hgb"
COLUMN = "gemini_pipeline_baseline_pred"


def fit_baseline():
    # Same inputs and estimator as stage0_baseline.run(), retaining predictions by ID
    # instead of appending another baseline to the original improvement table.
    raw = prep.load_games(parse_lists=True)
    games = prep.add_label(raw[raw.estimated_owners.ne("0 - 0")].copy())
    train, test = evaluate.split(games)
    if (len(train), len(test)) != (65033, 16259) or not games.appid.is_unique:
        raise ValueError("Unexpected Gemini train/test split")
    X_train, y_train, X_test, y_test = common.prepare_datasets(train, test)
    if not X_test.index.equals(test.index) or not y_test.index.equals(test.index):
        raise ValueError("Test rows no longer align with game IDs")
    model = common.get_base_model().fit(X_train, y_train)
    return pd.DataFrame({"appid": test.appid, "y_true": y_test, COLUMN: model.predict(X_test)})


def metrics(df, scope):
    y, p = df.y_true.to_numpy(), df[COLUMN].to_numpy()
    scores = evaluate.scores(y, p)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    # Match the comparison cell's 2,000 bootstrap samples and seed.
    rng = np.random.RandomState(42)
    hits = y * p
    totals = y + p
    draws = []
    for _ in range(2000):
        idx = rng.randint(0, len(y), len(y))
        denom = totals[idx].sum()
        draws.append(2 * hits[idx].sum() / denom if denom else 0.0)
    low, high = np.percentile(draws, [2.5, 97.5])
    return dict(model=MODEL, scope=scope, n_games=len(y),
                **{k: round(v, 4) for k, v in scores.items()},
                tp=tp, fp=fp, fn=fn, tn=tn, f1_ci95_low=round(low, 4),
                f1_ci95_high=round(high, 4), coverage=1.0, note="Gemini Stage 0 rerun")


def main():
    sample_path = RESULTS / "pipeline_sample_predictions.csv"
    table_path = RESULTS / "pipeline_vs_direct_llm.csv"
    sample = pd.read_csv(sample_path)
    labels = pd.read_csv(LABELS).rename(columns={"success": "y_true"})
    if len(labels) != 300 or labels.y_true.sum() != 45 or not labels.appid.is_unique:
        raise ValueError("Expected 300 distinct games with 45 successes")
    pd.testing.assert_frame_equal(sample[labels.columns], labels)
    full = fit_baseline()
    matched = full.set_index("appid").loc[sample.appid]
    np.testing.assert_array_equal(matched.y_true, sample.y_true)
    sample[COLUMN] = matched[COLUMN].to_numpy()
    rows = [metrics(sample, "sample_300"), metrics(full, "full_test_16259")]
    if rows[1]["f1"] != 0.7642:
        raise ValueError("Failed to reproduce the published Gemini baseline")
    with table_path.open(newline="") as f:
        reader = csv.DictReader(f)
        others = [r for r in reader if r["model"] != MODEL]
    start = next(i for i, row in enumerate(others) if row["model"] == "gemini_pipeline_final")
    others[start:start] = rows
    sample.to_csv(sample_path, index=False)
    with table_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=reader.fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(others)
    for row in rows:
        print(row["scope"], "F1", row["f1"], "95% CI", row["f1_ci95_low"], row["f1_ci95_high"])
    for batch, group in sample.groupby("batch"):
        print("Batch", batch, "F1", round(evaluate.scores(group.y_true, group[COLUMN])["f1"], 4))


if __name__ == "__main__":
    main()
