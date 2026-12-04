"""Phase Two evaluation harness (set-up only).

One fixed held-out test set (by appid) and one main metric (binary F1 on the
"successful" class) are used for EVERY comparison required by the project:
baseline vs. each data-preparation step, LLM A vs. LLM B, and the trained
pipeline vs. direct LLM prediction.
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from steam_success import config


def make_test_split(games: pd.DataFrame, overwrite: bool = False) -> pd.Series:
    """Create (once) and persist the held-out test appids, stratified on `success`.

    `games` must be the labelled table (81,292 rows, column `success`).
    The file is committed so that every teammate and the Colab use the same rows.
    """
    path = config.TEST_APPIDS
    if path.exists() and not overwrite:
        return load_test_appids()
    _, test = train_test_split(
        games[["appid", "success"]], test_size=config.TEST_SIZE,
        stratify=games.success, random_state=config.RANDOM_STATE,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    test.sort_values("appid")[["appid"]].to_csv(path, index=False)
    return test.appid


def load_test_appids() -> pd.Series:
    return pd.read_csv(config.TEST_APPIDS).appid


def split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split any table that has an `appid` column into (train, test) using the fixed test ids."""
    is_test = df.appid.isin(set(load_test_appids()))
    return df[~is_test].copy(), df[is_test].copy()


def scores(y_true, y_pred) -> dict:
    return {
        "f1": f1_score(y_true, y_pred, pos_label=1),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=1),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def improvement_row(step: str, baseline_f1: float, new_f1: float) -> dict:
    return {"step": step, "baseline_f1": round(baseline_f1, 4), "new_f1": round(new_f1, 4),
            "delta": round(new_f1 - baseline_f1, 4)}
