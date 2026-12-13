"""Shared helpers for the Claude Phase Two pipeline.

* paths for the Claude outputs (``results/claude``, ``data/processed/claude``)
* a cached copy of the raw Kaggle table (parsing the list columns takes ~10 s)
* the fixed model zoo used for the improvement table
* a train-only cross-validation helper that refits a *featurizer* inside every fold
* the scoring log that every stage appends to (``results/claude/all_scores.csv``)
"""

from __future__ import annotations

import os

# Resource limits: use at most half of the machine's cores (the user's machine is shared).
# Must be set before numpy / sklearn load their OpenMP / BLAS thread pools.
N_JOBS = max(1, min(4, (os.cpu_count() or 2) // 2))
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, str(N_JOBS))

from threadpoolctl import threadpool_limits

# The env vars above only help if numpy/sklearn are not imported yet; this caps the
# OpenMP (HistGradientBoosting) and BLAS (LogisticRegression) pools even if they are.
threadpool_limits(limits=N_JOBS)

import ast
import gc
import json
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from steam_success import config, evaluate, prep

SEED = config.RANDOM_STATE
RESULTS_DIR = config.RESULTS_DIR / "claude"
FIGURES_DIR = RESULTS_DIR / "figures"
PROCESSED_DIR = config.PROCESSED_DIR / "claude"
CACHE_DIR = PROCESSED_DIR / "cache"
for _d in (RESULTS_DIR, FIGURES_DIR, PROCESSED_DIR, CACHE_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Columns that are (or are derived from) the label -- never features.
LABEL_COLS = set(prep.LABEL_DERIVED) | {"owners_low_raw"}
ID_COLS = {"appid", "name", "release_date"}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------
# Raw data (cached)
# --------------------------------------------------------------------------

def _parse_tag_votes(s) -> dict:
    if not isinstance(s, str) or s in ("{}", "[]", ""):
        return {}
    v = ast.literal_eval(s)
    return v if isinstance(v, dict) else {k: np.nan for k in v}


def _count_items(s) -> int:
    """Number of items in a stringified list (screenshots, movies) without a full parse."""
    if not isinstance(s, str) or s in ("[]", ""):
        return 0
    return s.count("', '") + 1 if s.startswith("['") else len(ast.literal_eval(s))


def load_raw_games(refresh: bool = False) -> pd.DataFrame:
    """Raw Kaggle table (94,948 x 47) with list columns parsed exactly like Phase One
    (``prep._parse_list``), plus helper columns Phase One threw away:

    * ``tag_votes``  -- the {tag: votes} dict (Phase One kept only the keys)
    * ``n_screenshots``, ``n_movies``, ``n_package_subs``, ``len_about``, ``len_short_desc``

    To keep memory low, the long free-text / URL columns (descriptions, screenshots, movies,
    packages, ...) are replaced by a short placeholder ("x" where present, NaN where missing)
    after the helper counts are computed. No feature reads their content, and Phase One's
    ``clean_games`` only needs to know whether they are present (flags) before dropping them.
    """
    path = CACHE_DIR / "raw_games_slim.pkl"
    if path.exists() and not refresh:
        return pd.read_pickle(path)
    g = prep.load_games(parse_lists=False)
    g["tag_votes"] = g["tags"].map(_parse_tag_votes)
    for c in prep.LIST_COLS + prep.DICT_COLS:
        g[c] = g[c].map(prep._parse_list)
    g["n_screenshots"] = g.screenshots.map(_count_items)
    g["n_movies"] = g.movies.map(_count_items)
    g["n_package_subs"] = g.packages.fillna("").str.count("'text':")
    g["len_about"] = g.about_the_game.fillna("").str.len()
    g["len_short_desc"] = g.short_description.fillna("").str.len()
    for c in TEXT_COLS:
        g[c] = g[c].where(g[c].isna(), "x").astype("object")
    g.to_pickle(path)
    gc.collect()
    return g


TEXT_COLS = ["detailed_description", "about_the_game", "short_description", "reviews", "header_image",
             "website", "support_url", "support_email", "notes", "screenshots", "movies", "packages",
             "metacritic_url"]


def load_raw_reviews(refresh: bool = False) -> pd.DataFrame:
    """Raw Zenodo reviews (no text), cached as parquet."""
    path = CACHE_DIR / "raw_reviews.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    r = prep.load_reviews()
    r.to_parquet(path, index=False)
    return r


def owners_low(estimated_owners: pd.Series) -> pd.Series:
    return estimated_owners.str.split(" - ").str[0].astype("int64")


def label(df: pd.DataFrame) -> pd.Series:
    """success = owners_low >= 50,000 (Phase One definition)."""
    return owners_low(df.estimated_owners).ge(config.SUCCESS_THRESHOLD).astype("int8")


# --------------------------------------------------------------------------
# Models -- held FIXED across baseline / cleaning / transformation / selection
# --------------------------------------------------------------------------

MODEL_NAMES = ("hgb", "lr", "rf")
MAIN_MODEL = "hgb"
MODEL_DESCRIPTIONS = {
    "hgb": "HistGradientBoostingClassifier(random_state=42), sklearn defaults",
    "lr": "LogisticRegression(max_iter=1000), sklearn defaults, no internal scaling",
    "rf": "RandomForestClassifier(n_estimators=300, random_state=42)",
}


def make_model(name: str):
    if name == "hgb":
        return HistGradientBoostingClassifier(random_state=SEED)
    if name == "lr":
        return LogisticRegression(max_iter=1000)
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, n_jobs=N_JOBS, random_state=SEED)
    raise ValueError(name)


def _model_input(name: str, X: pd.DataFrame) -> pd.DataFrame:
    """HGB handles NaN natively. LR/RF cannot, so NaN -> 0 is applied as a fixed part of
    the *model interface* (identical at every step, so it does not bias the deltas)."""
    X = X.astype("float64")
    return X if name == "hgb" else X.fillna(0.0)


def fit_predict_proba(model, name: str, Xtr, ytr, Xte_list):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(_model_input(name, Xtr), ytr)
    return [model.predict_proba(_model_input(name, X))[:, 1] for X in Xte_list]


# --------------------------------------------------------------------------
# Featurizers and train-only cross-validation
# --------------------------------------------------------------------------

class Featurizer:
    """fit_transform(train_df, y) -> X_train ; transform(other_df) -> X_other.

    Anything learned from data (top-k categories, frequencies, target encodings,
    winsorizing quantiles, scaling) is learned in ``fit_transform`` from the rows
    passed in -- i.e. the training split, or the training folds inside CV.
    """

    def fit_transform(self, df: pd.DataFrame, y: pd.Series) -> pd.DataFrame:  # pragma: no cover
        raise NotImplementedError

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:  # pragma: no cover
        raise NotImplementedError


class ColumnsFeaturizer(Featurizer):
    """Use a fixed list of (already numeric) columns as-is."""

    def __init__(self, cols: list[str]):
        self.cols = list(cols)

    def fit_transform(self, df, y):
        return df[self.cols].astype("float64")

    def transform(self, df):
        return df[self.cols].astype("float64")


def numeric_feature_cols(df: pd.DataFrame, exclude: set[str] = frozenset()) -> list[str]:
    bad = LABEL_COLS | ID_COLS | set(exclude)
    return [c for c in df.columns if c not in bad and (df[c].dtype.kind in "biuf")]


def assert_no_label_leak(cols) -> None:
    leaked = sorted(set(cols) & (LABEL_COLS | {"estimated_owners"}))
    assert not leaked, f"label-derived columns used as features: {leaked}"


@dataclass
class StageData:
    """Row tables for one pipeline state. ``train`` may lose rows (cleaning);
    ``test`` must always be exactly the fixed test appids."""
    name: str
    train: pd.DataFrame
    test: pd.DataFrame
    make_featurizer: Callable[[], Featurizer]
    notes: str = ""
    train_fit_mask: pd.Series | None = None  # rows of `train` that may be used for FITTING (cleaning of noisy tuples)
    meta: dict = field(default_factory=dict)

    def check(self) -> None:
        test_ids = set(evaluate.load_test_appids())
        assert len(self.test) == len(test_ids) and set(self.test.appid) == test_ids, \
            f"{self.name}: test set must be exactly the fixed test appids"
        assert not set(self.train.appid) & test_ids, f"{self.name}: train/test overlap"


def cv_folds(y: pd.Series, n_splits: int = 5):
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y)


def cv_oof(data: StageData, model_name: str = MAIN_MODEL, n_splits: int = 5, model=None) -> np.ndarray:
    """Out-of-fold probabilities on the TRAINING split.

    The featurizer is refit inside every fold. Rows excluded by ``train_fit_mask``
    are not used for fitting but ARE scored when they fall in the validation fold,
    so cleaning cannot "improve" the score by deleting hard validation rows.
    """
    tr = data.train.reset_index(drop=True)
    y = tr.success.astype(int)
    fit_ok = (np.ones(len(tr), bool) if data.train_fit_mask is None
              else data.train_fit_mask.reset_index(drop=True).to_numpy())
    oof = np.zeros(len(tr))
    for fit_idx, val_idx in cv_folds(y, n_splits):
        fit_idx = fit_idx[fit_ok[fit_idx]]
        f = data.make_featurizer()
        X_fit = f.fit_transform(tr.iloc[fit_idx], y.iloc[fit_idx])
        X_val = f.transform(tr.iloc[val_idx])
        m = clone(model) if model is not None else make_model(model_name)
        oof[val_idx] = fit_predict_proba(m, model_name, X_fit, y.iloc[fit_idx], [X_val])[0]
    return oof


def cv_f1(data: StageData, model_name: str = MAIN_MODEL, threshold: float = 0.5, **kw) -> dict:
    tr_y = data.train.success.astype(int).to_numpy()
    oof = cv_oof(data, model_name, **kw)
    # per-fold F1 so a standard error can be reported
    f1s = [f1_score(tr_y[v], oof[v] >= threshold) for _, v in cv_folds(pd.Series(tr_y))]
    return {"cv_f1": float(np.mean(f1s)), "cv_f1_se": float(np.std(f1s, ddof=1) / np.sqrt(len(f1s))),
            "oof": oof}


def fit_test(data: StageData, model_name: str, threshold: float = 0.5, model=None) -> dict:
    """Fit on the (cleaned) training split, score on the fixed test split."""
    data.check()
    tr = data.train if data.train_fit_mask is None else data.train[data.train_fit_mask.to_numpy()]
    f = data.make_featurizer()
    Xtr = f.fit_transform(tr, tr.success.astype(int))
    Xte = f.transform(data.test)
    assert_no_label_leak(Xtr.columns)
    assert list(Xtr.columns) == list(Xte.columns)
    m = clone(model) if model is not None else make_model(model_name)
    t = time.time()
    proba = fit_predict_proba(m, model_name, Xtr, tr.success.astype(int), [Xte])[0]
    y_te = data.test.success.astype(int).to_numpy()
    s = evaluate.scores(y_te, (proba >= threshold).astype(int))
    return {**s, "proba": proba, "y_test": y_te, "appid": data.test.appid.to_numpy(),
            "n_train": len(tr), "n_features": Xtr.shape[1], "features": list(Xtr.columns),
            "fit_seconds": round(time.time() - t, 1), "model": m, "featurizer": f}


# --------------------------------------------------------------------------
# Scoring log
# --------------------------------------------------------------------------

class ScoreLog:
    """Append-only list of every score the pipeline computes; saved as CSV."""

    def __init__(self, path: Path = RESULTS_DIR / "all_scores.csv"):
        self.path = path
        self.rows: list[dict] = []

    def add(self, stage: str, step: str, model: str, res: dict, **extra) -> dict:
        row = {"stage": stage, "step": step, "model": model,
               **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()
                  if k in ("f1", "precision", "recall", "accuracy", "cv_f1", "cv_f1_se", "n_train",
                           "n_features", "fit_seconds", "threshold")},
               **extra}
        self.rows.append(row)
        self.save()
        return row

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def save(self) -> None:
        self.frame().to_csv(self.path, index=False)


def save_json(obj, path: Path) -> None:
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def save_predictions(name: str, res: dict, threshold: float = 0.5) -> Path:
    """Per-row test predictions so any two steps can be compared with a paired bootstrap."""
    path = PROCESSED_DIR / "predictions" / f"{name}.parquet"
    path.parent.mkdir(exist_ok=True)
    pd.DataFrame({"appid": res["appid"], "y_true": res["y_test"], "proba": res["proba"],
                  "y_pred": (res["proba"] >= threshold).astype("int8")}).to_parquet(path, index=False)
    return path
