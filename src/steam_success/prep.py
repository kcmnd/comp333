"""Phase One data preparation, step by step.

Each public function takes a DataFrame and returns a new one, so the
Phase Two notebook can retrain after every step (cleaning -> transformation
-> feature selection) and measure the change against the baseline.

Order used in Phase One:
    games   = load_games()
    reviews = load_reviews()
    games   = clean_games(games)          # 1. null / disguised-null handling
    reviews = clean_reviews(reviews)
    games   = treat_outliers(games)       # 2. outliers
    games   = add_label(games)            # 3. transformation ...
    games   = add_date_features(games)
    games   = join_reviews(games, aggregate_reviews(reviews, games.appid))
    games   = add_log_features(games)
    games   = add_normalized_features(games)
    games   = encode_categoricals(games)
"""

from __future__ import annotations

import ast

import numpy as np
import pandas as pd

from steam_success import config

# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------

LIST_COLS = ["genres", "categories", "developers", "publishers", "supported_languages", "full_audio_languages"]
DICT_COLS = ["tags"]  # {'FPS': 8078, ...}: tag -> number of user votes

REVIEW_COLS = [
    "recommendationid", "appid", "author_steamid", "author_num_games_owned",
    "author_num_reviews", "author_playtime_forever", "author_playtime_last_two_weeks",
    "author_playtime_at_review", "author_last_played", "language", "timestamp_created",
    "timestamp_updated", "voted_up", "votes_up", "votes_funny", "weighted_vote_score",
    "comment_count", "steam_purchase", "received_for_free", "written_during_early_access",
]


def _parse_list(s) -> list:
    if not isinstance(s, str) or s in ("[]", "{}", ""):
        return []
    v = ast.literal_eval(s)
    return list(v.keys()) if isinstance(v, dict) else list(v)


def load_games(path=config.GAMES_CSV, parse_lists: bool = True) -> pd.DataFrame:
    """Raw Kaggle games table (94,948 x 47). List/dict strings become Python lists."""
    g = pd.read_csv(path)
    if parse_lists:
        for c in LIST_COLS + DICT_COLS:
            g[c] = g[c].map(_parse_list)
    return g


def load_reviews(path=config.REVIEWS_CSV, with_text: bool = False) -> pd.DataFrame:
    """Raw Zenodo reviews table (1,048,148 rows). review_text is skipped by default (memory)."""
    header = pd.read_csv(path, nrows=0).columns
    cols = [c for c in header if with_text or c != "review_text"]
    r = pd.read_csv(path, usecols=cols, low_memory=False)
    for c in ("timestamp_created", "timestamp_updated", "author_last_played"):
        if c in r:
            r[c + "_dt"] = pd.to_datetime(r[c], unit="s", errors="coerce")
    return r


# --------------------------------------------------------------------------
# Missing-value profiling (Figure 2)
# --------------------------------------------------------------------------

def missing_report(raw: pd.DataFrame) -> pd.DataFrame:
    """Explicit (NaN) and disguised (-1, 0, '0 - 0', []) missing values per column.

    Expects list columns already parsed (load_games(parse_lists=True)).
    """
    n = len(raw)
    checks = {
        "user_score = 0": raw.user_score.eq(0),
        "score_rank (NaN)": raw.score_rank.isna(),
        "metacritic_url (NaN)": raw.metacritic_url.isna(),
        "metacritic_score = 0": raw.metacritic_score.eq(0),
        "pct_pos_recent = -1": raw.pct_pos_recent.eq(-1),
        "reviews (NaN)": raw.reviews.isna(),
        "notes (NaN)": raw.notes.isna(),
        "website (NaN)": raw.website.isna(),
        "support_url (NaN)": raw.support_url.isna(),
        "pct_pos_total = -1": raw.pct_pos_total.eq(-1),
        "num_reviews_total = -1": raw.num_reviews_total.eq(-1),
        "tags = []": raw.tags.str.len().eq(0),
        "support_email (NaN)": raw.support_email.isna(),
        'estimated_owners = "0 - 0"': raw.estimated_owners.eq("0 - 0"),
        "categories = []": raw.categories.str.len().eq(0),
        "publishers = []": raw.publishers.str.len().eq(0),
        "about_the_game (NaN)": raw.about_the_game.isna(),
        "developers = []": raw.developers.str.len().eq(0),
        "genres = []": raw.genres.str.len().eq(0),
        "detailed_description (NaN)": raw.detailed_description.isna(),
        "supported_languages = []": raw.supported_languages.str.len().eq(0),
        "short_description (NaN)": raw.short_description.isna(),
        "required_age = -1": raw.required_age.eq(-1),
        "name (NaN)": raw.name.isna(),
    }
    out = pd.DataFrame({"count": {k: int(v.sum()) for k, v in checks.items()}})
    out["pct"] = 100 * out["count"] / n
    return out.sort_values("pct", ascending=False)


# --------------------------------------------------------------------------
# Step 1 -- cleaning (null values)
# --------------------------------------------------------------------------

DROP_MOSTLY_EMPTY = ["score_rank", "user_score", "pct_pos_recent", "reviews", "metacritic_url"]
FLAG_THEN_DROP = {"metacritic_score": "has_metacritic", "website": "has_website",
                  "support_email": "has_support_email", "notes": "has_notes"}


def clean_games(raw: pd.DataFrame) -> pd.DataFrame:
    g = raw.copy()

    # Ignore the tuple: class label missing ("0 - 0" owners)
    g = g[g.estimated_owners.ne("0 - 0")].copy()

    # Presence flags, then drop (89%-99.96% missing)
    g["has_metacritic"] = g.metacritic_score.gt(0).astype("int8")
    for col, flag in list(FLAG_THEN_DROP.items())[1:]:
        g[flag] = g[col].notna().astype("int8")
    g = g.drop(columns=DROP_MOSTLY_EMPTY + list(FLAG_THEN_DROP))

    # Global constants
    g["name"] = g["name"].fillna("Unknown")
    for c in ["genres", "categories", "developers", "publishers", "tags"]:
        g[c] = g[c].map(lambda v: v if len(v) else ["Unknown"])
    g.loc[g.required_age.eq(-1), "required_age"] = int(g.required_age[g.required_age.ge(0)].mode()[0])

    # Rebuild from other columns. positive + negative is the trusted total (Phase One, Data Integration).
    pos_neg = g.positive + g.negative
    g.loc[g.num_reviews_total.eq(-1), "num_reviews_total"] = pos_neg
    g["no_reviews"] = pos_neg.eq(0).astype("int8")
    rebuilt = g.pct_pos_total.eq(-1) & pos_neg.gt(0)
    g.loc[rebuilt, "pct_pos_total"] = (100 * g.positive / pos_neg)[rebuilt].round()
    median_pct = g.loc[g.pct_pos_total.ge(0), "pct_pos_total"].median()
    g.loc[g.pct_pos_total.eq(-1), "pct_pos_total"] = median_pct

    return g.reset_index(drop=True)


def clean_reviews(raw: pd.DataFrame) -> pd.DataFrame:
    r = raw.copy()
    # 3 reviews with no playtime fields at all (forever / last_two_weeks / last_played all NaN)
    no_playtime = r[["author_playtime_forever", "author_playtime_last_two_weeks"]].isna().all(axis=1)
    r = r[~no_playtime].copy()
    # NaN playtime_at_review <- author's playtime_forever (+ flag)
    r["playtime_at_review_imputed"] = r.author_playtime_at_review.isna().astype("int8")
    r["author_playtime_at_review"] = r.author_playtime_at_review.fillna(r.author_playtime_forever)
    # 0 games owned = private profile = unknown
    r["author_num_games_owned"] = r.author_num_games_owned.replace(0, np.nan)
    # uint32 overflow in votes_funny (values near 2^32 - 1)
    r.loc[r.votes_funny.gt(1_000_000), "votes_funny"] = 0
    return r.reset_index(drop=True)


# --------------------------------------------------------------------------
# Step 2 -- outliers
# --------------------------------------------------------------------------

def iqr_fences(s: pd.Series, k: float = 1.5) -> tuple[float, float]:
    q1, q3 = s.quantile([0.25, 0.75])
    return q1 - k * (q3 - q1), q3 + k * (q3 - q1)


def iqr_outliers(s: pd.Series, k: float = 1.5) -> pd.Series:
    lo, hi = iqr_fences(s, k)
    return s.lt(lo) | s.gt(hi)


def zscore_outliers(s: pd.Series, thresh: float = 3.0) -> pd.Series:
    z = (s - s.mean()) / s.std()
    return z.abs().gt(thresh)


def outlier_summary(g: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = g[c].astype(float)
        ls = np.log1p(s.clip(lower=0))
        lo, hi = iqr_fences(s)
        rows.append({
            "column": c, "iqr_upper_fence": hi, "iqr_flagged": int(iqr_outliers(s).sum()),
            "z_flagged": int(zscore_outliers(s).sum()),
            "log_iqr_upper_fence(raw units)": float(np.expm1(iqr_fences(ls)[1])),
            "log_iqr_flagged": int(iqr_outliers(ls).sum()), "log_z_flagged": int(zscore_outliers(ls).sum()),
        })
    return pd.DataFrame(rows).set_index("column")


WINSORIZE_COLS = [
    "price", "dlc_count", "achievements", "recommendations", "positive", "negative",
    "num_reviews_total", "num_reviews_recent", "peak_ccu",
    "average_playtime_forever", "median_playtime_forever",
]


def treat_outliers(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    # Real errors: an *average* playtime above 100,000 minutes is impossible
    g["average_playtime_forever"] = g.average_playtime_forever.clip(upper=config.PLAYTIME_CAP_MINUTES)
    # Real extremes are kept, but flagged
    g["is_free"] = g.price.eq(0).astype("int8")
    g["price_extreme"] = g.price.ge(config.PRICE_EXTREME_USD).astype("int8")
    # Winsorized copies (1st/99th pct) for scale-sensitive models; raw columns are kept
    for c in WINSORIZE_COLS:
        lo, hi = g[c].quantile([0.01, 0.99])
        g[f"{c}_w"] = g[c].clip(lo, hi)
    return g


# --------------------------------------------------------------------------
# Step 3 -- transformation
# --------------------------------------------------------------------------

OWNER_RANGES = [
    "0 - 20000", "20000 - 50000", "50000 - 100000", "100000 - 200000", "200000 - 500000",
    "500000 - 1000000", "1000000 - 2000000", "2000000 - 5000000", "5000000 - 10000000",
    "10000000 - 20000000", "20000000 - 50000000", "50000000 - 100000000",
    "100000000 - 200000000", "200000000 - 500000000",
]

# Columns derived from the label -- NEVER use these as model features.
LABEL_DERIVED = ["estimated_owners", "owners_low", "owners_high", "owners_mid", "owners_bin", "success"]


def add_label(g: pd.DataFrame, threshold: int = config.SUCCESS_THRESHOLD) -> pd.DataFrame:
    g = g.copy()
    bounds = g.estimated_owners.str.split(" - ", expand=True).astype("int64")
    g["owners_low"], g["owners_high"] = bounds[0], bounds[1]
    g["owners_mid"] = (g.owners_low + g.owners_high) // 2
    g["owners_bin"] = g.estimated_owners.map({r: i for i, r in enumerate(OWNER_RANGES)}).astype("int8")
    g["success"] = g.owners_low.ge(threshold).astype("int8")
    return g


def add_date_features(g: pd.DataFrame, snapshot=config.SNAPSHOT_DATE) -> pd.DataFrame:
    g = g.copy()
    d = pd.to_datetime(g.release_date, errors="coerce")
    g["release_date"] = d
    g["release_year"] = d.dt.year
    g["release_month"] = d.dt.month
    g["release_dow"] = d.dt.dayofweek
    g["age_days"] = (snapshot - d).dt.days
    g["recent_release"] = g.age_days.lt(config.RECENT_RELEASE_DAYS).astype("int8")
    return g


def aggregate_reviews(r: pd.DataFrame, appids: pd.Series | None = None) -> pd.DataFrame:
    """One row per appid from the one-row-per-review Zenodo table."""
    if appids is not None:
        r = r[r.appid.isin(appids)]
    agg = r.groupby("appid").agg(
        rv_count=("recommendationid", "size"),
        rv_pct_up=("voted_up", "mean"),
        rv_mean_playtime_at_review=("author_playtime_at_review", "mean"),
        rv_median_playtime_forever=("author_playtime_forever", "median"),
        rv_mean_votes_up=("votes_up", "mean"),
        rv_mean_weighted_vote_score=("weighted_vote_score", "mean"),
        rv_pct_steam_purchase=("steam_purchase", "mean"),
        rv_pct_received_for_free=("received_for_free", "mean"),
        rv_pct_early_access=("written_during_early_access", "mean"),
        rv_n_languages=("language", "nunique"),
    )
    agg["rv_pct_up"] *= 100
    return agg.reset_index()


def join_reviews(g: pd.DataFrame, rv_agg: pd.DataFrame) -> pd.DataFrame:
    """LEFT JOIN on appid: every game is kept; games without sampled reviews are flagged."""
    out = g.merge(rv_agg, on="appid", how="left", validate="one_to_one")
    out["has_review_sample"] = out.rv_count.notna().astype("int8")
    out["rv_count"] = out.rv_count.fillna(0).astype("int64")
    return out


LOG_COLS = [
    "num_reviews_total", "positive", "negative", "recommendations", "peak_ccu", "dlc_count",
    "achievements", "average_playtime_forever", "median_playtime_forever", "num_reviews_recent", "rv_count",
]


def add_log_features(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    for c in LOG_COLS:
        g[f"log_{c}"] = np.log1p(g[c].clip(lower=0))
    return g


NORMALIZE_COLS = [
    "price_w", "required_age", "dlc_count_w", "achievements_w", "recommendations_w",
    "num_reviews_total_w", "pct_pos_total", "peak_ccu_w", "average_playtime_forever_w",
    "median_playtime_forever_w", "discount", "age_days",
]


def add_normalized_features(g: pd.DataFrame, cols=NORMALIZE_COLS) -> pd.DataFrame:
    """Min-max, z-score and decimal scaling (all three methods from the lecture).

    NOTE: fitted on the whole table to reproduce Phase One. In Phase Two, fit
    scalers on the training split only (sklearn Pipeline) to avoid leakage.
    """
    g = g.copy()
    for c in cols:
        s = g[c].astype(float)
        base = c.removesuffix("_w")
        g[f"mm_{base}"] = (s - s.min()) / (s.max() - s.min())
        g[f"z_{base}"] = (s - s.mean()) / s.std()
        j = int(np.ceil(np.log10(s.abs().max() + 1e-12))) if s.abs().max() > 0 else 0
        if s.abs().max() / 10**j >= 1:
            j += 1
        g[f"dec_{base}"] = s / 10**j
    return g


def _slug(s: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in s.lower()).strip("_")


def _multi_hot(g: pd.DataFrame, col: str, prefix: str, top: int | None) -> pd.DataFrame:
    counts = g[col].explode().value_counts()
    keep = counts.index if top is None else counts.index[:top]
    sets = g[col].map(set)
    return pd.DataFrame({f"{prefix}_{_slug(k)}": sets.map(lambda s, k=k: k in s).astype("int8") for k in keep})


def encode_categoricals(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    onehots = [
        _multi_hot(g, "genres", "genre", None),       # all genres
        _multi_hot(g, "categories", "cat", 20),       # top 20 categories
        _multi_hot(g, "tags", "tag", 30),             # top 30 tags
    ]
    # Developer / publisher: too many values for one-hot -> label + frequency of the primary one
    for col in ("developers", "publishers"):
        primary = g[col].str[0]
        stem = col.removesuffix("s")
        g[f"{stem}_le"] = primary.astype("category").cat.codes.astype("int32")
        g[f"{stem}_freq"] = primary.map(primary.value_counts()).astype("int32")
    for c in ("windows", "mac", "linux"):
        g[c] = g[c].astype("int8")
    return pd.concat([g, *onehots], axis=1)


# Free text / media / nested columns not used as features in the prepared table
NON_FEATURE_COLS = [
    "detailed_description", "about_the_game", "short_description", "header_image", "support_url",
    "screenshots", "movies", "packages", "supported_languages", "full_audio_languages",
    "developers", "publishers", "genres", "categories", "tags",
]


def finalize(g: pd.DataFrame) -> pd.DataFrame:
    return g.drop(columns=[c for c in NON_FEATURE_COLS if c in g]).reset_index(drop=True)
