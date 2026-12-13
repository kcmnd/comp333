"""Stage 2 -- Transformation (on top of the chosen cleaning state).

Phase One transformed the whole table at once (scalers, winsorizing quantiles, top-k
categories and developer/publisher frequencies were computed on train + test rows),
produced 3-4 copies of most numeric columns (raw, _w, log_, mm_, z_, dec_) and
label-encoded developer/publisher with arbitrary integer codes. Here:

* row-wise, label-free transformations are applied to the whole table (they cannot leak):
  date parts and age (``prep.add_date_features``), the Zenodo review aggregates
  (``prep.aggregate_reviews`` / ``prep.join_reviews``, LEFT JOIN on appid, only reviews
  written up to the snapshot), log1p of counts (``prep.add_log_features``), and new
  row-wise features (counts of languages / tags / screenshots..., tag votes, review velocity).
* everything that is *learned* from data is learned in ``TransformFeaturizer.fit_transform``
  from the training rows only (or the training folds inside CV): winsorizing caps, z-score
  scaling, which genres/categories/tags get a column, developer/publisher frequencies and
  out-of-fold target encodings.
* each numeric variable is kept in ONE representation (log1p for counts, raw otherwise),
  winsorized at the train 1st/99th percentile and z-scored.

Sub-steps (cumulative, each measured):
  2a dates   2b +reviews join   2c +log/winsor/z-score   2d +categorical encodings
  2e +new Claude features       2f +developer/publisher target encoding
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from steam_success import evaluate, prep
from steam_success.claude import common as C
from steam_success.claude import stage1_cleaning as S1

CHOSEN = "2f_target_encoding"  # all sub-steps kept; decided on training-split CV
SUBSTEPS = ["2a_dates", "2b_reviews_join", "2c_log_scale", "2d_encodings", "2e_new_features", "2f_target_encoding"]

# count-like columns that get log1p (Phase One LOG_COLS + new counts)
COUNT_COLS = prep.LOG_COLS + [
    "average_playtime_2weeks", "median_playtime_2weeks",
    "n_screenshots", "n_movies", "n_package_subs", "len_about", "len_short_desc",
    "tag_votes_total", "tag_votes_max", "reviews_per_year", "n_languages", "n_audio_languages",
]

DATE_COLS = ["release_year", "release_month", "release_dow", "age_days", "recent_release"]
NEW_COLS = ["n_languages", "n_audio_languages", "n_genres", "n_categories", "n_tags",
            "tag_votes_total", "tag_votes_max", "n_screenshots", "n_movies", "n_package_subs",
            "len_about", "len_short_desc", "reviews_per_year", "pos_ratio_wilson",
            "recs_per_review", "n_developers", "n_publishers", "self_published", "metacritic_score"]


# --------------------------------------------------------------------------
# Row-wise (stateless, label-free) features
# --------------------------------------------------------------------------

def wilson_lower(pos, n, z=1.96):
    n = np.asarray(n, float)
    p = np.divide(pos, n, out=np.zeros_like(n), where=n > 0)
    denom = 1 + z**2 / np.maximum(n, 1)
    centre = p + z**2 / (2 * np.maximum(n, 1))
    margin = z * np.sqrt(p * (1 - p) / np.maximum(n, 1) + z**2 / (4 * np.maximum(n, 1) ** 2))
    return np.where(n > 0, (centre - margin) / denom, np.nan)


def add_rowwise(g: pd.DataFrame, raw: pd.DataFrame, rv_agg: pd.DataFrame) -> pd.DataFrame:
    g = prep.add_date_features(g)
    g = prep.join_reviews(g, rv_agg)
    # new features from columns Phase One dropped or never used
    g["n_languages"] = g.supported_languages.str.len()
    g["n_audio_languages"] = g.full_audio_languages.str.len()
    g["n_genres"] = g.genres.map(lambda v: 0 if v == ["Unknown"] else len(v))
    g["n_categories"] = g.categories.map(lambda v: 0 if v == ["Unknown"] else len(v))
    g["n_tags"] = g.tags.map(lambda v: 0 if v == ["Unknown"] else len(v))
    g["tag_votes_total"] = g.tag_votes.map(lambda d: float(np.nansum(list(d.values()))) if d else 0.0)
    g["tag_votes_max"] = g.tag_votes.map(lambda d: float(np.nanmax(list(d.values()))) if d else 0.0)
    years = np.maximum(g.age_days.fillna(0), 30) / 365.25
    g["reviews_per_year"] = g.num_reviews_total / years
    g["pos_ratio_wilson"] = wilson_lower(g.positive, g.positive + g.negative)
    g["recs_per_review"] = g.recommendations / (g.num_reviews_total + 1)
    g["n_developers"] = g.developers.map(lambda v: 0 if v == ["Unknown"] else len(v))
    g["n_publishers"] = g.publishers.map(lambda v: 0 if v == ["Unknown"] else len(v))
    g["self_published"] = (g.developers.map(lambda v: v[0]) == g.publishers.map(lambda v: v[0])).astype("int8")
    mc = raw.set_index("appid").metacritic_score
    g["metacritic_score"] = g.appid.map(mc).where(lambda s: s.gt(0))
    g["primary_developer"] = g.developers.str[0]
    g["primary_publisher"] = g.publishers.str[0]
    for c in COUNT_COLS:
        if c in g:
            g[f"log_{c}"] = np.log1p(g[c].clip(lower=0))
    return g


# --------------------------------------------------------------------------
# Train-fitted featurizer
# --------------------------------------------------------------------------

def _slug(s):  # same naming as Phase One columns
    return prep._slug(s)


class TransformFeaturizer(C.Featurizer):
    def __init__(self, base_cols: list[str], *, dates=True, reviews=True, scale=True, encodings=True,
                 new=True, target_enc=True, top_categories=30, top_tags=60, te_smoothing=20.0):
        self.base_cols = base_cols
        self.opt = dict(dates=dates, reviews=reviews, scale=scale, encodings=encodings, new=new,
                        target_enc=target_enc)
        self.top_categories, self.top_tags, self.m = top_categories, top_tags, te_smoothing

    # ---- numeric block -------------------------------------------------
    def _numeric_cols(self, df):
        cols = list(self.base_cols)
        if self.opt["dates"]:
            cols += DATE_COLS
        if self.opt["reviews"]:
            cols += [c for c in df.columns if c.startswith("rv_")] + ["has_review_sample"]
        if self.opt["new"]:
            cols += NEW_COLS
        cols = list(dict.fromkeys(c for c in cols if c in df.columns))
        if self.opt["scale"]:  # one representation per variable: log1p for counts
            cols = [f"log_{c}" if f"log_{c}" in df.columns else c for c in cols]
        return list(dict.fromkeys(cols))

    def _fit_numeric(self, df):
        self.num_cols = self._numeric_cols(df)
        X = df[self.num_cols].astype(float)
        self.binary = [c for c in self.num_cols if X[c].dropna().isin([0, 1]).all()]
        cont = [c for c in self.num_cols if c not in self.binary]
        self.lo, self.hi = X[cont].quantile(0.01), X[cont].quantile(0.99)
        Xc = X[cont].clip(self.lo, self.hi, axis=1)
        self.mu, self.sd = Xc.mean(), Xc.std().replace(0, 1)
        self.cont = cont

    def _numeric(self, df):
        X = df[self.num_cols].astype(float)
        if self.opt["scale"]:
            X[self.cont] = (X[self.cont].clip(self.lo, self.hi, axis=1) - self.mu) / self.sd
        return X

    # ---- categorical block ----------------------------------------------
    def _fit_encodings(self, df):
        self.keep = {
            "genres": df.genres.explode().value_counts().index.tolist(),
            "categories": df.categories.explode().value_counts().index[: self.top_categories].tolist(),
            "tags": df.tags.explode().value_counts().index[: self.top_tags].tolist(),
        }
        self.freq = {c: df[c].value_counts() for c in ("primary_developer", "primary_publisher")}

    def _encodings(self, df):
        out = {}
        for col, prefix in (("genres", "genre"), ("categories", "cat"), ("tags", "tag")):
            sets = df[col].map(set)
            for k in self.keep[col]:
                out[f"{prefix}_{_slug(k)}"] = sets.map(lambda s, k=k: k in s).astype("int8")
        for c in ("primary_developer", "primary_publisher"):
            f = df[c].map(self.freq[c]).fillna(0)
            out[f"{c.split('_')[1]}_n_train_games"] = np.log1p(f) if self.opt["scale"] else f
        return pd.DataFrame(out, index=df.index)

    # ---- target encoding (developer / publisher track record) -------------
    def _te_table(self, keys, y):
        prior = y.mean()
        s = pd.DataFrame({"k": keys.to_numpy(), "y": y.to_numpy()}).groupby("k").y.agg(["sum", "count"])
        return (s["sum"] + self.m * prior) / (s["count"] + self.m), prior

    def _fit_te(self, df, y):
        self.te = {c: self._te_table(df[c], y) for c in ("primary_developer", "primary_publisher")}
        oof = pd.DataFrame(index=df.index, columns=["developer_te", "publisher_te"], dtype=float)
        skf = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
        for a, b in skf.split(np.zeros(len(df)), y):
            for c, name in (("primary_developer", "developer_te"), ("primary_publisher", "publisher_te")):
                tab, prior = self._te_table(df[c].iloc[a], y.iloc[a])
                oof.iloc[b, oof.columns.get_loc(name)] = df[c].iloc[b].map(tab).fillna(prior).to_numpy()
        return oof

    def _te(self, df):
        out = {}
        for c, name in (("primary_developer", "developer_te"), ("primary_publisher", "publisher_te")):
            tab, prior = self.te[c]
            out[name] = df[c].map(tab).fillna(prior)
        return pd.DataFrame(out, index=df.index)

    # ---- API ---------------------------------------------------------------
    def fit_transform(self, df, y):
        y = pd.Series(np.asarray(y), index=df.index)
        self._fit_numeric(df)
        parts = [self._numeric(df)]
        if self.opt["encodings"]:
            self._fit_encodings(df)
            parts.append(self._encodings(df))
        if self.opt["target_enc"]:
            parts.append(self._fit_te(df, y))
        X = pd.concat(parts, axis=1)
        self.columns = list(X.columns)
        return X

    def transform(self, df):
        parts = [self._numeric(df)]
        if self.opt["encodings"]:
            parts.append(self._encodings(df))
        if self.opt["target_enc"]:
            parts.append(self._te(df))
        return pd.concat(parts, axis=1)[self.columns]


# --------------------------------------------------------------------------
# Build states
# --------------------------------------------------------------------------

SUBSTEP_OPTIONS = {
    "2a_dates": dict(dates=True, reviews=False, scale=False, encodings=False, new=False, target_enc=False),
    "2b_reviews_join": dict(dates=True, reviews=True, scale=False, encodings=False, new=False, target_enc=False),
    "2c_log_scale": dict(dates=True, reviews=True, scale=True, encodings=False, new=False, target_enc=False),
    "2d_encodings": dict(dates=True, reviews=True, scale=True, encodings=True, new=False, target_enc=False),
    "2e_new_features": dict(dates=True, reviews=True, scale=True, encodings=True, new=True, target_enc=False),
    "2f_target_encoding": dict(dates=True, reviews=True, scale=True, encodings=True, new=True, target_enc=True),
}


def build_table(clean_state: C.StageData, raw: pd.DataFrame, snapshot_only: bool = True) -> pd.DataFrame:
    g = clean_state.meta["table"]
    reviews = S1.clean_reviews(snapshot_only=snapshot_only)
    rv_agg = prep.aggregate_reviews(reviews, g.appid)
    return add_rowwise(g, raw, rv_agg)


def make_state(name: str, table: pd.DataFrame, clean_state: C.StageData, **opts) -> C.StageData:
    base_cols = clean_state.meta["feature_cols"]
    train, test = evaluate.split(table)
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    mask = None
    if clean_state.train_fit_mask is not None:  # carry the cleaning fit-mask over by appid
        excluded = set(clean_state.train.appid[~clean_state.train_fit_mask.to_numpy()])
        mask = ~train.appid.isin(excluded)
    data = C.StageData(name, train, test, lambda: TransformFeaturizer(base_cols, **opts),
                       notes=str(opts), train_fit_mask=mask)
    data.meta["table"] = table
    data.meta["base_cols"] = base_cols
    data.meta["options"] = opts
    return data


def build_all(clean_state: C.StageData, raw: pd.DataFrame | None = None) -> dict[str, C.StageData]:
    raw = C.load_raw_games() if raw is None else raw
    table = build_table(clean_state, raw)
    return {k: make_state(k, table, clean_state, **o) for k, o in SUBSTEP_OPTIONS.items()}


def phase_one_state() -> C.StageData:
    """Phase One's own transformed table (games_prepared.parquet), all non-label columns as-is."""
    from steam_success import config
    g = pd.read_parquet(config.GAMES_PREPARED)
    cols = C.numeric_feature_cols(g)
    train, test = evaluate.split(g)
    d = C.StageData("phase1_prepared", train.reset_index(drop=True), test.reset_index(drop=True),
                    lambda: C.ColumnsFeaturizer(cols), notes=f"games_prepared.parquet, {len(cols)} columns")
    d.meta["feature_cols"] = cols
    return d


if __name__ == "__main__":
    raw = C.load_raw_games()
    cs = S1.build_all(raw)[S1.CHOSEN]
    states = build_all(cs, raw)
    d = states["2f_target_encoding"]
    f = d.make_featurizer()
    X = f.fit_transform(d.train, d.train.success)
    Xt = f.transform(d.test)
    print(X.shape, Xt.shape)
    print(X.describe().T.head(40).round(3).to_string())
