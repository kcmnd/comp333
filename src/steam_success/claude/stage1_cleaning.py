"""Stage 1 -- Cleaning.

Re-uses the Phase One functions ``prep.clean_games`` / ``prep.treat_outliers`` /
``prep.clean_reviews`` unchanged, and adds Claude's fixes as separate, individually
measured sub-steps (cumulative, in this order):

  1a  drop rows whose label is missing (``"0 - 0"`` owners)            [Phase One]
  1b  null / disguised-null handling (``prep.clean_games``)            [Phase One]
  1c  outlier treatment (``prep.treat_outliers``)                      [Phase One]
  -- Claude fixes ------------------------------------------------------------------
  1d  recover disguised review counts: positive = negative = 0 although
      num_reviews_total > 0 (Phase One flags these games as "no reviews")
  1e  remove the winsorized ``*_w`` copies: their 1st/99th-percentile caps were fitted
      on all rows *including the test split*; winsorizing is redone train-only in stage 2
  1f  playtime = 0 is "no SteamSpy data", not zero hours -> NaN + ``has_playtime`` flag
  1g  edition / bundle duplicates (same developer + release date + ~same review count):
      flag them; the copies inherit the parent's reviews but not its owners
  1h  inconsistent tuples excluded from FITTING only (never from validation or test):
      label 0 but >= 2,000 reviews (owner estimate lags or belongs to an edition)

Test rows are never removed: every sub-step keeps all 16,259 test appids.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from steam_success import config, evaluate, prep
from steam_success.claude import common as C

PLAYTIME_COLS = ["average_playtime_forever", "average_playtime_2weeks",
                 "median_playtime_forever", "median_playtime_2weeks"]
# Boxleiter-style sanity bound: owners/review on Steam is typically 20-80, so >= 2,000 reviews
# implies >= 40,000-160,000 owners. In the training data the 90th percentile of reviews in the
# "20,000 - 50,000" bin is 468; >= 2,000 reviews with label 0 is therefore an inconsistent tuple.
INCONSISTENT_REVIEWS = 2_000
# extra columns made by load_raw_games for stage 2; not part of the raw/cleaned feature set
HELPER_COLS = {"tag_votes", "n_screenshots", "n_movies", "n_package_subs", "len_about", "len_short_desc"}


# --------------------------------------------------------------------------
# Claude fixes (pure functions on the games table)
# --------------------------------------------------------------------------

def recover_review_counts(raw: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """positive = negative = 0 but num_reviews_total > 0: the breakdown is missing, not zero.

    Rebuild it from num_reviews_total and pct_pos_total (when pct_pos_total is known) so that
    Phase One's ``clean_games`` does not set ``no_reviews = 1`` for games with reviews.
    """
    g = raw.copy()
    m = g.positive.eq(0) & g.negative.eq(0) & g.num_reviews_total.gt(0)
    known = m & g.pct_pos_total.ge(0)
    pos = (g.num_reviews_total * g.pct_pos_total / 100).round().astype("int64")
    g.loc[known, "positive"] = pos[known]
    g.loc[known, "negative"] = (g.num_reviews_total - pos)[known]
    # pct unknown: keep total as positive+negative split by the training median later (rare)
    unknown = m & ~known
    g.loc[unknown, "positive"] = g.num_reviews_total[unknown]
    g["reviews_recovered"] = m.astype("int8")
    return g, int(m.sum())


def playtime_to_nan(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    g["has_playtime"] = g.average_playtime_forever.gt(0).astype("int8")
    for c in PLAYTIME_COLS:
        g[c] = g[c].where(g[c].gt(0))
    return g


def edition_groups(g: pd.DataFrame, rel_tol: float = 0.02, min_reviews: int = 100) -> pd.DataFrame:
    """Find editions / bundles / re-releases of the same game.

    Steam shares one review pool between a game and its editions, so two appids from the same
    developer, released the same day, with (almost) the same review count are the same game.
    Uses no labels and no test-only information (features of other rows only).
    """
    g = g.copy()
    tot = (g.positive + g.negative).astype(float)
    key = g.developers.map(lambda v: "|".join(sorted(v))) + "#" + g.release_date.astype(str)
    g["_key"], g["_tot"] = key, tot
    g["edition_dup"] = 0
    g["edition_primary"] = 1
    g["n_editions"] = 1
    cand = g[tot.ge(min_reviews) & key.duplicated(keep=False)]
    for _, grp in cand.groupby("_key"):
        grp = grp.sort_values("_tot")
        vals, ids = grp._tot.to_numpy(), grp.index.to_numpy()
        # single-linkage clusters of review totals within rel_tol
        cluster = np.r_[0, np.cumsum(np.diff(vals) / vals[1:] > rel_tol)]
        for c in np.unique(cluster):
            members = ids[cluster == c]
            if len(members) < 2:
                continue
            primary = g.loc[members, "appid"].idxmin()
            g.loc[members, "edition_dup"] = 1
            g.loc[members, "n_editions"] = len(members)
            g.loc[members, "edition_primary"] = 0
            g.loc[primary, "edition_primary"] = 1
    for c in ("edition_dup", "edition_primary", "n_editions"):
        g[c] = g[c].astype("int16")
    return g.drop(columns=["_key", "_tot"])


def inconsistent_tuples(g: pd.DataFrame) -> pd.Series:
    """True where the label contradicts the review evidence (used to exclude rows from fitting)."""
    reviews = g.positive + g.negative
    return g.success.eq(0) & reviews.ge(INCONSISTENT_REVIEWS)


# --------------------------------------------------------------------------
# Building the cleaned states
# --------------------------------------------------------------------------

SUBSTEPS = ["1a_drop_unlabelled", "1b_p1_nulls", "1c_p1_outliers",
            "1d_recover_reviews", "1e_drop_leaky_winsor", "1f_playtime_nan",
            "1g_edition_flags", "1h_exclude_inconsistent"]
PHASE_ONE_LAST = "1c_p1_outliers"
# Chosen cleaning state (decided on training-split CV, see results/claude/stage1_cleaning.csv):
# 1d-1g are kept (CV change within 1 SE; kept because they fix real data errors / leakage),
# 1h is REJECTED (CV F1 fell by ~0.004 > 1 SE: the test set contains such tuples too, so the
# model must learn them; removing them from fitting only removes signal).
CHOSEN = "1g_edition_flags"


def _finish(name: str, g: pd.DataFrame, notes: str, fit_mask_fn=None) -> C.StageData:
    g = g.copy()
    g["success"] = C.label(g)
    for c in ("windows", "mac", "linux"):
        if c in g:
            g[c] = g[c].astype("int8")
    cols = C.numeric_feature_cols(g, exclude=HELPER_COLS)
    train, test = evaluate.split(g)
    train, test = train.reset_index(drop=True), test.reset_index(drop=True)
    mask = fit_mask_fn(train) if fit_mask_fn else None
    data = C.StageData(name, train, test, lambda: C.ColumnsFeaturizer(cols), notes=notes,
                       train_fit_mask=None if mask is None else ~mask)
    data.meta["feature_cols"] = cols
    data.meta["table"] = g
    return data


def build_all(raw: pd.DataFrame | None = None) -> dict[str, C.StageData]:
    """Every cumulative cleaning state, keyed by sub-step name."""
    raw = C.load_raw_games() if raw is None else raw
    test_ids = set(evaluate.load_test_appids())
    out: dict[str, C.StageData] = {}

    # 1a -- drop unlabelled rows only (raw values otherwise)
    g = raw[raw.estimated_owners.ne("0 - 0")].copy()
    assert test_ids <= set(g.appid)
    out["1a_drop_unlabelled"] = _finish("1a_drop_unlabelled", g, "drop 13,656 '0 - 0' rows")

    # 1b -- Phase One null handling. clean_games uses two global statistics (required_age mode,
    # median pct_pos_total). Check they are identical when computed on the training split only.
    g = prep.clean_games(raw)
    tr = g[~g.appid.isin(test_ids)]
    tr_raw = raw[raw.estimated_owners.ne("0 - 0") & ~raw.appid.isin(test_ids)]
    assert int(tr_raw.required_age[tr_raw.required_age.ge(0)].mode()[0]) == 0
    pn = tr_raw.positive + tr_raw.negative
    pct = tr_raw.pct_pos_total.where(tr_raw.pct_pos_total.ge(0), (100 * tr_raw.positive / pn).round())
    assert pct[pn.gt(0)].median() == tr.loc[tr.no_reviews.eq(0), "pct_pos_total"].median() == 81
    out["1b_p1_nulls"] = _finish("1b_p1_nulls", g, "prep.clean_games (Phase One)")

    # 1c -- Phase One outliers (winsor copies fitted on ALL rows, as in Phase One)
    g_p1 = prep.treat_outliers(g)
    out["1c_p1_outliers"] = _finish("1c_p1_outliers", g_p1, "prep.treat_outliers (Phase One)")

    # 1d -- recover disguised review counts, then re-run Phase One cleaning + outliers
    raw_d, n_rec = recover_review_counts(raw)
    g = prep.treat_outliers(prep.clean_games(raw_d))
    out["1d_recover_reviews"] = _finish("1d_recover_reviews", g, f"{n_rec} games: pos=neg=0 but reviews>0")
    out["1d_recover_reviews"].meta["n_recovered"] = n_rec

    # 1e -- drop leaky winsorized copies
    g = g.drop(columns=[f"{c}_w" for c in prep.WINSORIZE_COLS])
    out["1e_drop_leaky_winsor"] = _finish("1e_drop_leaky_winsor", g, "drop *_w (quantiles fitted on train+test)")

    # 1f -- playtime 0 -> NaN
    g = playtime_to_nan(g)
    out["1f_playtime_nan"] = _finish("1f_playtime_nan", g, "playtime 0 -> NaN + has_playtime")

    # 1g -- edition duplicates (flags)
    g = edition_groups(g)
    out["1g_edition_flags"] = _finish("1g_edition_flags", g,
                                      f"{int(g.edition_dup.sum())} rows in edition groups")
    out["1g_edition_flags"].meta["n_edition_rows"] = int(g.edition_dup.sum())

    # 1h -- exclude inconsistent tuples from fitting
    out["1h_exclude_inconsistent"] = _finish("1h_exclude_inconsistent", g,
                                             f"label 0 but >= {INCONSISTENT_REVIEWS:,} reviews excluded from fitting",
                                             fit_mask_fn=inconsistent_tuples)
    return out


def clean_reviews(snapshot_only: bool = True) -> pd.DataFrame:
    """Zenodo reviews: Phase One ``prep.clean_reviews`` + (Claude) keep only reviews written
    on or before the Kaggle snapshot (2025-03-13). 41% of the reviews were written later, i.e.
    after the owner estimates that define the label were taken -> future information."""
    r = prep.clean_reviews(C.load_raw_reviews())
    if snapshot_only:
        r = r[r.timestamp_created_dt.le(config.SNAPSHOT_DATE)]
    return r.reset_index(drop=True)


if __name__ == "__main__":
    states = build_all()
    for k, d in states.items():
        fm = "" if d.train_fit_mask is None else f" fit rows {int(d.train_fit_mask.sum())}"
        print(k, d.train.shape, d.test.shape, len(d.meta["feature_cols"]), d.notes, fm)
