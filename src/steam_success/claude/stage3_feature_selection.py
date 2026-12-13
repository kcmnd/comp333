"""Stage 3 -- Feature selection (on top of the chosen transformation state).

Selection procedure (learned from training rows only, identical for every variant):

1. filter   -- drop quasi-constant columns (one value in >= 99.9% of rows), then one of every
               pair with |Spearman rho| >= 0.95 (the one with the weaker univariate signal
               |AUC - 0.5| is dropped; strongest-first greedy).
2. ranking  -- permutation importance (average precision) of the main model (HGB), fitted on
               75% of the rows and permuted on the other 25%.
3. k        -- top-k, k from K_GRID, chosen by 5-fold CV on the training split with steps 1-2
               re-learned inside every fold, using the 1-SE rule (smallest k whose CV F1 is
               within one standard error of the best k).

Popularity variants (the user's question: how much of the performance is *game
characteristics* and how much is *existing popularity*?). The procedure above is applied
independently to each variant, on the SAME five CV folds:

  A_all              every eligible feature
  B_no_review_volume A minus review counts and everything derived from review volume
  C_no_popularity    B minus peak concurrent players and other direct measures of player
                     activity / audience size (SteamSpy playtime, tag votes, ...)

plus one sensitivity check (not a main variant):

  D_store_page_only  C minus every remaining review-derived feature (sentiment, reviewer
                     composition) and Metacritic -> only what a store page shows before launch
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from steam_success.claude import common as C

K_GRID = [10, 15, 20, 30, 40, 60, 80, 120, None]  # None = all features left after the filter
QUASI_CONSTANT = 0.999
CORR_MAX = 0.95

# --------------------------------------------------------------------------
# Feature groups (names are the columns produced by stage2.TransformFeaturizer)
# --------------------------------------------------------------------------

# Review counts and anything computed from review volume.
REVIEW_VOLUME = {
    "log_positive": "SteamSpy positive-review count (same API response as estimated_owners)",
    "log_negative": "SteamSpy negative-review count (same API response as estimated_owners)",
    "log_num_reviews_total": "total review count (store page)",
    "log_num_reviews_recent": "review count, last 30 days (store page)",
    "log_recommendations": "Steam store 'recommendations.total' = number of user reviews",
    "no_reviews": "flag: positive + negative == 0",
    "reviews_recovered": "flag built from review counts (pos = neg = 0 but total > 0)",
    "log_reviews_per_year": "num_reviews_total / years since release",
    "recs_per_review": "ratio of two review counts",
    "pos_ratio_wilson": "Wilson lower bound of % positive: depends on the number of reviews",
    "log_rv_count": "number of sampled Zenodo reviews (capped at 100)",
    "has_review_sample": "flag: at least one Zenodo review",
    "rv_n_languages": "distinct languages among sampled reviews (grows with review count)",
}

# Other direct indicators of popularity / player activity (removed in C on top of B).
POPULARITY = {
    "log_peak_ccu": "peak concurrent players (SteamSpy, same response as estimated_owners)",
    "log_average_playtime_forever": "SteamSpy playtime: measured from sampled players",
    "log_average_playtime_2weeks": "SteamSpy playtime: measured from sampled players",
    "log_median_playtime_forever": "SteamSpy playtime: measured from sampled players",
    "log_median_playtime_2weeks": "SteamSpy playtime: measured from sampled players",
    "has_playtime": "flag: SteamSpy has playtime data (only ~10% of games; needs enough players)",
    "log_tag_votes_total": "number of user votes on store tags (scales with the user base)",
    "log_tag_votes_max": "votes on the most-voted tag (scales with the user base)",
    "n_tags": "number of user-applied tags (capped at 20; more users -> more tags)",
    "rv_mean_votes_up": "mean 'helpful' votes on sampled reviews (audience size)",
    "rv_mean_playtime_at_review": "reviewers' playtime (player activity)",
    "rv_median_playtime_forever": "reviewers' playtime (player activity)",
}

# Remaining review-derived features (kept in A-C, removed only in the D sensitivity check).
REVIEW_OTHER = {
    "pct_pos_total": "% positive reviews (sentiment, not volume)",
    "rv_pct_up": "% positive among sampled reviews",
    "rv_mean_weighted_vote_score": "Steam helpfulness score (sentiment/quality)",
    "rv_pct_steam_purchase": "reviewer composition",
    "rv_pct_received_for_free": "reviewer composition",
    "rv_pct_early_access": "reviewer composition",
    "has_metacritic": "critic coverage (borderline: prominent games get reviewed)",
    "metacritic_score": "critic score",
}

VARIANTS = {
    "A_all": set(),
    "B_no_review_volume": set(REVIEW_VOLUME),
    "C_no_popularity": set(REVIEW_VOLUME) | set(POPULARITY),
}
# Found AFTER the first run, from variant C's top-ranked features (see stage3 findings):
RESIDUAL_POPULARITY = {
    "tag_unknown": "no user tags: SteamSpy returned no data (6,724 of 6,727 such training games are in "
                   "the lowest owner bin; 5,756 have every SteamSpy field at the scraper default)",
    "cat_steam_trading_cards": "Valve grants trading cards only to games 'that have met our player "
                               "engagement thresholds' (Steamworks docs)",
}
SENSITIVITY = {"D_store_page_only": set(REVIEW_VOLUME) | set(POPULARITY) | set(REVIEW_OTHER)}
EXTRA = {"C2_no_popularity_strict": set(REVIEW_VOLUME) | set(POPULARITY) | set(RESIDUAL_POPULARITY)}
VARIANT_DESCRIPTIONS = {
    "A_all": "all eligible features",
    "B_no_review_volume": "A minus review counts and features derived from review volume",
    "C_no_popularity": "B minus peak CCU, playtime, tag votes and other direct popularity indicators",
    "D_store_page_only": "sensitivity: C minus all remaining review-derived features and Metacritic",
    "C2_no_popularity_strict": "post-hoc check: C minus tag_unknown and cat_steam_trading_cards",
}


def group_table(columns) -> pd.DataFrame:
    """One row per feature: group, reason, and which variants keep it."""
    rows = []
    for c in columns:
        if c in REVIEW_VOLUME:
            grp, why = "review_volume", REVIEW_VOLUME[c]
        elif c in POPULARITY:
            grp, why = "popularity", POPULARITY[c]
        elif c in RESIDUAL_POPULARITY:
            grp, why = "residual_popularity", RESIDUAL_POPULARITY[c]
        elif c in REVIEW_OTHER:
            grp, why = "review_other", REVIEW_OTHER[c]
        else:
            grp, why = "characteristic", ""
        row = {"feature": c, "group": grp, "reason": why}
        for v, excl in {**VARIANTS, **SENSITIVITY, **EXTRA}.items():
            row[v] = c not in excl
        rows.append(row)
    return pd.DataFrame(rows)


def check_groups(columns) -> None:
    """Every named group member must exist (catches renamed features)."""
    missing = (set(REVIEW_VOLUME) | set(POPULARITY) | set(REVIEW_OTHER)) - set(columns)
    assert not missing, f"group members not produced by the featurizer: {sorted(missing)}"


# --------------------------------------------------------------------------
# Selection machinery
# --------------------------------------------------------------------------

def filter_features(X: pd.DataFrame, y) -> tuple[list[str], pd.DataFrame]:
    """Returns (kept columns, report of dropped columns with the reason)."""
    dropped = []
    top_share = X.apply(lambda s: s.value_counts(dropna=False, normalize=True).iloc[0])
    for c in top_share[top_share >= QUASI_CONSTANT].index:
        dropped.append((c, f"quasi-constant ({top_share[c]:.4f})", None))
    keep = [c for c in X.columns if c not in {d[0] for d in dropped}]
    Xk = X[keep]
    signal = pd.Series({c: abs(roc_auc_score(y, Xk[c].fillna(Xk[c].median())) - 0.5) for c in keep})
    corr = Xk.rank().corr().abs()  # Spearman = Pearson on ranks (pairwise complete)
    removed: set[str] = set()
    for c in signal.sort_values(ascending=False).index:  # strongest first survives
        if c in removed:
            continue
        for p in corr.index[(corr[c] >= CORR_MAX) & (corr.index != c)]:
            if p not in removed:
                removed.add(p)
                dropped.append((p, f"|rho|={corr.loc[c, p]:.3f} with {c}", c))
    keep = [c for c in keep if c not in removed]
    return keep, pd.DataFrame(dropped, columns=["feature", "reason", "kept_instead"])


def rank_features(X: pd.DataFrame, y, model_name: str = C.MAIN_MODEL, seed: int = C.SEED) -> pd.Series:
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    m = C.make_model(model_name)
    C.fit_predict_proba(m, model_name, Xa, ya, [])
    pi = permutation_importance(m, C._model_input(model_name, Xb), yb, scoring="average_precision",
                                n_repeats=3, random_state=seed, n_jobs=1)
    return pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)


def select(X: pd.DataFrame, y, k: int | None) -> dict:
    kept, report = filter_features(X, y)
    ranking = rank_features(X[kept], y)
    cols = list(ranking.index[:k]) if k else list(ranking.index)
    return {"selected": cols, "filter_report": report, "ranking": ranking}


class SelectingFeaturizer(C.Featurizer):
    """Base featurizer -> drop excluded columns -> filter -> ranking -> top-k (learned in fit)."""

    def __init__(self, base_factory, k: int | None, exclude: set[str] = frozenset()):
        self.base_factory, self.k, self.exclude = base_factory, k, set(exclude)

    def fit_transform(self, df, y):
        self.base = self.base_factory()
        X = self.base.fit_transform(df, y)
        X = X[[c for c in X.columns if c not in self.exclude]]
        res = select(X, y, self.k)
        self.selected, self.filter_report, self.ranking = res["selected"], res["filter_report"], res["ranking"]
        return X[self.selected]

    def transform(self, df):
        return self.base.transform(df)[self.selected]


class FixedSubsetFeaturizer(C.Featurizer):
    """Base featurizer restricted to an already-selected column list (used in stage 4)."""

    def __init__(self, base_factory, cols: list[str]):
        self.base_factory, self.cols = base_factory, list(cols)

    def fit_transform(self, df, y):
        self.base = self.base_factory()
        return self.base.fit_transform(df, y)[self.cols]

    def transform(self, df):
        return self.base.transform(df)[self.cols]


def choose_k_variants(state: C.StageData, variants: dict[str, set[str]], k_grid=K_GRID,
                      model_name: str = C.MAIN_MODEL) -> tuple[pd.DataFrame, dict]:
    """CV over (variant, k) with the SAME five folds for every variant.

    In every fold the base featurizer is fitted once on the fold's training rows; then, per
    variant, the excluded columns are removed and the filter + ranking are re-learned on the
    fold's training rows only. Returns (cv table, {variant: {k: oof probabilities}}).
    """
    tr = state.train.reset_index(drop=True)
    y = tr.success.astype(int)
    assert state.train_fit_mask is None, "stage 3 expects the chosen cleaning state (no fit mask)"
    folds = list(C.cv_folds(y))
    fold_ids = [v.tolist() for _, v in folds]
    oof = {v: {k: np.zeros(len(tr)) for k in k_grid} for v in variants}
    n_kept = {v: [] for v in variants}
    for i, (fit_idx, val_idx) in enumerate(folds):
        base = state.make_featurizer()
        X_fit = base.fit_transform(tr.iloc[fit_idx], y.iloc[fit_idx])
        X_val = base.transform(tr.iloc[val_idx])
        for v, excl in variants.items():
            cols_v = [c for c in X_fit.columns if c not in excl]
            kept, _ = filter_features(X_fit[cols_v], y.iloc[fit_idx])
            ranking = rank_features(X_fit[kept], y.iloc[fit_idx])
            n_kept[v].append(len(kept))
            for k in k_grid:
                cols = list(ranking.index[:k]) if k else list(ranking.index)
                m = C.make_model(model_name)
                oof[v][k][val_idx] = C.fit_predict_proba(m, model_name, X_fit[cols], y.iloc[fit_idx],
                                                         [X_val[cols]])[0]
        C.log(f"  stage 3 fold {i + 1}/5 done")
    rows = []
    for v in variants:
        for k in k_grid:
            f1s = [f1_score(y.iloc[val], oof[v][k][val] >= 0.5) for val in fold_ids]
            rows.append({"variant": v, "k": k if k else "all", "cv_f1": np.mean(f1s),
                         "cv_f1_se": np.std(f1s, ddof=1) / np.sqrt(len(f1s)),
                         **{f"fold{j + 1}": f for j, f in enumerate(f1s)},
                         "n_after_filter_mean": np.mean(n_kept[v])})
    res = pd.DataFrame(rows)
    res["chosen"] = False
    for v, grp in res.groupby("variant", sort=False):
        best = grp.cv_f1.idxmax()
        ok = grp[grp.cv_f1 >= grp.cv_f1[best] - grp.cv_f1_se[best]]
        res.loc[ok.index[0], "chosen"] = True  # k_grid ascending -> smallest k within 1 SE
    res.attrs["fold_ids"] = fold_ids
    return res, oof


def chosen_k(cv_table: pd.DataFrame, variant: str) -> int | None:
    k = cv_table[(cv_table.variant == variant) & cv_table.chosen].k.iloc[0]
    return None if k == "all" else int(k)


def make_state(transform_state: C.StageData, variant: str, k: int | None) -> C.StageData:
    excl = {**VARIANTS, **SENSITIVITY, **EXTRA}[variant]
    d = C.StageData(f"3_{variant}_k{k or 'all'}", transform_state.train, transform_state.test,
                    lambda: SelectingFeaturizer(transform_state.make_featurizer, k, excl),
                    notes=f"{VARIANT_DESCRIPTIONS[variant]}; filter + permutation ranking, top-{k or 'all'}")
    d.meta.update(transform_state.meta)
    d.meta.update(variant=variant, k=k)
    return d
