# Stage 3: feature selection and the popularity question

All numbers below come from `results/claude/stage3_*.csv` and are produced by
`uv run python -m steam_success.claude.run_all --stages 3 --extra` followed by
`uv run python -m steam_success.claude.stage3_report`.
The **main metric is binary F1** on the successful class. Every decision was made with **5-fold CV on
the training split** (65,033 games). The five folds are **identical for every variant**: the validation
indices are saved in `data/processed/claude/stage3_cv_fold_val_indices.json`, and the extra run asserts
they match. Test-set F1 on the fixed 16,259 games is reported for reference only; no choice was made with it.

## 1. Where do the ownership estimates come from? (provenance)

| Claim | Status | Evidence |
|---|---|---|
| `estimated_owners` comes from SteamSpy | **Verified** | The Kaggle description says the dataset was built with the *Steam Games Scraper*, "which gathers data using the Steam API and Steam Spy". In that scraper (`SteamGamesScraper.py`, `AddSteamSpyData`), `estimated_owners = extra['owners']` from `steamspy.com/api.php?request=appdetails`. |
| `positive`, `negative`, `peak_ccu`, the four playtime columns and `tags` come from **the same SteamSpy response** as the label | **Verified** | Same function: `positive = extra['positive']`, `negative = extra['negative']`, `peak_ccu = extra['ccu']`, `average/median_playtime_* = extra[...]`. `STEAMSPY_FIELDS` lists these fields. |
| `num_reviews_total`, `recommendations` come from Steam itself, not SteamSpy | **Verified** (`recommendations`); **assumed** (`num_reviews_total`, by elimination; it is not in `STEAMSPY_FIELDS`) | `recommendations = app['recommendations']['total']` from the Steam store `appdetails` API. |
| `"0 - 0"` means "SteamSpy returned nothing", not "zero owners" | **Verified** | When SteamSpy fails, the scraper writes `estimated_owners = "0 - 0"`, `positive = negative = peak_ccu = 0` and no tags. All 13,656 `"0 - 0"` rows have every SteamSpy field at those defaults. This **confirms Phase One's decision** to drop them as missing labels. |
| Since April 2018, SteamSpy *estimates* owners with a model and no longer counts public profiles | **Verified (secondary source)** | Engadget, 27 Apr 2018: "Instead of public user libraries, it's making do with a machine learning algorithm", based on "coincidental data". |
| SteamSpy's owner estimates are **derived from review counts** | **UNVERIFIED** | No source I could access lists the model's inputs: the Kaggle page, the scraper, SteamSpy's About page and the Engadget article don't. Galyonkin's Medium post returned HTTP 403. The repo README's statement ("owner estimates for Steam games are commonly derived from review counts") describes the industry *Boxleiter* rule of thumb, not documented SteamSpy behaviour, and should be reworded. |

**What the data itself shows** (training split, `results/claude/owner_provenance_checks.md`): the label is
**not a fixed multiple of review count**.
- Games with almost the same number of reviews spread over **6–7 different owner bins**. For example, of the 259 games with 1,000–1,099 reviews, only 32% are in the most common bin.
- The implied owners per review ranges from **32 to 721** between the 5th and 95th percentiles, a 22× spread.
- In 6.6% of game pairs where one game has at least twice the reviews of the other, the game with more reviews is in a *lower* owner bin.
- Review count is still the strongest single correlate of the label: Spearman ρ = 0.59, against 0.45 for peak CCU and 0.06 for price.

**Conclusion:** review counts are strongly associated with the label. Whether SteamSpy uses them as a
model input is **unverified**. What *is* verified is that the review counts `positive`/`negative`, peak
CCU, playtime and tags come out of the **same SteamSpy API response** as the label. That shared
provenance is the solid reason to treat them as popularity measures and not as game characteristics.

## 2. Feature sets compared

The base is the stage 2 output: 194 features, all built from training rows only. The selection
procedure is **re-run independently** for each variant: near-constant filter (≥ 99.9%), correlation
filter (|Spearman| ≥ 0.95), HGB permutation-importance ranking, and k chosen by the 1-SE rule.

| Variant | Removed on top of the previous variant | Why |
|---|---|---|
| **A_all** | nothing (label columns are never features) | reference |
| **B_no_review_volume** | 13: `log_positive`, `log_negative`, `log_num_reviews_total`, `log_num_reviews_recent`, `log_recommendations`, `no_reviews`, `reviews_recovered`, `log_reviews_per_year`, `recs_per_review`, `pos_ratio_wilson`, `log_rv_count`, `has_review_sample`, `rv_n_languages` | review counts, plus every feature computed from how many reviews exist. `pos_ratio_wilson` is included because its lower bound tightens as the number of reviews grows. `rv_n_languages` is included because the number of distinct languages grows with review count. |
| **C_no_popularity** | 12 more: `log_peak_ccu`; four SteamSpy playtime columns and `has_playtime`; `log_tag_votes_total`, `log_tag_votes_max`, `n_tags`; `rv_mean_votes_up`, `rv_mean_playtime_at_review`, `rv_median_playtime_forever` | direct measures of audience size or player activity: concurrent players, measured playtime, the number of users voting on tags, and helpful-vote counts |
| D_store_page_only (sensitivity) | 8 more: `pct_pos_total`, `rv_pct_up`, `rv_mean_weighted_vote_score`, `rv_pct_steam_purchase`, `rv_pct_received_for_free`, `rv_pct_early_access`, `has_metacritic`, `metacritic_score` | review *sentiment* and composition, and critic coverage. They aren't volume measures, but they only exist after launch. |
| C2_no_popularity_strict (post-hoc) | C minus `tag_unknown` and `cat_steam_trading_cards` | found by inspecting C's top features; see §4 |

Each feature's group and the variants that keep it are listed in `stage3_feature_groups.csv`.

**What the filter removed** (`stage3_filter_<variant>.csv`): 13 near-constant columns in every variant. These are
`windows`, `price_extreme`, rare genres, and the three edition flags from cleaning step 1g, which cover only 70 rows.
Correlated duplicates were also removed: `log_num_reviews_total` (ρ = 0.98 with `log_positive`), `recs_per_review`,
`log_tag_votes_total`, `release_year` (ρ = 0.99 with `age_days`), `log_rv_count` and `log_median_playtime_2weeks`.

## 3. Results (same five folds for every variant)

| Variant | k (1-SE) | CV F1 ± SE | paired Δ vs A (± SE), folds worse | CV F1, k = all | share of A's gain over chance* | test F1 HGB / LR / RF | test ROC-AUC / AP (HGB) |
|---|---|---|---|---|---|---|---|
| A_all | 60 | **0.788 ± 0.003** | — | 0.790 | 100% | 0.792 / 0.763 / 0.780 | 0.965 / 0.884 |
| B_no_review_volume | 60 | **0.728 ± 0.004** | −0.060 ± 0.002, 5/5 | 0.732 | 89% | 0.737 / 0.686 / 0.717 | 0.950 / 0.833 |
| C_no_popularity | 60 | **0.657 ± 0.004** | −0.131 ± 0.005, 5/5 | 0.659 | 75% | 0.645 / 0.593 / 0.626 | 0.922 / 0.746 |
| C2_no_popularity_strict | 80 | 0.654 ± 0.004 | −0.135 ± 0.005, 5/5 | 0.654 | 74% | 0.648 / 0.584 / 0.615 | 0.917 / 0.741 |
| D_store_page_only | 60 | 0.640 ± 0.005 | −0.148 ± 0.005, 5/5 | 0.640 | 72% | 0.637 / 0.590 / 0.615 | 0.914 / 0.730 |

\*Calling every game successful gives F1 = 2p/(1+p) = 0.261 with p = 15.03% positives. The share is
(F1_variant − 0.261) / (F1_A − 0.261).

CV F1 for every k is in `stage3_cv_by_k.csv`. In every variant the curve is flat from k = 60 upward
(within one SE), so the 1-SE rule picks 60, or 80 for C2. Selection removes about 2/3 of the features at
no measurable cost, but **feature selection itself does not raise F1**: A at k = 60 scores 0.788, against
0.789 for the unselected stage 2 model.

### Top features (permutation importance, Δ average precision)

| A_all | B_no_review_volume | C_no_popularity | C2_no_popularity_strict |
|---|---|---|---|
| log_negative 0.155 | **log_peak_ccu 0.238** | age_days 0.115 | age_days 0.155 |
| log_positive 0.148 | age_days 0.146 | **tag_unknown 0.056** | publisher_te 0.037 |
| log_tag_votes_max 0.054 | **log_tag_votes_max 0.127** | publisher_te 0.031 | pct_pos_total 0.015 |
| age_days 0.053 | price 0.015 | **cat_steam_trading_cards 0.021** | tag_singleplayer 0.012 |
| log_peak_ccu 0.020 | n_tags 0.009 | price 0.015 | tag_multiplayer 0.011 |

## 4. Interpretation: characteristics or popularity?

1. **Characteristics alone carry real signal.** With no review volume and no direct popularity measures
   (C), CV F1 is 0.657 and ROC-AUC is 0.92. That keeps about three quarters of the full model's gain over
   chance. The strongest characteristics are time on the market (`age_days`), the publisher's track record
   (`publisher_te`, out-of-fold), price, language count, DLC count, free-to-play status, and single- or
   multi-player tags.
2. **Popularity features add about +0.13 CV F1** (0.657 → 0.788), and every fold agrees. Split by order of removal:
   - review volume: +0.060 (B → A)
   - peak CCU, playtime and tag votes: +0.072 (C → B)

   The split depends on the order. When review counts are removed, the model **replaces them with other
   popularity measures**: in B, `log_peak_ccu` and `log_tag_votes_max` become the top two features. So the
   A → B drop underestimates how much reviews would be worth on their own.
3. **Leftover popularity in C.** The two features that rank 2nd and 4th in C are also popularity effects,
   not design choices:
   - `tag_unknown`: SteamSpy returned no tags. Of the 6,727 such training games, 6,724 are in the lowest
     owner bin, and 5,756 have every SteamSpy field at the scraper's default.
   - `cat_steam_trading_cards`: Valve's Steamworks docs say trading cards are "offered to games that have
     met our player engagement thresholds".

   Removing both (C2) changes CV F1 by only −0.003, which is within noise, and `age_days` takes over. The
   model can still partly reconstruct "has no tags" from the tag one-hot columns all being 0, so C2 is not
   fully popularity-free. Removing all tag columns would be the strict test (not run).
4. **`age_days` is legitimate but needs a careful reading.** It measures time on the market, i.e. exposure:
   older games have had longer to reach 50,000 owners. It is a characteristic, but predicting "success so
   far" from it is not the same as predicting "success at launch".
5. **Variant A is close to re-deriving SteamSpy's own estimate.** Its top features come from the same API
   response as the label. That is a legitimate *nowcasting* task (estimate owners from public signals). It
   is not the "what makes a game successful" question in the Phase One report.

## 5. Decision: keep feature set A (team decision, 2026-12-12)

Claude presented A, B and C and leaned towards C as the main pipeline. **The team chose A** and keeps B, C, C2
and D as **supplementary experiments** that show how much the model depends on popularity indicators
(`results/claude/supplementary_popularity_table.csv`). The reasoning:

1. **The task definition allows it.** The Phase One report defines the task as predicting success "based on
   its characteristics and available historical data" and lists "player reviews, ratings and estimated
   ownership data" among the factors to analyse. Reviews and ratings are part of the stated inputs. The task
   is to classify games that are already on the store, not to forecast success before launch.
2. **The goal is maximum F1 without overfitting or leakage, and A meets the leakage criterion.** Leakage
   means using information that would not be available when predicting, or information computed from the
   label. None of the A features is computed from `estimated_owners`; label-derived columns are blocked by
   `assert_no_label_leak`. All features are available at the 2025-03-13 snapshot, since Zenodo reviews
   written after the snapshot are removed in stage 2. Everything learned from data is fitted on training
   rows only.
3. **A shared source is not leakage, but it is documented.** Review counts, peak CCU, playtime and tags come
   from the same SteamSpy response as the label (verified). Whether SteamSpy's estimate uses review counts is
   **unverified**. The B/C/D experiments measure what this dependence costs: −0.060 CV F1 without review
   volume, −0.131 without any popularity measures. Those results are reported next to the main result and
   not hidden.
4. **How to read the result.** A's F1 is the accuracy of classifying games against SteamSpy's ≥ 50,000-owner
   threshold from public signals available at the snapshot. It should not be read as "how well game design
   predicts commercial success". That question is answered by variant C (CV F1 0.657, ROC-AUC 0.92), which we
   report as a supplementary result.

Consequences for the remaining stages:
- The improvement table uses A.
- Stage 4 tunes models on A.
- Stage 5 reports A, and re-checks B and C with the final model configuration as supplementary evidence.

## Sources

- Kaggle dataset metadata (public API), artermiloff/steam-games-dataset: <https://www.kaggle.com/datasets/artermiloff/steam-games-dataset>
- Steam Games Scraper source, `SteamGamesScraper.py` (`AddSteamSpyData`, `STEAMSPY_FIELDS`): <https://github.com/FronkonGames/Steam-Games-Scraper>
- SteamSpy About page: <https://steamspy.com/about>
- Engadget, "Steam Spy returns with less accurate game stats" (2018-04-27): <https://www.engadget.com/2018-04-27-steam-spy-returns-with-less-accurate-game-stats.html>
- Galyonkin, "What's going on with Steam Spy?" (Medium; **not accessible**, HTTP 403): <https://medium.com/steam-spy/whats-going-on-with-steam-spy-deed5d699233>
- Steamworks documentation, Trading Cards: <https://partner.steamgames.com/doc/marketing/tradingcards>
