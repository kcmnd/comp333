# Stage 4: Feature Selection - Gemini Prompt

## Context
We are at Stage 4 of a Phase Two data science pipeline for predicting Steam game success (binary classification: owners >= 50,000). 
The current baseline F1 is 0.7642. After cleaning, outlier treatment, and transformation (including multiple scalings and log transforms), the F1 is 0.7820.
The model used is `HistGradientBoostingClassifier(categorical_features="from_dtype")`.

We currently have approx 160 features, many of which are redundant scalings (Min-Max, Z-score, Decimal) of the same underlying metrics.

## Goal
Suggest a feature selection strategy to:
1. Reduce redundancy (e.g., pick the best scaling/transformation for each base feature).
2. Remove potentially noisy or low-importance features based on domain knowledge of Steam games.
3. Suggest a automated feature selection method (e.g., based on feature importance or univariate statistics) that can be learned exclusively from the training split.

## Current Feature List
- Numeric (Raw/Winsorized): `required_age`, `price`, `dlc_count`, `achievements`, `recommendations`, `positive`, `negative`, `average_playtime_forever`, `average_playtime_2weeks`, `median_playtime_forever`, `median_playtime_2weeks`, `discount`, `peak_ccu`, `pct_pos_total`, `num_reviews_total`, `num_reviews_recent`, `price_w`, `dlc_count_w`, `achievements_w`, `recommendations_w`, `positive_w`, `negative_w`, `num_reviews_total_w`, `num_reviews_recent_w`, `peak_ccu_w`, `average_playtime_forever_w`, `median_playtime_forever_w`.
- Flags: `windows`, `mac`, `linux`, `has_metacritic`, `has_website`, `has_support_email`, `has_notes`, `no_reviews`, `is_free`, `price_extreme`, `recent_release`, `has_review_sample`.
- Date-derived: `release_year`, `release_month`, `release_dow`, `age_days`.
- Review-derived (Aggregated): `rv_count`, `rv_pct_up`, `rv_mean_playtime_at_review`, `rv_median_playtime_forever`, `rv_mean_votes_up`, `rv_mean_weighted_vote_score`, `rv_pct_steam_purchase`, `rv_pct_received_for_free`, `rv_pct_early_access`, `rv_n_languages`.
- Log-transformed: `log_num_reviews_total`, `log_positive`, `log_negative`, `log_recommendations`, `log_peak_ccu`, `log_dlc_count`, `log_achievements`, `log_average_playtime_forever`, `log_median_playtime_forever`, `log_num_reviews_recent`, `log_rv_count`.
- Scaled (Redundant?): `mm_*`, `z_*`, `dec_*` for most numeric features.
- Categorical Encodings: `genre_*` (one-hot), `cat_*` (one-hot top 20), `tag_*` (one-hot top 30), `developer_le`, `developer_freq`, `publisher_le`, `publisher_freq`.

## Request
1. Which categories of redundant features should be dropped first? (Note: HistGradientBoosting is tree-based, so think about which scalings are least useful).
2. Which specific features are likely to be high-importance for Steam success?
3. Suggest a method for automated feature selection that is compatible with `HistGradientBoostingClassifier` (e.g., permutation importance using an internal validation split of the training data, or using a `RandomForestClassifier` as a proxy for selection).
4. Provide a Python code snippet to implement this selection, ensuring thresholds are chosen using training data only.
5. Provide a list of 'Safe-to-Keep' features based on domain knowledge.
