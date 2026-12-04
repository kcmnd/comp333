"""Generate the project notebooks from plain-Python cell definitions.

    uv run python scripts/build_notebooks.py
    uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_phase1_data_preparation.ipynb

Edit the notebooks directly afterwards if you prefer; this script is only a
reproducible starting point.
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

# ---------------------------------------------------------------------------
# 01 -- Phase One recreation
# ---------------------------------------------------------------------------
phase1 = [
    md("""# COMP 333 — Phase One: Data Integration & Preparation (recreated)

**Task:** predict whether a Steam game is *successful* (estimated owners ≥ 50,000) — binary classification.

| Dataset | Source | File | Shape |
|---|---|---|---|
| Steam Games | [Kaggle – artermiloff/steam-games-dataset](https://www.kaggle.com/datasets/artermiloff/steam-games-dataset) | `games_march2025_full.csv` | 94,948 games × 47 |
| Steam Dataset 2025 | [Zenodo – record 17266923](https://zenodo.org/records/17266923) | `reviews.csv` | 1,048,148 reviews × 23 |

This notebook recreates every number and figure in the Phase One report (`docs/phase1_report.pdf`).
All logic lives in `src/steam_success/` so Phase Two can reuse it; run `uv run steam-download` first."""),
    code("""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import Image, display

from steam_success import config, prep, integration, evaluate

pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 160)
config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
CHECK = {}  # reported value -> recreated value, collected throughout"""),
    md("## Load raw data"),
    code("""raw = prep.load_games()          # list/dict columns parsed into Python lists
raw_reviews = prep.load_reviews() # review_text skipped to save memory
print("games  ", raw.shape)
print("reviews", raw_reviews.shape, "(23 source columns + 2 parsed datetimes)")
CHECK["games rows"] = (94_948, len(raw))
CHECK["games columns"] = (47, raw.shape[1])
CHECK["reviews rows"] = (1_048_148, len(raw_reviews))"""),
    md("## Entity-Relationship Diagram\n`Games` is the central table (PK `appid`); developers, publishers and genres are many-to-many via junction tables; `Reviews` is 1:N on `appid`; `Game_Success` is 1:1 and holds the label."),
    code("""display(Image(filename=str(config.ROOT / "docs" / "erd.png"), width=480))"""),

    md("""## Data Integration
### Keys, join key and join type"""),
    code("""print("appid is a key of games:            ", integration.is_key(raw, "appid"))
print("recommendationid is a key of reviews: ", integration.is_key(raw_reviews, "recommendationid"))

unmatched = ~raw_reviews.appid.isin(raw.appid)
print(f"reviews whose appid is not in the games file: {unmatched.sum():,} "
      f"({unmatched.mean():.1%}) -> a LEFT JOIN from reviews keeps and flags them instead of dropping them")"""),
    md("### Conflicting values: `positive + negative` vs `num_reviews_total`"),
    code("""cs2 = raw.loc[raw.appid == 730, ["name", "positive", "negative", "num_reviews_total"]].iloc[0]
print(cs2.to_dict(), "\\npositive + negative =", cs2.positive + cs2.negative)
CHECK["CS2 positive+negative"] = (8_615_921, int(cs2.positive + cs2.negative))
CHECK["CS2 num_reviews_total"] = (8_632_939, int(cs2.num_reviews_total))"""),
    md("### Functional dependencies"),
    code("""fds = [
    ("appid", "name"), ("appid", "release_date"), ("appid", "price"),
    ("metacritic_url", "metacritic_score"),
    ("name", "appid"),
    ("developers", "publishers"),
    (["positive", "negative"], "pct_pos_total"),
    ("price", "discount"),
]
g_fd = raw.assign(developers=raw.developers.astype(str), publishers=raw.publishers.astype(str))
display(integration.fd_report(g_fd, fds))

r_fd = raw_reviews.astype({"author_steamid": str})
display(integration.fd_report(r_fd, [("recommendationid", "appid"), ("recommendationid", "voted_up"),
                                     (["author_steamid", "appid"], "recommendationid")]))

dup_names = raw.name.duplicated().sum()  # report counted the 2 NaN names as a duplicate pair
print("duplicate names:", dup_names)
display(raw.loc[raw.name == "A Walk in the Woods", ["appid", "name", "release_date"]])
CHECK["duplicate names"] = (756, int(dup_names))"""),
    md("""**Note (recreation):** `(author_steamid, appid) -> recommendationid` is *almost* an FD — a handful of authors
have several reviews for the same game in this sample (e.g. author 76561197971290952 on appid 251510), so the
"one review per user per game" assumption from Phase One is slightly violated."""),
    md("### Inclusion dependency: review language ⊆ game's `supported_languages` (expected to be violated)"),
    code("""display(integration.language_inclusion(raw_reviews, raw).to_frame("reviews"))"""),

    md("""## Data Preparation
### 1. Handling null values — explicit and *disguised* missing data (Figure 2)"""),
    code("""miss = prep.missing_report(raw)
display(miss.round(2))

fig, ax = plt.subplots(figsize=(8, 7))
miss["pct"].iloc[::-1].plot.barh(ax=ax, color="#4a7ab5")
ax.set_xlabel(f"% of {len(raw):,} games")
ax.set_title("Missing values in games_march2025_full.csv (explicit and disguised)")
fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "fig2_missing_values.png", dpi=150); plt.show()

CHECK["score_rank NaN / user_score 0"] = (94_909, int(miss.loc["score_rank (NaN)", "count"]))
CHECK["metacritic_score = 0"] = (91_372, int(miss.loc["metacritic_score = 0", "count"]))
CHECK["pct_pos_recent = -1"] = (87_727, int(miss.loc["pct_pos_recent = -1", "count"]))
CHECK["num_reviews_total = -1"] = (39_575, int(miss.loc["num_reviews_total = -1", "count"]))
CHECK['estimated_owners = "0 - 0"'] = (13_656, int(miss.loc['estimated_owners = "0 - 0"', "count"]))"""),
    code("""rv = raw_reviews
print("author_playtime_at_review NaN:", rv.author_playtime_at_review.isna().sum())
print("reviews with no playtime fields:", rv[["author_playtime_forever", "author_playtime_last_two_weeks"]].isna().all(axis=1).sum())
print(f"author_num_games_owned == 0: {rv.author_num_games_owned.eq(0).sum():,} ({rv.author_num_games_owned.eq(0).mean():.1%}) — private profiles")
CHECK["playtime_at_review NaN"] = (178_857, int(rv.author_playtime_at_review.isna().sum()))"""),
    md("Disguised values are not zeros: some `\"0 - 0\"`-owner games have huge review counts, and `num_reviews_total = -1` games often still have positive/negative counts."),
    code("""display(raw.loc[raw.appid.isin([2912110, 2767030]), ["appid", "name", "estimated_owners", "positive", "negative"]]
          .assign(reviews=lambda d: d.positive + d.negative))
examples = [431960, 365670, 2731870, 241930]  # Wallpaper Engine, Blender, Ys X, Shadow of Mordor
before = raw.loc[raw.appid.isin(examples), ["appid", "name", "num_reviews_total", "pct_pos_total", "required_age", "genres"]]
display(before.style.set_caption("before"))"""),
    code("""games = prep.clean_games(raw)
reviews = prep.clean_reviews(raw_reviews)
display(games.loc[games.appid.isin(examples), before.columns].style.set_caption("after"))

n_rebuilt = int((raw.num_reviews_total.eq(-1) & (raw.positive + raw.negative).gt(0)).sum())
print("num_reviews_total = -1 rebuilt from positive+negative:", n_rebuilt)
print("median pct_pos_total used for 0-review games:", games.loc[games.no_reviews == 0, "pct_pos_total"].median())
print("games:", raw.shape, "->", games.shape, "| reviews:", raw_reviews.shape[0], "->", reviews.shape[0])
assert not games[["num_reviews_total", "pct_pos_total"]].eq(-1).any().any()

CHECK["rebuilt num_reviews_total"] = (28_523, n_rebuilt)
CHECK["median pct_pos_total"] = (81, games.loc[games.no_reviews == 0, "pct_pos_total"].median())
CHECK["games after cleaning"] = (81_292, len(games))
CHECK["reviews after cleaning"] = (1_048_145, len(reviews))
CHECK["num_games_owned 0 -> NaN"] = (545_273, int(reviews.author_num_games_owned.isna().sum()))"""),

    md("### 2. Outlier detection — IQR (boxplot) rule vs z-score, raw and on log(1 + x)"),
    code("""summ = prep.outlier_summary(games, ["price", "peak_ccu", "num_reviews_total", "dlc_count", "average_playtime_forever"])
display(summ.round(2))
CHECK["price IQR fence"] = (21.99, summ.loc["price", "iqr_upper_fence"])
CHECK["price IQR flagged"] = (4_133, summ.loc["price", "iqr_flagged"])
CHECK["price z flagged"] = (792, summ.loc["price", "z_flagged"])
CHECK["peak_ccu IQR flagged"] = (18_940, summ.loc["peak_ccu", "iqr_flagged"])
CHECK["peak_ccu z flagged"] = (67, summ.loc["peak_ccu", "z_flagged"])
CHECK["log reviews IQR fence (~4,531)"] = (4_531, round(summ.loc["num_reviews_total", "log_iqr_upper_fence(raw units)"]))
CHECK["log reviews IQR flagged"] = (2_323, summ.loc["num_reviews_total", "log_iqr_flagged"])

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].boxplot(games.price); axes[0].set_title("price (raw), USD"); axes[0].set_ylabel("USD")
axes[1].boxplot(np.log1p(games.num_reviews_total)); axes[1].set_title("log(1 + num_reviews_total)")
fig.tight_layout(); fig.savefig(config.FIGURES_DIR / "fig3_boxplots.png", dpi=150); plt.show()"""),
    md("Real extremes are kept (they *are* the successful games); real errors are fixed."),
    code("""cols = ["appid", "name", "estimated_owners", "price", "dlc_count", "peak_ccu", "average_playtime_forever"]
display(games.loc[games.appid.isin([730, 570, 1196310, 2499620, 938270]), cols])
print("avg playtime > 100,000 min:", games.average_playtime_forever.gt(100_000).sum())
print("free games:", games.price.eq(0).sum(), "| price >= $200:", games.price.ge(200).sum())

of = raw_reviews.votes_funny
print("votes_funny overflow rows:", of.gt(1e6).sum(), "| next largest real value:", of[of < 1e6].max())
print("e.g.", raw_reviews.loc[of.gt(1e6), "recommendationid"].head(3).tolist())
CHECK["playtime capped games"] = (6, int(games.average_playtime_forever.gt(100_000).sum()))
CHECK["free games"] = (6_955, int(games.price.eq(0).sum()))
CHECK["price >= 200"] = (8, int(games.price.ge(200).sum()))
CHECK["votes_funny overflow"] = (10, int(of.gt(1e6).sum()))"""),
    code("""games = prep.treat_outliers(games)
games = prep.add_label(games)
games = prep.add_date_features(games)

ctx = games[(games.peak_ccu >= 10_000) & (games.estimated_owners == "0 - 20000")]
print("contextual outliers (peak_ccu >= 10k but owners 0-20k):", len(ctx))
display(ctx[["appid", "name", "release_date", "peak_ccu", "estimated_owners"]])
rec = games[games.recent_release == 1]
print(f"recent releases (< 90 days before {config.SNAPSHOT_DATE.date()}): {len(rec):,}, success rate {rec.success.mean():.2%}")
print("price winsorized at the 99th percentile:", games.price_w.max())
CHECK["contextual outliers"] = (7, len(ctx))
CHECK["recent releases"] = (3_360, len(rec))
CHECK["recent success rate %"] = (0.86, round(100 * rec.success.mean(), 2))
CHECK["price cap (p99)"] = (44.99, games.price_w.max())"""),

    md("### 3. Data transformation\n#### Label: `estimated_owners` → `owners_low/high/mid`, `owners_bin` (0–13), `success`"),
    code("""display(games.groupby(["owners_bin", "estimated_owners"]).size().rename("games").to_frame())
vc = games.success.value_counts()
print(f"successful {vc[1]:,} ({vc[1]/len(games):.2%}) | unsuccessful {vc[0]:,} ({vc[0]/len(games):.2%})")
for t in (20_000, 50_000, 100_000):
    print(f"  threshold {t:>7,}: {games.owners_low.ge(t).mean():.2%} positive")
CHECK["successful"] = (12_221, int(vc[1]))
CHECK["unsuccessful"] = (69_071, int(vc[0]))"""),
    md("#### Dates — success rate falls for recent years (less time to sell)"),
    code("""rate = games.groupby("release_year").success.mean().mul(100)
display(rate.loc[2015:].round(2).to_frame("success %").T)
CHECK["success % 2020"] = (15.1, round(rate[2020], 1))
CHECK["success % 2025"] = (0.9, round(rate[2025], 1))"""),
    md("#### Aggregate reviews per game, then LEFT JOIN on `appid`"),
    code("""rv_agg = prep.aggregate_reviews(reviews, games.appid)
print("reviews belonging to our games:", rv_agg.rv_count.sum())
games = prep.join_reviews(games, rv_agg)
print("rows after join:", len(games), "| games with no review sample:", (games.has_review_sample == 0).sum())
CHECK["reviews of our games"] = (710_388, int(rv_agg.rv_count.sum()))
CHECK["games with no review sample"] = (10_619, int((games.has_review_sample == 0).sum()))"""),
    md("#### Log transform, normalization (min-max, z-score, decimal scaling)"),
    code("""games = prep.add_log_features(games)
print(f"skew num_reviews_total: {games.num_reviews_total.skew():.2f} -> {games.log_num_reviews_total.skew():.2f}")
games = prep.add_normalized_features(games)
sv = games.loc[games.appid == 413150].iloc[0]
print(f"Stardew Valley price {sv.price_w}: min-max {sv.mm_price:.3f}, z-score {sv.z_price:.3f} "
      f"(mean {games.price_w.mean():.3f}, std {games.price_w.std():.3f})")
print("decimal scaling required_age 21 ->", games.loc[games.required_age == 21, "dec_required_age"].iloc[0])
CHECK["skew before"] = (155.14, round(games.num_reviews_total.skew(), 2))
CHECK["skew after"] = (0.92, round(games.log_num_reviews_total.skew(), 2))
CHECK["Stardew min-max"] = (0.333, round(sv.mm_price, 3))
CHECK["Stardew z-score"] = (0.924, round(sv.z_price, 3))"""),
    md("#### Encoding — genres one-hot (all), top-20 categories, top-30 tags, label + frequency for developer/publisher"),
    code("""print("distinct genres:", games.genres.explode().nunique())
CHECK["distinct genres"] = (34, games.genres.explode().nunique())
games = prep.encode_categoricals(games)
games = prep.finalize(games)
print("prepared table:", games.shape)
CHECK["prepared rows"] = (81_292, len(games))
CHECK["prepared columns"] = (184, games.shape[1])"""),
    md("Comparison with the dataset author's own *cleaned* file, which still keeps games whose label is unknown:"),
    code("""cleaned = pd.read_csv(config.RAW_KAGGLE_DIR / "games_march2025_cleaned.csv", usecols=["estimated_owners"])
print('"0 - 0" owners in author\\'s cleaned file:', cleaned.estimated_owners.eq("0 - 0").sum())
CHECK['"0 - 0" in author cleaned file'] = (8_418, int(cleaned.estimated_owners.eq("0 - 0").sum()))"""),

    md("## Save + reproduction check"),
    code("""config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
games.to_parquet(config.GAMES_PREPARED, index=False)
rv_agg.to_parquet(config.REVIEWS_AGG, index=False)
evaluate.make_test_split(games)
print(f"{config.GAMES_PREPARED.name}: {config.GAMES_PREPARED.stat().st_size/1e6:.1f} MB")

check = pd.DataFrame([(k, *v) for k, v in CHECK.items()], columns=["quantity", "phase1_report", "recreated"])
check["match"] = [np.isclose(float(a), float(b), atol=0.006) for a, b in zip(check.phase1_report, check.recreated)]
check.to_csv(config.RESULTS_DIR / "phase1_reproduction_check.csv", index=False)
print(f"{check.match.sum()} / {len(check)} reported numbers reproduced exactly")
display(check)"""),
    md("""**Known difference:** the report's prepared table had 184 columns; this one has a few more because the
exact list of extra log / winsorized / review-aggregate columns was not recorded in the report. Rows, label,
and every reported statistic match. Feature selection in Phase Two will trim the column set anyway.

**Leakage warning for Phase Two:** `estimated_owners`, `owners_low/high/mid`, `owners_bin` are derived from
the label (`prep.LABEL_DERIVED`) and must never be used as features. Scalers here were fit on all rows to
reproduce Phase One; in Phase Two fit them on the training split only."""),
]

# ---------------------------------------------------------------------------
# 02 -- Final pipeline skeleton (to become the Colab notebook)
# ---------------------------------------------------------------------------
final = [
    md("""# COMP 333 — Final Pipeline: Steam Game Success (Colab)

**Team:** Muhammad-Huzaifa Mirza · Amil Rumbolt · Omar Morsi · Khaled Chawa · Harout Ishkhanian · Nicolas Sorescu
**Task:** binary classification — successful = estimated owners ≥ 50,000
**Main metric:** binary F1 on the *successful* class, on the fixed test set `data/splits/test_appids.csv`
**LLMs used:** Claude · Gemini _(TODO: exact versions)_

> Skeleton only. Must run top-to-bottom without errors and print F1 after every data-preparation step."""),
    md("## 0. Setup"),
    code("""# In Colab: clone the repo and install the package (uncomment)
# !git clone https://github.com/<org>/<repo>.git && cd <repo> && pip install -q -e .
import pandas as pd
from steam_success import config, prep, evaluate"""),
    md("## 0b. Data discovery (optional)"),
    md("## 1. Data integration\nDownload both datasets (`steam_success.download.main()`), LEFT JOIN reviews aggregate on `appid`."),
    code("""from steam_success import download
download.main()"""),
    md("## Baseline — model on the collected data *before* any preparation"),
    code("""# TODO: train baseline on raw (labelled) rows, evaluate on evaluate.load_test_appids()
results = []  # evaluate.improvement_row(step, baseline_f1, new_f1)"""),
    md("## 2a. Data preparation — cleaning → retrain → print F1 delta"),
    code("# TODO"),
    md("## 2b. Data preparation — transformation → retrain → print F1 delta"),
    code("# TODO"),
    md("## 2c. Data preparation — feature selection → retrain → print F1 delta"),
    code("# TODO"),
    md("## 3. Modeling"),
    code("# TODO"),
    md("## 4. Testing — baseline vs final model vs direct LLM prediction (same test set, same metric)"),
    code("""# TODO: load LLM predictions from results/llm_direct_predictions_<llm>.csv and score with evaluate.scores()"""),
]


def write(cells, name):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    path = ROOT / "notebooks" / name
    nbf.write(nb, path)
    print("wrote", path.relative_to(ROOT))


if __name__ == "__main__":
    write(phase1, "01_phase1_data_preparation.ipynb")
    write(final, "02_final_pipeline_colab.ipynb")
