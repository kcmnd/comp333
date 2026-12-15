"""Build the direct LLM prediction input files (data prep only, no LLM calls).

Needs data/raw/kaggle/games_march2025_full.csv, data/processed/games_prepared.parquet and data/splits/test_appids.csv
(see the main README). Run from the repo root:
  uv run python prompts/05_direct_llm_prediction/build_samples.py
Writes into prompts/05_direct_llm_prediction/inputs/ : train_examples.csv, test_batch_1..3.csv, sample_300_labels.csv
"""
import ast, re
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
RUN = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "inputs"
OUT.mkdir(exist_ok=True)
N_TEST, N_TRAIN, N_BATCH = 300, 400, 3

raw = pd.read_csv(RUN / "data/raw/kaggle/games_march2025_full.csv")
prep = pd.read_parquet(RUN / "data/processed/games_prepared.parquet", columns=["appid", "success"])
test_ids = set(pd.read_csv(RUN / "data/splits/test_appids.csv").appid)

# labelled games only (the 13,656 "0 - 0" owner rows have no label), label from Phase One
g = raw.merge(prep, on="appid", how="inner")
assert len(g) == 81292 and g.success.sum() == 12221

# same review-count recovery as KC's stage 1d: positive = negative = 0 but total > 0
m = g.positive.eq(0) & g.negative.eq(0) & g.num_reviews_total.gt(0)
known = m & g.pct_pos_total.ge(0)
pos = (g.num_reviews_total * g.pct_pos_total / 100).round().astype("int64")
g.loc[known, "positive"] = pos[known]
g.loc[known, "negative"] = (g.num_reviews_total - pos)[known]
unk = m & ~known
g.loc[unk, "positive"] = g.num_reviews_total[unk]

def lst(x):
    try:
        v = ast.literal_eval(x) if isinstance(x, str) else []
        return v if isinstance(v, list) else []
    except Exception:
        return []

def top_tags(x, n=5):
    try:
        d = ast.literal_eval(x) if isinstance(x, str) else {}
        return "; ".join(k for k, _ in sorted(d.items(), key=lambda kv: -kv[1])[:n]) if isinstance(d, dict) else ""
    except Exception:
        return ""

def clean_text(s, n):
    s = re.sub(r"\s+", " ", str(s)).strip() if isinstance(s, str) else ""
    return s if len(s) <= n else s[: n - 1].rstrip() + "…"

feat = pd.DataFrame({
    "appid": g.appid,
    "name": g.name.fillna("").map(lambda s: clean_text(s, 80)),
    "release_date": g.release_date,
    "price_usd": g.price.round(2),
    "required_age": g.required_age,
    "dlc_count": g.dlc_count,
    "achievements": g.achievements,
    "platforms": g.apply(lambda r: "".join(c for c, f in zip("WML", (r.windows, r.mac, r.linux)) if f), axis=1),
    "n_languages": g.supported_languages.map(lambda x: len(lst(x))),
    "genres": g.genres.map(lambda x: "; ".join(lst(x))),
    "top_tags": g.tags.map(top_tags),
    "developers": g.developers.map(lambda x: "; ".join(lst(x))[:60]),
    "publishers": g.publishers.map(lambda x: "; ".join(lst(x))[:60]),
    "short_description": g.short_description.map(lambda s: clean_text(s, 150)),
    "reviews_positive": g.positive,
    "reviews_negative": g.negative,
    "recommendations": g.recommendations,
    "metacritic_score": g.metacritic_score,
    "peak_ccu": g.peak_ccu,
    "avg_playtime_minutes": g.average_playtime_forever,
    "success": g.success,
})
FEATURES = [c for c in feat.columns if c != "success"]
banned = re.compile(r"owner", re.I)
assert not any(banned.search(c) for c in feat.columns)

is_test = feat.appid.isin(test_ids)
test_pool, train_pool = feat[is_test], feat[~is_test]
assert len(test_pool) == 16259 and not (set(train_pool.appid) & test_ids)

# 1) stratified test sample of 300
test_s, _ = train_test_split(test_pool, train_size=N_TEST, stratify=test_pool.success, random_state=SEED)
# 3 stratified batches of 100
b = np.zeros(len(test_s), dtype=int)
rest = test_s.reset_index(drop=True)
idx = rest.index.to_numpy()
rng = np.random.RandomState(SEED)
for lab in (0, 1):
    ii = rng.permutation(idx[rest.success.to_numpy() == lab])
    for k, chunk in enumerate(np.array_split(ii, N_BATCH)):
        b[chunk] = k + 1
# make batches exactly 100 each (array_split of 255 / 45 gives 85/85/85 and 15/15/15)
rest["batch"] = b
assert rest.groupby("batch").size().tolist() == [100] * 3, rest.groupby("batch").size()
rest = rest.sort_values(["batch", "appid"]).reset_index(drop=True)

rest[["appid", "batch", "success"]].to_csv(OUT / "sample_300_labels.csv", index=False)
for k in range(1, N_BATCH + 1):
    rest[rest.batch == k][FEATURES].to_csv(OUT / f"test_batch_{k}.csv", index=False)

# 2) training examples (train portion only) with the target
train_s, _ = train_test_split(train_pool, train_size=N_TRAIN, stratify=train_pool.success, random_state=SEED)
train_s = train_s.sample(frac=1, random_state=SEED).reset_index(drop=True)
train_s[FEATURES + ["success"]].to_csv(OUT / "train_examples.csv", index=False)

print("test sample", len(rest), "pos", rest.success.sum(), rest.success.mean().round(4), rest.groupby("batch").success.sum().tolist())
print("train sample", len(train_s), "pos", train_s.success.sum(), train_s.success.mean().round(4))
print("overlap train/test sample:", len(set(train_s.appid) & set(rest.appid)), "train in test split:", len(set(train_s.appid) & test_ids))
print("columns:", FEATURES)
