"""Build the standalone final Colab notebook with uv run python scripts/build_final_notebook.py.

Inline the project helpers and saved chat records for use without GitHub access.
Run the generated notebook to refresh its outputs.
"""
import ast
import csv
import hashlib
import io
import json
from pathlib import Path
from textwrap import dedent

import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/steam_success"
INPUTS = ROOT / "prompts/05_direct_llm_prediction/inputs"
OUT = ROOT / "notebooks/02_final_pipeline_colab.ipynb"
cells = []


def md(source):
    cells.append(nb.v4.new_markdown_cell(dedent(source).strip()))


def code(source, title=None):
    source = dedent(source).strip()
    if title:
        source = f"#@title {title}\n{source}"
    compile(source, "<notebook cell>", "exec")
    cell = nb.v4.new_code_cell(source)
    if title:
        cell.metadata.cellView = "form"
        cell.metadata.jupyter = {"source_hidden": True}
    cells.append(cell)


def definitions(module, names):
    """Copy source definitions into notebook scope, retaining the original comments."""
    source = (SRC / f"{module}.py").read_text(encoding="utf-8")
    nodes = {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            nodes[node.name] = node
        elif isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            nodes[node.targets[0].id] = node
    text = "\n\n".join(ast.get_source_segment(source, nodes[n]) for n in names.split())
    return (text.replace("config.", "").replace("prep.", "")
            .replace("(C.Featurizer)", "").replace("C.SEED", "SEED"))


def read_csv(path, cols=None):
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.DictReader(f)
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=cols or rows.fieldnames, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return stream.getvalue()


md("""
# Predicting game success on Steam
**COMP 333 · Final pipeline**

Muhammad-Huzaifa Mirza, Amil Rumbolt, Omar Morsi, Khaled Chawa, Harout Ishkhanian and Nicolas Sorescu

**Which released games had reached an estimated 50,000 owners by March 2025?** We count a game as successful when the lower end of its SteamSpy ownership range reaches 50,000. A range of 20,000–50,000 falls below the cutoff.

We use **binary F1 for the successful class**. Only 15% of labeled games qualify. Always answering no would get 85% right but miss every success and score zero on F1.

- **16,259 test games** measure the effect of each preparation step and the final model.
- **300 of those games** let us compare the retrained baseline and final model with two chats.

Claude Opus 5.5 and Gemini 3 Flash Preview helped develop the two pipelines. This notebook runs the Claude-assisted pipeline. [Team comparison and decisions](https://github.com/kcmnd/comp333/blob/main/results/llm_comparison.md)
""")

md("""
## Setup

Choose **Runtime → Run all** on a CPU runtime. Allow about 2 GB of free disk space for the public downloads. The notebook includes the project functions, training-selected settings and saved chat answers. It requires no GitHub sign-in or API keys. Expand any helper cell to inspect the code.

We recreate the fixed split and check it against the project’s saved game IDs. We train each classifier here from raw files and reuse the settings chosen by cross-validation on the training data.
""")

code("""
import sys
import subprocess
from importlib.metadata import version, PackageNotFoundError

try:
    installed = version("scikit-learn")
except PackageNotFoundError:
    installed = None
if installed != "1.9.1":
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "scikit-learn==1.9.1"])

import ast
import hashlib
import os
import shutil
import tempfile
import zipfile
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import sklearn
from IPython.display import display
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split, StratifiedKFold
from threadpoolctl import threadpool_limits

SEED = 42
SNAPSHOT_DATE = pd.Timestamp("2025-03-13")
RECENT_RELEASE_DAYS = 90
PLAYTIME_CAP_MINUTES = 100_000
PRICE_EXTREME_USD = 200
threadpool_limits(limits=min(3, os.cpu_count() or 1))
print(f"Python {sys.version.split()[0]}   pandas {pd.__version__}   scikit-learn {sklearn.__version__}")
""")

md("""
## 1. Data integration

The [Kaggle listings](https://www.kaggle.com/datasets/artermiloff/steam-games-dataset/versions/2) have one row per game. The [Zenodo reviews](https://zenodo.org/records/17266923) have one row per review. We check both keys and summarize eligible reviews by Steam game ID (`appid`). We join these summaries during transformation so the baseline uses only raw listing fields.

We use March 13, 2025 at 00:00 UTC as our cutoff, based on the date of the listings update. We exclude later posts. Even older reviews can include later playtime or votes. We do not know how much this affects F1.
""")

code('''
def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def get_csv(name, urls, expected):
    cache = Path.home() / ".cache" / "comp333"
    for folder in [cache, Path.cwd(), Path("data/raw"), Path("../data/raw")]:
        for path in [folder / name, folder / "kaggle" / name, folder / "zenodo" / name]:
            if path.is_file() and digest(path) == expected:
                print(f"Verified {name}")
                return path
    cache.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in urls:
        print(f"Downloading {name} from {url.split('/')[2]} …", flush=True)
        try:
            with tempfile.TemporaryDirectory(dir=cache) as scratch:
                payload = Path(scratch) / "download"
                with requests.get(url, stream=True, timeout=(30, 180)) as response:
                    response.raise_for_status()
                    with payload.open("wb") as out:
                        for chunk in response.iter_content(1024 * 1024):
                            out.write(chunk)
                            if out.tell() // (100 * 1024**2) > (out.tell() - len(chunk)) // (100 * 1024**2):
                                print(f"  {out.tell() // 1024**2} MiB downloaded", flush=True)
                if zipfile.is_zipfile(payload):
                    with zipfile.ZipFile(payload) as z:
                        entry = next(n for n in z.namelist() if Path(n).name == name)
                        payload = Path(scratch) / name
                        with z.open(entry) as src, payload.open("wb") as out:
                            shutil.copyfileobj(src, out)
                if digest(payload) != expected:
                    raise ValueError("Downloaded file differs from the project dataset")
                target = cache / name
                payload.replace(target)
                print(f"Verified {name}")
                return target
        except (OSError, ValueError, zipfile.BadZipFile, StopIteration) as exc:
            errors.append(str(exc))
    raise RuntimeError(f"Download failed. Upload {name} to the working directory and rerun. {errors}")
''', "Download and verify files against the original SHA-256 checksums")

code('''
GAMES_CSV = get_csv("games_march2025_full.csv", [
    "https://api.kaggle.com/v1/datasets/download/artermiloff/steam-games-dataset/games_march2025_full.csv?datasetVersionNumber=2",
    "https://api.kaggle.com/v1/datasets/download/artermiloff/steam-games-dataset?datasetVersionNumber=2",
], "1ff3b4fa2eeeb7faf1d9c37abb63b9522813532fbf68f4c4a236d5a466688db7")
REVIEWS_CSV = get_csv("reviews.csv", [
    "https://zenodo.org/api/records/17266923/files/steam_dataset_2025_csv_package_v1.zip/content",
    "https://zenodo.org/records/17266923/files/steam_dataset_2025_csv_package_v1.zip?download=1",
], "11a02b251e7106dccd4a54a0f4e5403b75aa69bbea8fa40dfeaf229c2ff01b5a")
''')

code(definitions("prep", "LIST_COLS DICT_COLS _parse_list load_reviews clean_reviews aggregate_reviews join_reviews")
     + "\n\n" + definitions("claude/common", "TEXT_COLS _parse_tag_votes _count_items"),
     "Helpers for reading game details and summarizing reviews")

split_hash = hashlib.sha256((ROOT / "data/splits/test_appids.csv").read_text().encode()).hexdigest()
code(r'''
raw = pd.read_csv(GAMES_CSV)
assert raw.appid.is_unique and raw.appid.notna().all()
known = raw.estimated_owners.ne("0 - 0")
labels = raw.estimated_owners.str.split(" - ").str[0].astype(int).ge(50_000).astype(int)
truth = pd.Series(labels[known].to_numpy(), index=raw.loc[known, "appid"], name="success")
train_ids, test_ids = train_test_split(truth.index, test_size=0.20, stratify=truth, random_state=SEED)
test_ids = test_ids.sort_values()
split_csv = test_ids.to_frame(index=False).to_csv(index=False, lineterminator="\n")
assert hashlib.sha256(split_csv.encode()).hexdigest() == "SPLIT_HASH", "Test split changed"
assert train_ids.intersection(test_ids).empty
y_test = truth.loc[test_ids]
print(f"{len(raw):,} listings · {len(truth):,} labeled · {truth.sum():,} successful")
print(f"Verified split of {len(train_ids):,} training games and {len(y_test):,} test games")
'''.replace("SPLIT_HASH", split_hash))

code('''
reviews = load_reviews()
assert reviews.recommendationid.is_unique and reviews.recommendationid.notna().all()
print(f"{len(reviews):,} player reviews")
reviews = clean_reviews(reviews)
reviews = reviews.loc[reviews.timestamp_created_dt.le(SNAPSHOT_DATE)]
summary = aggregate_reviews(reviews, truth.index.to_series())
assert summary.appid.is_unique
print(f"{summary.rv_count.sum():,} eligible reviews covering {len(summary):,} labeled games")
del reviews
''')

md("""
## Baseline on raw listings

We start with 23 numeric or yes/no fields. We exclude IDs, ownership estimates and the target. The raw rule assigns zero to 13,656 unknown ownership ranges marked `0 - 0`. These rows enter training only. Cleaning will remove them.

We refit the same default histogram-based gradient boosting classifier after each preparation step. Its trees learn from the mistakes of earlier trees. Each change in F1 is measured from the raw baseline on the same games.
""")

code('''
def score(y, pred):
    assert pred.index.equals(y.index) and pred.isin([0, 1]).all()
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"F1": f1_score(y, pred), "Precision": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred), "Found": tp, "Missed": fn, "False alarms": fp}

def fit_and_score(X_train, y_train, X_test, model=None, cutoff=0.5):
    assert X_train.index.equals(y_train.index) and X_train.columns.equals(X_test.columns)
    assert X_train.index.is_unique and X_test.index.is_unique
    assert X_train.index.intersection(test_ids).empty and set(X_test.index) == set(test_ids)
    assert y_train.loc[train_ids].eq(truth.loc[train_ids]).all()
    assert not set(X_train.columns).intersection({"appid", "success", "estimated_owners"})
    assert not any(c.startswith("owners_") for c in X_train.columns)
    if model is None:
        model = HistGradientBoostingClassifier(random_state=SEED)
    model.fit(X_train.astype(float), y_train.astype(int))
    probabilities = model.predict_proba(X_test.astype(float))[:, 1]
    pred = pd.Series((probabilities >= cutoff).astype(int), index=X_test.index).loc[test_ids]
    return pred, {"Inputs": X_train.shape[1], **score(y_test, pred)}

def change(metrics):
    return round(metrics["F1"], 4) - round(baseline["F1"], 4)

def report(step, metrics):
    print(f"{step} · {metrics['Inputs']} inputs · F1 {metrics['F1']:.4f} "
          f"· change from baseline {change(metrics):+.4f}")
''', "Fit the classifier and align predictions by game ID before calculating F1")

code('''
features = raw.drop(columns=["appid", "estimated_owners"]).select_dtypes(include=["number", "bool"])
features.index = raw.appid
raw_labels = pd.Series(labels.to_numpy(), index=raw.appid)
is_test = features.index.isin(test_ids)
baseline_pred, baseline = fit_and_score(features[~is_test], raw_labels[~is_test], features[is_test])
report("Raw baseline", baseline)
del features
''')


md("""
## 2a. Cleaning

The source uses `0 - 0` when an ownership estimate is missing. We remove those games, recover missing review counts where totals exist, flag editions that share reviews and treat zero playtime as missing. We retain games with unexpectedly high review counts for their ownership range. Dropping 147 such training examples lowered validation F1 from 0.7672 to 0.7631.
""")

# Supply training-only imputation values instead of recomputing them on the whole table.
cleaning = definitions("prep", "DROP_MOSTLY_EMPTY FLAG_THEN_DROP clean_games")
cleaning = cleaning.replace("clean_games(raw: pd.DataFrame)", "clean_games(raw, age_mode, median_pct)")
cleaning = cleaning.replace("int(g.required_age[g.required_age.ge(0)].mode()[0])", "age_mode")
cleaning = "\n".join(line for line in cleaning.splitlines() if "median_pct =" not in line)
code(cleaning
     + "\n\n" + definitions("claude/stage1_cleaning",
                            "PLAYTIME_COLS HELPER_COLS recover_review_counts playtime_to_nan edition_groups"),
     "Helpers for missing values, review totals and edition flags")

code('''
def prepare_listings(g):
    g = g.copy()
    g["tag_votes"] = g.tags.map(_parse_tag_votes)
    for col in LIST_COLS + DICT_COLS:
        g[col] = g[col].map(_parse_list)
    g["n_screenshots"] = g.screenshots.map(_count_items)
    g["n_movies"] = g.movies.map(_count_items)
    g["n_package_subs"] = g.packages.fillna("").str.count("'text':")
    g["len_about"] = g.about_the_game.fillna("").str.len()
    g["len_short_desc"] = g.short_description.fillna("").str.len()
    for col in TEXT_COLS:
        g[col] = g[col].where(g[col].isna(), "x").astype("object")
    g, _ = recover_review_counts(g)
    # Learn the two imputation constants from labeled training games.
    tr = g[g.appid.isin(train_ids)]
    age_mode = tr.required_age[tr.required_age.ge(0)].mode().iloc[0]
    total = tr.positive + tr.negative
    pct = tr.pct_pos_total.where(tr.pct_pos_total.ge(0), (100 * tr.positive / total).round())
    pct_median = pct[pct.ge(0)].median()
    g = clean_games(g, age_mode, pct_median)
    g["average_playtime_forever"] = g.average_playtime_forever.clip(upper=PLAYTIME_CAP_MINUTES)
    g["is_free"] = g.price.eq(0).astype("int8")
    g["price_extreme"] = g.price.ge(PRICE_EXTREME_USD).astype("int8")
    return edition_groups(playtime_to_nan(g))
''', "Prepare listing fields and estimate missing values from the training games")

code('''
games = prepare_listings(raw)
assert games.appid.is_unique and set(games.appid) == set(truth.index)
base_cols = [c for c in games.select_dtypes(include=["number", "bool"])
             if c not in HELPER_COLS and c != "appid"]
train = games.loc[games.appid.isin(train_ids)].set_index("appid")
test = games.loc[games.appid.isin(test_ids)].set_index("appid")
y_train = truth.loc[train.index]
_, cleaned = fit_and_score(train[base_cols], y_train, test[base_cols])
print(f"{len(train):,} labeled training games · {len(test):,} test games")
report("Cleaning", cleaned)
''')

md("""
## 2b. Transformation

We join the review summaries by game ID and keep games without eligible reviews. Age, reviews per year, genres and tags give the model context for each listing. We learn numeric limits, scales and category lists on the training rows.

For a developer's or publisher's success rate, we divide training games into five groups. Each group receives a rate calculated from the other four groups, so a game cannot supply its own answer. For test games we use the full training set.
""")

code(definitions("prep", "LOG_COLS _slug add_date_features")
     + "\n\n" + definitions("claude/stage2_transformation",
                            "COUNT_COLS DATE_COLS NEW_COLS wilson_lower add_rowwise TransformFeaturizer"),
     "Helpers for dates, review activity, categories and training-only success rates")

code('''
enriched = add_rowwise(games, raw, summary).set_index("appid")
assert enriched.index.is_unique and set(enriched.index) == set(truth.index)
print(f"Games after the join: {len(enriched):,}, including {enriched.has_review_sample.eq(0).sum():,} without a review sample")
encoder = TransformFeaturizer(base_cols)
X_train = encoder.fit_transform(enriched.loc[train.index], y_train)
X_test = encoder.transform(enriched.loc[test.index])
_, transformed = fit_and_score(X_train, y_train, X_test)
report("Transformation", transformed)
''')

md("""
## 2c. Feature selection

We keep popularity indicators because the task concerns games already on sale. We remove nearly constant features and one of each highly correlated pair. To rank the rest, we shuffle one column at a time on a validation subset of training games and measure the drop in average precision.

Our [five-fold training experiment](https://github.com/kcmnd/comp333/blob/main/results/claude/stage3_cv_by_k.csv) chose **60 features**, the smallest set within one standard error of the best validation F1. We recompute the ranking here. All performance comparisons use F1.
""")

code(definitions("claude/stage3_feature_selection", "QUASI_CONSTANT CORR_MAX filter_features"),
     "Remove near-constant features and highly correlated pairs")

code('''
candidates, dropped = filter_features(X_train, y_train)
Xa, Xb, ya, yb = train_test_split(X_train[candidates], y_train, test_size=0.25,
                                  stratify=y_train, random_state=SEED)
selector = HistGradientBoostingClassifier(random_state=SEED).fit(Xa.astype(float), ya)
importance = permutation_importance(selector, Xb.astype(float), yb, scoring="average_precision",
                                    n_repeats=3, random_state=SEED, n_jobs=1)
ranking = pd.Series(importance.importances_mean, index=candidates).sort_values(ascending=False)
selected = ranking.head(60).index
print(f"{X_train.shape[1]} candidates · {len(candidates)} after filtering · {len(selected)} selected")
print("Five highest-ranked inputs:", ", ".join(selected[:5]))
_, reduced = fit_and_score(X_train[selected], y_train, X_test[selected])
report("Feature selection", reduced)
''')

md("""
### Improvement over the raw baseline

Each row uses the same default classifier. Following the team table, we round each F1 to four decimal places before subtracting the raw baseline. Cleaning can lower F1 slightly even when it corrects missing labels.
""")

code('''
stages = {"Raw baseline": baseline, "Cleaning": cleaned, "Transformation": transformed,
          "Feature selection": reduced}
progress = pd.DataFrame(stages).T[["Inputs", "F1"]]
progress["Inputs"] = progress.Inputs.astype(int)
progress["F1"] = progress["F1"].round(4)
progress["Baseline F1"] = round(baseline["F1"], 4)
progress["Change in F1"] = (progress["F1"] - progress["Baseline F1"]).round(4)
display(progress[["Inputs", "Baseline F1", "F1", "Change in F1"]].round(4))
''')

md("""
## 3. Modeling

Transformation accounted for most of the gain. Feature selection kept 60 of 194 inputs with little change in F1. We now apply the tuned settings while holding those 60 inputs fixed.

We chose the [final settings](https://github.com/kcmnd/comp333/blob/main/results/claude/stage4_final_model.json) by cross-validation on the training games. We checked the leading configurations on a second partition of those same games. The chosen model gives more weight to the less common successful games. It predicts success when its score reaches the training-selected cutoff of 0.764. We keep that cutoff fixed for both test comparisons.
""")

spec = json.loads((ROOT / "results/claude/stage4_final_model.json").read_text())
assert spec["family"] == "hgb" and spec["k"] == 60 and spec["variant"] == "A_all"
parameters = ",\n    ".join(f"{k}={v!r}" for k, v in spec["params"].items())
code(f'''
cutoff = {spec["threshold"]}
model = HistGradientBoostingClassifier(
    max_iter=1000, early_stopping=True, n_iter_no_change=30,
    validation_fraction=0.1, random_state=SEED,
    {parameters},
)
final_pred, final = fit_and_score(X_train[selected], y_train, X_test[selected], model, cutoff)
print(f"Training finished after {{model.n_iter_}} boosting iterations.")
report("Tuned model", final)
''')

md("""
## 4. Testing on the full held-out set

Precision is the fraction of predicted successes that were correct. Recall is the fraction of actual successes we found. F1 balances the two. We check the counts against the raw ownership ranges, then inspect errors where review volume may be misleading.
""")

code('''
def comparison(rows):
    return pd.DataFrame.from_dict(rows, orient="index")[
        ["F1", "Precision", "Recall", "Found", "Missed", "False alarms"]].round(4)

assert len(y_test) == 16_259 and y_test.sum() == 2_444
print(f"{len(y_test):,} games · {y_test.sum():,} actual successes")
display(comparison({"Raw baseline": baseline, "Final model": final}))
print(f"Final F1 change from the raw baseline: {change(final):+.4f}")
matrix = confusion_matrix(y_test, final_pred, labels=[0, 1])
display(pd.DataFrame(matrix, index=["Labeled unsuccessful", "Labeled successful"],
                     columns=["Predicted unsuccessful", "Predicted successful"]))

errors = test.loc[test_ids, ["name", "estimated_owners"]].copy()
errors["Reviews"] = (test.positive + test.negative).astype(int)
errors["Actual"] = y_test
errors["Predicted"] = final_pred
few = y_test.eq(1) & errors.Reviews.lt(50)
print(f"Among {few.sum()} successes with fewer than 50 reviews, the model missed {final_pred[few].eq(0).sum()}.")
case_studies = errors.loc[[2840770, 2478330]]
display(case_studies.rename(columns={"name": "Game", "estimated_owners": "Estimated owners"}))
''')


md("""
## 5. Direct chat predictions on the same 300 games

For each chat we supplied 400 labeled training games and one batch of 100 held-out games with the answers hidden. We sampled 300 games from the test set, preserving the 15% success rate. Three batches covered all 300 games, including 45 successes. We asked **Claude Sonnet 5.5** and **Gemini “Deeper analysis” (High)** for one prediction per game. These chat settings differed from the coding assistants.

We use the [saved chat answers](https://github.com/kcmnd/comp333/tree/main/prompts/05_direct_llm_prediction) without contacting either service. The next cell embeds the original prediction columns, sample IDs and reference labels. We check them against the raw ownership ranges before scoring. Both trained models use predictions from this run, restricted to those exact IDs.
""")

tables = {
    "examples_csv": read_csv(INPUTS / "train_examples.csv", ["appid", "success"]),
    "sample_csv": read_csv(INPUTS / "sample_300_labels.csv"),
    "claude_csv": read_csv(ROOT / "results/llm_direct_predictions_claude.csv"),
    "gemini_csv": read_csv(ROOT / "results/llm_direct_predictions_gemini.csv"),
}


def csv_literal(name, data):
    """Wrap the CSV in short string literals for viewers that expand all code cells."""
    rows = data.splitlines(keepends=True)
    chunks = [repr("".join(rows[i:i + 10])) for i in range(0, len(rows), 10)]
    return f"{name} = (\n    " + "\n    ".join(chunks) + "\n)"


code("\n\n".join(csv_literal(key, data) for key, data in tables.items()),
     "Saved IDs, labels and chat answers from the direct prediction experiment")

code('''
def checked_rows(data, column, count):
    rows = pd.read_csv(StringIO(data)).set_index("appid")
    if len(rows) != count or not rows.index.is_unique or rows.index.hasnans or not rows[column].isin([0, 1]).all():
        raise ValueError(f"Expected {count} distinct game IDs with binary values for {column}")
    return rows

examples = checked_rows(examples_csv, "success", 400)
sample = checked_rows(sample_csv, "success", 300)
assert examples.index.isin(train_ids).all() and sample.index.isin(test_ids).all()
assert examples.success.eq(truth.loc[examples.index]).all()
actual = y_test.loc[sample.index]
assert sample.success.eq(actual).all() and actual.sum() == 45
assert sample.batch.value_counts().to_dict() == {1: 100, 2: 100, 3: 100}

def chat_predictions(data):
    pred = checked_rows(data, "prediction", len(sample)).prediction
    if set(pred.index) != set(sample.index):
        raise ValueError("Chat predictions cover different game IDs")
    return pred.loc[sample.index]

predictions = {
    "Raw baseline": baseline_pred.loc[sample.index],
    "Final model": final_pred.loc[sample.index],
    "Claude in chat": chat_predictions(claude_csv),
    "Gemini in chat": chat_predictions(gemini_csv),
}
matched = comparison({name: score(actual, pred) for name, pred in predictions.items()})
print(f"Same {len(actual)} games for all four methods · {actual.sum()} successes")
display(matched)
print(f"Final model F1 on these games: {matched.loc['Final model', 'F1']:.4f}")
print(f"Final model F1 on the full test set: {final['F1']:.4f}")
''')

md("""
### What the comparison tells us

On these 300 games, the final model found four more successes than Claude in chat with the same number of false alarms. Gemini in chat found one more success than the final model and made one fewer false alarm. With only 45 successes, a few games can change the ranking.

The final model scored higher on this sample than on the complete test set even though its predictions stayed fixed. We cannot generalize the chat ranking to all 16,259 games. The chat interfaces showed signs of code use, and we could not inspect every command. This experiment measures the answers returned by those interfaces.

Review volume helped identify many popular games, but the model often missed successes with few reviews. These results concern ownership estimates for released games. A pre-launch forecast would require a separate experiment using information available before release.
""")


def write_final():
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "colab": {"name": OUT.name, "provenance": []},
    })
    for i, cell in enumerate(cells):
        cell.id = f"steam-{i:02d}"
    nb.validate(notebook)
    nb.write(notebook, OUT)
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    write_final()
