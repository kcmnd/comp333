"""Generate notebooks/claude/phase2_final_pipeline.ipynb (the final pipeline, Claude track).

    uv run python -m steam_success.claude.build_notebook
    uv run jupyter nbconvert --to notebook --execute --inplace notebooks/claude/phase2_final_pipeline.ipynb

The notebook contains only the final pipeline the team agreed on (feature set A). It refits every
model and prints the metric after each data-preparation step. Expensive *decisions* (k for feature
selection, tuned hyper-parameters, threshold) are loaded from results/claude by default; set the
RECOMPUTE_* flags to True to recompute them (adds ~15-30 min).
"""

from pathlib import Path

import nbformat as nbf

from steam_success import config

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
OUT = config.ROOT / "notebooks" / "claude" / "phase2_final_pipeline.ipynb"

cells = [
    md("""# COMP 333 Phase Two: final pipeline (Claude track)

**Task:** predict whether a Steam game is *successful*, meaning SteamSpy's estimated owners are at least 50,000. This is binary classification with 15.0% positives.
**Main metric:** binary **F1** on the successful class, measured on the fixed test set `data/splits/test_appids.csv` (16,259 games). Precision and recall are reported next to it.
**Final pipeline:** Phase One cleaning plus Claude's fixes, then train-fitted transformation, then feature selection (feature set A, 60 features), then a tuned HistGradientBoosting model with a decision threshold of 0.764 chosen by cross-validation.

This notebook runs from top to bottom in about 6 minutes. It refits every model and prints the metric after each step.
The **decisions** were made earlier with 5-fold cross-validation on the training split only, by `python -m steam_success.claude.run_all`:
- the cleaning sub-steps kept
- the number of features k
- the hyper-parameters
- the threshold

They are loaded here from `results/claude/`. Set the `RECOMPUTE_*` flags to `True` to recompute them.
The full write-up is in `results/claude/REPORT.md`."""),
    md("## 0. Setup"),
    code("""# --- Google Colab only: uncomment ---------------------------------------------
# !git clone https://github.com/<org>/<repo>.git
# %cd <repo>
# !pip install -q -e .
# -------------------------------------------------------------------------------
import json
import numpy as np
import pandas as pd
from IPython.display import Image, Markdown, display

from steam_success import config, evaluate, integration
from steam_success.claude import common as C
from steam_success.claude import stage0_baseline as S0, stage1_cleaning as S1, stage2_transformation as S2
from steam_success.claude import stage3_feature_selection as S3, stage4_modeling as S4, stage5_testing as S5

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)
pd.set_option("display.max_colwidth", 60)
R = C.RESULTS_DIR

RECOMPUTE_K = False          # True: re-run the stage-3 CV over k (~10 min)
RECOMPUTE_MODEL = False      # True: re-run the stage-4 model search (~15 min)
print(f"threads used by numpy/sklearn: {C.N_JOBS}")"""),
    code("""# Raw data: ~1.1 GB, git-ignored. Downloaded once (no Kaggle login needed).
if not (config.GAMES_CSV.exists() and config.REVIEWS_CSV.exists()):
    from steam_success import download
    download.main()

SCORES = {}   # step -> {model: test metrics}

def show(step, results, baseline=None):
    \"\"\"Print F1 / precision / recall per model and the F1 change vs the baseline.\"\"\"
    rows = []
    for m, r in results.items():
        row = {"step": step, "model": m, "n_features": r["n_features"], "threshold": r.get("threshold", 0.5),
               "f1": r["f1"], "precision": r["precision"], "recall": r["recall"]}
        if baseline is not None:
            row["delta_f1_vs_baseline"] = r["f1"] - baseline[m]["f1"]
        rows.append(row)
    SCORES[step] = {m: {k: r[k] for k in ("f1", "precision", "recall")} for m, r in results.items()}
    df = pd.DataFrame(rows).round(4)
    print(df.to_string(index=False))
    return df

def fit_all(state, models=C.MODEL_NAMES):
    out = {}
    for m in models:
        r = C.fit_test(state, m)
        out[m] = {k: r[k] for k in ("f1", "precision", "recall", "n_features")}
    return out"""),

    md("## 0b. Data discovery"),
    code("""raw = C.load_raw_games()   # Kaggle games_march2025_full.csv, list columns parsed (cached after first run)
print("games (Kaggle):", raw.shape)
print(raw.estimated_owners.value_counts().head(6).to_string())
test_ids = evaluate.load_test_appids()
print(f"\\nfixed test set: {len(test_ids):,} appids (20%, stratified, seed 42)")"""),

    md("""## 1. Data integration
`appid` is the key of the games table and `recommendationid` the key of the reviews table. The reviews are 1:N per game, so
they are aggregated per `appid` and LEFT JOINed onto the games in the transformation step, which keeps every game.
Reviews written after the Kaggle snapshot (2025-03-13) are **excluded**, because they come from after the label was taken."""),
    code("""reviews = C.load_raw_reviews()
print("reviews (Zenodo):", reviews.shape)
print("appid is a key of games:            ", integration.is_key(raw, "appid"))
print("recommendationid is a key of reviews:", integration.is_key(reviews, "recommendationid"))
after = reviews.timestamp_created_dt.gt(config.SNAPSHOT_DATE)
print(f"reviews written after the snapshot (excluded): {after.sum():,} ({after.mean():.1%})")
del reviews"""),

    md("""## Baseline: the model trained on the collected data before any preparation
- **Rows:** the raw Kaggle rows. The 13,656 `"0 - 0"` rows, whose owner count is missing, are labelled 0, as a naive analysis would do.
- **Features:** the 23 raw numeric columns, with no cleaning.
- **Models:** three fixed models, used unchanged in every preparation step:
  - HistGradientBoosting (main model)
  - LogisticRegression
  - RandomForest

*Note:* on these raw, unscaled columns LogisticRegression stops at its iteration limit without converging, so its F1 can vary by about ±0.01 with the number of CPU threads. HGB and RF are exactly reproducible."""),
    code("""base = S0.build(raw)
S0.check_labels(base)    # test labels identical to Phase One
res_base = fit_all(base)
_ = show("baseline", res_base)"""),

    md("""## 2a. Data preparation: cleaning
These are the Phase One steps (`prep.clean_games`, `prep.treat_outliers`), reused unchanged, plus Claude's fixes. Each fix was measured separately (table below; CV = 5-fold on the training split):
- recover hidden review counts for 2,870 games
- remove winsorized copies whose percentile caps were computed on train+test rows
- treat playtime = 0 as missing
- flag edition duplicates

Step 1h, which excluded inconsistent rows from fitting, was **rejected** because it lowered CV F1."""),
    code("""display(pd.read_csv(R / "stage1_cleaning.csv").query("model == 'hgb'")[["step", "notes", "cv_f1", "cv_f1_se", "f1"]]
        .rename(columns={"f1": "test_f1 (recorded)"}))
clean = S1.build_all(raw)[S1.CHOSEN]
res_clean = fit_all(clean)
_ = show("cleaning", res_clean, res_base)"""),

    md("""## 2b. Data preparation: transformation
- Everything learned from data is fitted on **training rows only**: winsorizing caps, z-scores, top-k genre/category/tag columns, developer/publisher frequencies, and out-of-fold target encoding. Phase One fitted these on all rows.
- Each numeric variable has one representation (log1p for counts).
- New features: dates, the aggregated Zenodo reviews (LEFT JOIN), tag votes, counts of languages, screenshots and movies, and similar."""),
    code("""display(pd.read_csv(R / "stage2_transformation.csv").query("model == 'hgb'")[["step", "cv_f1", "cv_f1_se", "n_features", "f1"]]
        .rename(columns={"f1": "test_f1 (recorded)"}))
trans = S2.build_all(clean, raw)[S2.CHOSEN]
res_trans = fit_all(trans)
_ = show("transformation", res_trans, res_base)"""),

    md("""## 2c. Data preparation: feature selection (feature set A)
- **Filter:** remove near-constant columns (one value in at least 99.9% of rows) and one column from each pair with |Spearman| ≥ 0.95.
- **Ranking:** rank the remaining features by HGB permutation importance.
- **k:** keep the top k, with k chosen by 5-fold CV on the training split (selection re-learned inside each fold, 1-SE rule).

**Popularity indicators are kept (feature set A).** The task explicitly allows historical data, including player reviews and ratings.
Feature sets B (no review volume) and C (no popularity indicators) are **supplementary experiments**, shown below and not run in this notebook.
They show how much the model depends on popularity signals. Some of these signals come from the same SteamSpy response as the label (verified in the scraper code).
Whether SteamSpy's owner estimate is computed from review counts is **unverified**."""),
    code("""if RECOMPUTE_K:
    cv_k, _ = S3.choose_k_variants(trans, {"A_all": S3.VARIANTS["A_all"]})
else:
    cv_k = pd.read_csv(R / "stage3_cv_by_k.csv")
display(cv_k.query("variant == 'A_all'")[["k", "cv_f1", "cv_f1_se", "chosen"]].round(4))
K = S3.chosen_k(cv_k, "A_all")
selected = S3.make_state(trans, "A_all", K)
res_sel = fit_all(selected)
_ = show("feature_selection", res_sel, res_base)"""),
    code("""display(Markdown("**Supplementary: dependence on popularity indicators** (final model configuration, recorded by stage 5)"))
display(pd.read_csv(R / "stage5_supplementary_variants.csv")[["variant", "k", "cv_f1_tuned", "test_f1", "test_precision", "test_recall", "test_roc_auc"]])"""),

    md("### Improvement table (test F1, each step cumulative, compared with the baseline)"),
    code("""rows = []
for m in C.MODEL_NAMES:
    for step in ("cleaning", "transformation", "feature_selection"):
        rows.append({**evaluate.improvement_row(step, SCORES["baseline"][m]["f1"], SCORES[step][m]["f1"]), "model": m,
                     "precision": round(SCORES[step][m]["precision"], 4), "recall": round(SCORES[step][m]["recall"], 4)})
improvement = pd.DataFrame(rows)
display(improvement)

# Reproducibility check against the table written by run_all.
# HGB and RF are deterministic -> exact match. The fixed baseline LR runs on raw, unscaled columns and does not
# converge (max_iter reached), so its F1 depends on the BLAS thread count (about +/-0.01) -> warn only.
saved = pd.read_csv(R / "improvement_table.csv")
chk = improvement.merge(saved, on=["step", "model"], suffixes=("", "_saved"))
assert len(chk) == 9
strict = chk.model.isin(["hgb", "rf"])
assert np.allclose(chk[strict].new_f1, chk[strict].new_f1_saved, atol=1e-4), "HGB/RF results differ from run_all"
assert np.allclose(chk[strict].baseline_f1, chk[strict].baseline_f1_saved, atol=1e-4)
lr_dev = (chk[~strict][["baseline_f1", "new_f1"]].to_numpy() - chk[~strict][["baseline_f1_saved", "new_f1_saved"]].to_numpy())
print("HGB and RF match results/claude/improvement_table.csv exactly")
print(f"LR max deviation from the saved table: {np.abs(lr_dev).max():.4f} (unconverged LR, thread-dependent; see REPORT.md)")"""),

    md("""## 3. Modeling
These choices were made with the same 5-fold CV on the training split:
- **Search:** default HGB, 24 random-search HGB settings, logistic regression and random-forest grids, and ensembles. The test set was not used.
- **Threshold:** the cross-validated score uses a threshold chosen on the other folds, so threshold tuning can't inflate it.
- **Re-check:** the leading settings were re-validated on a fresh, independent 5-fold split.

The chosen model is the tuned HGB with **threshold 0.764**."""),
    code("""if RECOMPUTE_MODEL:
    spec = S4.run(trans)
else:
    spec = S5.load_spec()
print(json.dumps({k: spec[k] for k in ("chosen", "params", "threshold", "cv_f1_tuned_seed42")}, indent=1))
cands = pd.read_csv(R / "stage4_candidates.csv")
display(cands.groupby(["split", "family"]).cv_f1_tuned.max().unstack(0).round(4))
final = S5.final_fit(trans, spec)
res_final = {"hgb (final)": {**{k: final[k] for k in ("f1", "precision", "recall", "n_features")}, "threshold": final["threshold"]}}
_ = show("final model", res_final, {"hgb (final)": res_base["hgb"]})"""),

    md("## 4. Testing: baseline vs final model on the same test set"),
    code("""y, proba, thr = final["y_test"], final["proba"], final["threshold"]
base_pred = pd.read_parquet(C.PROCESSED_DIR / "predictions" / "baseline__hgb.parquet").set_index("appid").loc[final["appid"]]
assert (base_pred.y_true.to_numpy() == y).all()
preds = {"baseline": base_pred.y_pred.to_numpy().astype(int), "final": (proba >= thr).astype(int)}
ci, deltas = S5.bootstrap(y, preds, [("final", "baseline")], n=2000)
summary = pd.DataFrame([{"model": k, **{m: round(v, 4) for m, v in evaluate.scores(y, p).items()},
                         "f1_95ci": f"[{ci[k]['f1'][0]:.3f}, {ci[k]['f1'][1]:.3f}]"} for k, p in preds.items()])
display(summary)
display(deltas.round(4))"""),
    code("""from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y, preds["final"], labels=[0, 1])
S5.plot_confusion(cm, C.FIGURES_DIR / "stage5_confusion_matrix.png")
display(Image(filename=str(C.FIGURES_DIR / "stage5_confusion_matrix.png"), width=420))
print(f"TN={cm[0,0]:,}  FP={cm[0,1]:,}  FN={cm[1,0]:,}  TP={cm[1,1]:,}")"""),
    code("""from sklearn.metrics import f1_score, precision_score, recall_score
grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
curve = pd.DataFrame([{"threshold": t, "precision": precision_score(y, proba >= t, zero_division=0),
                       "recall": recall_score(y, proba >= t), "f1": f1_score(y, proba >= t)} for t in grid])
S5.plot_threshold(curve, thr, C.FIGURES_DIR / "stage5_threshold_curve.png")
display(Image(filename=str(C.FIGURES_DIR / "stage5_threshold_curve.png"), width=620))
print("threshold fixed from training CV; the test curve is shown for transparency only")"""),

    md("### Verification: leakage audit and shuffled-label check"),
    code("""audit = S5.leakage_audit(trans, final)
print(json.dumps(audit, indent=1))"""),
    md("""**Shuffled-label check** (recorded in stage 5; it takes about 3 minutes, so it isn't re-run here). After the training labels are permuted and the whole pipeline is refitted:
- **F1:** the model never beats the trivial "everything successful" classifier.
- **Test AUC:** consistently a little *below* 0.5 (0.40–0.49 over 6 seeds) for the tuned configuration. For default HGB it scatters on both sides of 0.5 (0.45–0.58).
- **Interpretation:** the cause of this below-chance tendency is **not established**. It does not indicate leakage: leakage would push AUC above 0.5, and no shuffled model shows any skill."""),
    code("""display(pd.read_csv(R / "stage5_shuffled_labels_seeds.csv"))
display(pd.read_csv(R / "stage5_shuffled_labels_diagnosis.csv").groupby("config").test_auc.agg(["mean", "min", "max"]).round(4))"""),

    md("""### Error analysis
- **Where errors happen:** mostly at the 50,000-owner boundary, and wherever the review count disagrees with the owner estimate.
- **Drivers column:** each feature is replaced by its training median, one at a time, and the change in P(successful) is recorded."""),
    code("""table, breakdown, fp_ex, fn_ex = S5.error_tables(trans, final, n_examples=6)
display(breakdown[breakdown.dimension.isin(["owner bin (label source)", "reviews (positive+negative)"])]
        .query("FP > 0 or FN > 0").round(3))
cols = ["kind", "name", "release_date", "estimated_owners", "proba", "reviews_pos_neg", "recommendations", "peak_ccu", "price",
        "main_drivers (feature: push on P(success))"]
display(Markdown("**False positives** (predicted successful, labelled unsuccessful)")); display(fp_ex[cols])
display(Markdown("**False negatives** (predicted unsuccessful, labelled successful)")); display(fn_ex[cols])"""),

    md("""### Final feature table (saved for reuse)
This saves `appid`, `split`, `success` and the 60 final features, transformed with statistics learned from the training split only, to
`data/processed/claude/final_features.parquet`."""),
    code("""fz = final["featurizer"]
st = final["state"]
feat = pd.concat([fz.transform(st.train).assign(appid=st.train.appid.to_numpy(), split="train", success=st.train.success.to_numpy()),
                  fz.transform(st.test).assign(appid=st.test.appid.to_numpy(), split="test", success=st.test.success.to_numpy())])
feat = feat[["appid", "split", "success"] + fz.selected]
feat.to_parquet(C.PROCESSED_DIR / "final_features.parquet", index=False)
print(feat.shape, "->", C.PROCESSED_DIR / "final_features.parquet")"""),

    md("""## 5. Direct LLM prediction (same test set, same metric)
The team runs the LLM predictions separately. This cell scores any file `results/claude/llm_direct_predictions_<llm>.csv`
with columns `appid,prediction` (0/1) on the fixed test set, using the same metric. Test appids missing from a file are counted as wrong."""),
    code("""files = sorted(R.glob("llm_direct_predictions_*.csv"))
truth = pd.DataFrame({"appid": final["appid"], "y": y})
rows = [{"model": "baseline", **summary.iloc[0, 1:5].to_dict()}, {"model": "final pipeline", **summary.iloc[1, 1:5].to_dict()}]
for f in files:
    p = pd.read_csv(f)[["appid", "prediction"]]
    m = truth.merge(p.drop_duplicates("appid"), on="appid", how="left")
    coverage = 1 - m.prediction.isna().mean()
    m["prediction"] = m.prediction.fillna(1 - m.y).astype(int)  # missing -> counted as wrong
    rows.append({"model": f.stem.removeprefix("llm_direct_predictions_"), **{k: round(v, 4) for k, v in evaluate.scores(m.y, m.prediction).items()},
                 "coverage": round(coverage, 4)})
if not files:
    print("no direct LLM prediction files yet")
display(pd.DataFrame(rows))"""),
]


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, OUT)
    print("wrote", OUT.relative_to(config.ROOT))


if __name__ == "__main__":
    main()
