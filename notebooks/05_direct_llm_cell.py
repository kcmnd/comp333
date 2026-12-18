# %% [markdown]
# ## 4b. Direct LLM prediction vs the trained pipelines (same 300-game test sample, same metric)
# Claude and Gemini each predicted 300 games from the fixed test set directly (3 chats of 100, with 400 labelled train games attached).
# Both pipelines (baseline and final) are scored on the same 300 appids.
# Claude Opus 5.5 and Gemini 3 Flash Preview helped build the classifiers.
# Claude Sonnet 5.5 and Gemini 4 Neon supplied the direct predictions.
# Missing or invalid LLM rows would count as wrong.
# Files used: prompts/05_direct_llm_prediction/inputs/ (labels, train examples, test batches), results/llm_direct_predictions_*.csv,
# results/pipeline_sample_predictions.csv (saved test predictions of the pipelines on the sample).

# %%
from pathlib import Path
import numpy as np
import pandas as pd

try:
    from steam_success import config, evaluate
    ROOT = Path(config.ROOT)
    scores = evaluate.scores
except Exception:  # repo not installed: run from the repo root with the same definitions
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    ROOT = Path.cwd()
    def scores(y_true, y_pred):
        return {"f1": f1_score(y_true, y_pred, pos_label=1), "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
                "recall": recall_score(y_true, y_pred, pos_label=1), "accuracy": accuracy_score(y_true, y_pred)}

INPUTS = ROOT / "prompts" / "05_direct_llm_prediction" / "inputs"
RESULTS = ROOT / "results"
CLAUDE_PRED = ROOT / "data" / "processed" / "claude" / "predictions"   # saved by the Claude pipeline, if it was run in this session
GEMINI_PRED = ROOT / "data" / "processed" / "gemini" / "predictions" / "stage6_final_predictions.parquet"   # from the Gemini pipeline (PR #1)
USE_LIVE_PIPELINE = True   # False = only use results/pipeline_sample_predictions.csv

def f1_ci(y, p, n=2000, seed=42):
    rng = np.random.RandomState(seed); y, p = np.asarray(y), np.asarray(p); vals = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y)); tp = ((y[i] == 1) & (p[i] == 1)).sum()
        d = 2 * tp + ((y[i] == 0) & (p[i] == 1)).sum() + ((y[i] == 1) & (p[i] == 0)).sum()
        vals.append(2 * tp / d if d else 0.0)
    return np.percentile(vals, 2.5), np.percentile(vals, 97.5)

def table_row(name, y, p, coverage=1.0):
    y, p = np.asarray(y), np.asarray(p)
    lo, hi = f1_ci(y, p)
    return {"model": name, "n_games": len(y), **{k: round(v, 4) for k, v in scores(y, p).items()},
            "tp": int(((y == 1) & (p == 1)).sum()), "fp": int(((y == 0) & (p == 1)).sum()),
            "fn": int(((y == 1) & (p == 0)).sum()), "tn": int(((y == 0) & (p == 0)).sum()),
            "f1_ci95": f"[{lo:.3f}, {hi:.3f}]", "coverage": round(coverage, 4)}

def show(df):
    display(df) if "display" in globals() else print(df.to_string(index=False))

# 1) the 300 sample games and their true labels
truth = pd.read_csv(INPUTS / "sample_300_labels.csv")[["appid", "success"]]
assert len(truth) == 300 and truth.appid.is_unique and truth.success.sum() == 45

# 2) trained pipelines on the same appids (saved parquet files if present, else the saved sample predictions)
#    each entry: name, parquet path, true-label column, prediction column, column in the sample CSV, optional score column
saved = pd.read_csv(RESULTS / "pipeline_sample_predictions.csv").set_index("appid")
assert saved.index.is_unique and saved.loc[truth.appid, "y_true"].tolist() == truth.success.tolist()
sources = {
    "Claude pipeline, baseline (HGB)": (CLAUDE_PRED / "baseline__hgb.parquet", "y_true", "y_pred", "baseline_hgb_pred", None),
    "Claude pipeline, final (HGB)": (CLAUDE_PRED / "stage5_final_A_all.parquet", "y_true", "y_pred", "final_pipeline_hgb_pred", "proba"),
    "Gemini pipeline, baseline (HGB)": (None, None, None, "gemini_pipeline_baseline_pred", None),
    "Gemini pipeline, final (HGB)": (GEMINI_PRED, "true_label", "pred_label", "gemini_pipeline_final_pred", "pred_prob"),
}
pipe, full, probabilities = {}, [], {}
for name, (path, ycol, pcol, csvcol, score_col) in sources.items():
    if USE_LIVE_PIPELINE and path is not None and path.exists():
        d = pd.read_parquet(path).set_index("appid")
        assert set(truth.appid) <= set(d.index), f"sample appids missing from {path.name}"
        assert (d.loc[truth.appid, ycol].astype(int).to_numpy() == truth.success.to_numpy()).all(), f"labels differ in {path.name}"
        pipe[name] = d.loc[truth.appid, pcol].astype(int).to_numpy()
        if score_col and score_col in d:
            probabilities[name] = d.loc[truth.appid, score_col].to_numpy()
        full.append(table_row(name + ", full test", d[ycol].astype(int), d[pcol].astype(int)))
    else:
        pipe[name] = saved.loc[truth.appid, csvcol].astype(int).to_numpy()

rows = [table_row(k, truth.success, v) for k, v in pipe.items()]

# 3) direct LLM predictions (appid,prediction); missing rows are counted as wrong
llm_pred = {}
for llm in ["claude", "gemini"]:
    p = pd.read_csv(RESULTS / f"llm_direct_predictions_{llm}.csv")[["appid", "prediction"]].drop_duplicates("appid")
    p = p[p.prediction.isin([0, 1])]
    m = truth.merge(p, on="appid", how="left")
    coverage = 1 - m.prediction.isna().mean()
    m["prediction"] = m.prediction.fillna(1 - m.success).astype(int)
    llm_pred[llm] = (m.prediction.to_numpy(), coverage)
    rows.append(table_row(f"{llm.capitalize()}, direct LLM", m.success, m.prediction, coverage))

# 4) extra reference: one review-count rule fit on the 400 train examples only
train = pd.read_csv(INPUTS / "train_examples.csv")
test = pd.concat([pd.read_csv(INPUTS / f"test_batch_{k}.csv").assign(batch=k) for k in (1, 2, 3)])
assert set(test.appid) == set(truth.appid)
test = truth.merge(test, on="appid", validate="one_to_one")
thr = max(sorted(set(train.reviews_positive)), key=lambda t: scores(train.success, (train.reviews_positive >= t).astype(int))["f1"])
rows.append(table_row(f"rule: reviews_positive >= {thr} (fit on train examples)", test.success, (test.reviews_positive >= thr).astype(int)))

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
print("Same 300 test games (45 successful), binary F1 on the successful class")
show(pd.DataFrame(rows))

# 5) Compare both chats with the Colab classifier and Neon with the Gemini-assisted classifier.
matched = []
claude_model = "Claude pipeline, final (HGB)"
gemini_model = "Gemini pipeline, final (HGB)"
for llm, model, assistant, chat in [
    ("claude", claude_model, "Claude Opus 5.5", "Claude Sonnet 5.5"),
    ("gemini", claude_model, "Claude Opus 5.5", "Gemini 4 Neon"),
    ("gemini", gemini_model, "Gemini 3 Flash Preview", "Gemini 4 Neon"),
]:
    mp = table_row(model, truth.success, pipe[model])
    lp = table_row(f"{llm.capitalize()}, direct LLM", truth.success, llm_pred[llm][0])
    matched.append({"pipeline_assistant": assistant, "direct_chat": chat, "pipeline_f1": mp["f1"], "direct_llm_f1": lp["f1"],
                    "llm_minus_pipeline": round(lp["f1"] - mp["f1"], 4), "pipeline_ci95": mp["f1_ci95"], "direct_llm_ci95": lp["f1_ci95"]})
print("\nFinal HGB classifier vs direct chat on the same 300 games")
show(pd.DataFrame(matched))

# 6) Explain the score gaps using the returned labels, without treating missing answers as real calls.
if all(coverage == 1 for _, coverage in llm_pred.values()):
    games = test[["appid", "batch", "name", "success"]].copy()
    calls = pd.DataFrame({"Claude_HGB": pipe[claude_model], "Gemini_HGB": pipe[gemini_model],
                          "Sonnet": llm_pred["claude"][0], "Neon": llm_pred["gemini"][0]})
    print("\nWho was correct when the methods disagreed?")
    pairs = []
    for first, second in [("Claude_HGB", "Sonnet"), ("Claude_HGB", "Neon"),
                          ("Gemini_HGB", "Neon"), ("Sonnet", "Neon")]:
        a, b = calls[first].eq(games.success), calls[second].eq(games.success)
        pairs.append({"first": first, "second": second, "only_first_correct": (a & ~b).sum(),
                      "only_second_correct": (b & ~a).sum(),
                      "shared_false_alarms": (~a & ~b & games.success.eq(0)).sum()})
    show(pd.DataFrame(pairs))

    different = calls.nunique(axis=1) > 1
    games = games.join(calls)
    games["reviews"] = test.reviews_positive + test.reviews_negative
    for model, column in [(claude_model, "Claude_HGB_score"), (gemini_model, "Gemini_HGB_score")]:
        if model in probabilities:
            games[column] = probabilities[model].round(4)
    print(f"\n{different.sum()} games where the two final classifiers and two chats did not all agree")
    show(games.loc[different])

    # Chat scores transcribed from claude/batch2_reasoning.md lines 174-182
    # and gemini/batch1_reasoning.md lines 705, 812 and 821. None of these scores equals its cutoff.
    print("\nSensitivity check on all 300 games. Only the listed chat overrides are reversed.")
    for chat, batch, cutoff, reported in [
        ("Sonnet", 2, 0.5, {284990: 0.62, 340350: 0.90, 402340: 0.51, 839870: 0.51, 1564600: 0.77}),
        ("Neon", 1, 0.36, {629030: 0.105727, 702700: 0.578094}),
    ]:
        selected = games.set_index("appid").loc[list(reported), ["batch", "name", "success", chat]]
        selected["chat_score"] = pd.Series(reported)
        selected["before_override"] = selected.chat_score.gt(cutoff).astype(int)
        assert selected.batch.eq(batch).all() and selected[chat].ne(selected.before_override).all()
        hypothetical = games.appid.map(selected.before_override).fillna(games[chat]).astype(int)
        print(f"\n{chat}, batch {batch}, cutoff {cutoff}")
        show(selected.reset_index())
        for label, pred in [("As returned", games[chat]), ("Overrides reversed", hypothetical)]:
            tp = (pred.eq(1) & games.success.eq(1)).sum()
            fp = (pred.eq(1) & games.success.eq(0)).sum()
            print(f"{label}: TP {tp}, FP {fp}, FN {games.success.sum() - tp}, F1 {scores(games.success, pred)['f1']:.4f}")
else:
    print("Skipping game-level comparisons because some chat answers are missing or invalid.")

# 7) optional: the full 16,259-game test set, only possible for the trained pipelines
if full:
    print("\nFull test set (16,259 games), trained pipelines only; the LLMs were not run on it")
    show(pd.DataFrame(full))
