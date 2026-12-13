"""Stage 5 -- Testing: final evaluation on the fixed test set, checks, and error analysis.

The final model (stage 4 spec: tuned HGB + threshold, feature set A, k = 60) is fitted ONCE
on the full training split and scored ONCE on the fixed test split. Nothing here feeds back
into a modelling decision; the threshold-sensitivity curve on the test set is reported for
transparency only (the threshold was fixed in stage 4 from training-split CV).

Outputs (results/claude/):
    stage5_test_metrics.csv           F1 / precision / recall / accuracy / AUC / AP + bootstrap CIs
    stage5_bootstrap_deltas.csv       paired bootstrap of F1 differences (final vs baseline, ...)
    stage5_confusion_matrix.csv/.png  confusion matrix at the chosen threshold
    stage5_threshold_curve.csv/.png   precision / recall / F1 vs threshold (test) + CV F1 curve
    stage5_sanity_checks.json         shuffled labels, leakage audit, train/CV/test gap
    stage5_error_breakdown.csv        error rates by owner bin, review count, age, price, flags
    stage5_errors_fp.csv / _fn.csv    concrete misclassified games with local explanations
    stage5_supplementary_variants.csv B and C refitted with the final model configuration
    final_results.csv                 baseline -> each prep step -> final model (test F1, P, R)
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from steam_success import config, evaluate
from steam_success.claude import common as C
from steam_success.claude import stage1_cleaning as S1
from steam_success.claude import stage3_feature_selection as S3
from steam_success.claude import stage4_modeling as S4

R = C.RESULTS_DIR
PRED = C.PROCESSED_DIR / "predictions"
N_BOOT = 2000

# reference palette (dataviz skill, light mode)
INK, INK2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
SERIES = ["#257de0", "#f47230", "#00b894"]  # blue, orange, aqua: all-pairs validated
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]


# --------------------------------------------------------------------------
# Final fit
# --------------------------------------------------------------------------

def load_spec() -> dict:
    return json.loads((R / "stage4_final_model.json").read_text())


def final_fit(transform_state: C.StageData, spec: dict, variant: str = "A_all", k: int | None = None,
              threshold: float | None = None, train_override: pd.DataFrame | None = None) -> dict:
    k = spec["k"] if k is None else k
    family, est = S4.build_estimator(spec["chosen"])
    d = S3.make_state(transform_state, variant, k)
    if train_override is not None:
        d = C.StageData(d.name + "_override", train_override, d.test, d.make_featurizer, d.notes)
    thr = spec["threshold"] if threshold is None else threshold
    res = C.fit_test(d, family, threshold=thr, model=est)
    res["threshold"] = thr
    res["state"] = d
    return res


def metrics(y, proba, thr) -> dict:
    pred = (proba >= thr).astype(int)
    return {"f1": f1_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "accuracy": float((pred == y).mean()),
            "roc_auc": roc_auc_score(y, proba), "avg_precision": average_precision_score(y, proba)}


# --------------------------------------------------------------------------
# Bootstrap
# --------------------------------------------------------------------------

def bootstrap(y, preds: dict[str, np.ndarray], pairs: list[tuple[str, str]], n=N_BOOT, seed=C.SEED):
    """Percentile CIs for F1/P/R of each prediction vector and paired CIs of F1 differences."""
    rng = np.random.default_rng(seed)
    n_obs = len(y)
    stats = {k: {"f1": [], "precision": [], "recall": []} for k in preds}
    diffs = {f"{a} - {b}": [] for a, b in pairs}
    for _ in range(n):
        idx = rng.integers(0, n_obs, n_obs)
        yb = y[idx]
        f1b = {}
        for k, p in preds.items():
            pb = p[idx]
            tp = int((pb & yb).sum()); fp = int((pb & ~yb.astype(bool)).sum()); fn = int((~pb.astype(bool) & yb.astype(bool)).sum())
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1b[k] = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            stats[k]["f1"].append(f1b[k]); stats[k]["precision"].append(prec); stats[k]["recall"].append(rec)
        for a, b in pairs:
            diffs[f"{a} - {b}"].append(f1b[a] - f1b[b])
    ci = {k: {m: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for m, v in s.items()}
          for k, s in stats.items()}
    d = pd.DataFrame([{"comparison": k, "delta_f1_mean": float(np.mean(v)),
                       "ci95_low": float(np.percentile(v, 2.5)), "ci95_high": float(np.percentile(v, 97.5)),
                       "p_delta_le_0": float(np.mean(np.asarray(v) <= 0))} for k, v in diffs.items()])
    return ci, d


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------

def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)


def plot_confusion(cm: np.ndarray, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", SEQ)
    fig, ax = plt.subplots(figsize=(4.6, 4.0), facecolor=SURFACE)
    share = cm / cm.sum(axis=1, keepdims=True)  # colour = share of the TRUE class (row-normalised)
    ax.imshow(share, cmap=cmap, vmin=0, vmax=1)
    names = ["Unsuccessful", "Successful"]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}\n{share[i, j]:.1%} of true class", ha="center", va="center",
                    fontsize=9.5, color="#ffffff" if share[i, j] > 0.55 else INK)
    ax.set_xticks([0, 1], [f"Predicted\n{n.lower()}" for n in names])
    ax.set_yticks([0, 1], [f"True\n{n.lower()}" for n in names])
    ax.tick_params(length=0, colors=INK2, labelsize=9)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(f"Confusion matrix, test set (n = {cm.sum():,})", fontsize=10.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


def plot_threshold(curve: pd.DataFrame, chosen: float, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 3.8), facecolor=SURFACE)
    for col, color, label in (("precision", SERIES[0], "Precision"), ("recall", SERIES[1], "Recall"),
                              ("f1", SERIES[2], "F1")):
        ax.plot(curve.threshold, curve[col], color=color, lw=2, label=label)
        ax.annotate(label, (curve.threshold.iloc[-1], curve[col].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=INK)
    ax.axvline(chosen, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.annotate(f"chosen threshold {chosen:.3f}\n(from training CV)", (chosen, 0.08), xytext=(-6, 0),
                textcoords="offset points", ha="right", fontsize=8.5, color=INK2)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Decision threshold on predicted probability")
    ax.set_ylabel("Score on test set")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, loc="lower left", labelcolor=INK)
    ax.set_title("Precision, recall and F1 by threshold (test set)", fontsize=10.5, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------
# Sanity / leakage checks
# --------------------------------------------------------------------------

def leakage_audit(transform_state: C.StageData, res: dict) -> dict:
    out = {}
    tr, te = transform_state.train, transform_state.test
    out["label_columns_in_features"] = sorted(set(res["features"]) & (C.LABEL_COLS | {"estimated_owners"}))
    out["train_test_appid_overlap"] = len(set(tr.appid) & set(te.appid))
    out["test_rows"] = len(te)
    out["test_is_fixed_split"] = set(te.appid) == set(evaluate.load_test_appids())
    prepared = pd.read_parquet(config.GAMES_PREPARED, columns=["appid", "success"])
    m = te[["appid", "success"]].merge(prepared, on="appid", suffixes=("", "_p1"))
    out["test_labels_equal_phase1"] = bool((m.success == m.success_p1).all() and len(m) == len(te))
    rv = S1.clean_reviews(snapshot_only=True)
    out["max_review_timestamp_used"] = str(rv.timestamp_created_dt.max())
    out["reviews_after_snapshot_used"] = int(rv.timestamp_created_dt.gt(config.SNAPSHOT_DATE).sum())
    del rv
    # target encoding on test must equal a table built from TRAINING rows only
    base = res["featurizer"].base
    tab, prior = base._te_table(tr.primary_developer, tr.success.astype(int))
    expect = te.primary_developer.map(tab).fillna(prior).to_numpy()
    got = base._te(te)["developer_te"].to_numpy()
    out["developer_te_test_equals_train_only_table"] = bool(np.allclose(expect, got))
    # single-feature AUC on the test set (a near-perfect single feature would signal leakage)
    Xte = res["featurizer"].transform(te)
    y = te.success.astype(int).to_numpy()
    aucs = {c: float(max(roc_auc_score(y, Xte[c].fillna(Xte[c].median())),
                         1 - roc_auc_score(y, Xte[c].fillna(Xte[c].median())))) for c in Xte.columns}
    top = sorted(aucs.items(), key=lambda kv: -kv[1])[:5]
    out["top_single_feature_test_auc"] = {k: round(v, 4) for k, v in top}
    out["any_single_feature_auc_ge_0.95"] = any(v >= 0.95 for v in aucs.values())
    # near-duplicate games across the split (editions / same name)
    norm = lambda s: s.str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    train_names = set(norm(tr.name))
    dup = norm(te.name).isin(train_names).to_numpy()
    pred = (res["proba"] >= res["threshold"]).astype(int)
    out["test_games_whose_name_is_in_train"] = int(dup.sum())
    out["f1_on_those"] = float(f1_score(y[dup], pred[dup])) if dup.sum() and y[dup].sum() else None
    out["f1_on_the_rest"] = float(f1_score(y[~dup], pred[~dup]))
    return out


def shuffled_label_check(transform_state, spec, seed=C.SEED) -> dict:
    tr = transform_state.train.copy()
    tr["success"] = np.random.default_rng(seed).permutation(tr.success.to_numpy())
    r = final_fit(transform_state, spec, train_override=tr)
    y = r["y_test"]
    best = max(f1_score(y, r["proba"] >= t) for t in np.quantile(r["proba"], np.linspace(0.01, 0.99, 99)))
    return {"test_f1_at_chosen_threshold": float(r["f1"]), "test_auc": float(roc_auc_score(y, r["proba"])),
            "best_test_f1_any_threshold": float(best),
            "all_positive_f1": float(2 * y.mean() / (1 + y.mean()))}


# --------------------------------------------------------------------------
# Error analysis
# --------------------------------------------------------------------------

def local_explanations(res: dict, X: pd.DataFrame, rows: np.ndarray, train_X: pd.DataFrame, top: int = 3):
    """For each row: features whose replacement by the training median moves the probability most.

    A positive 'push' means the feature's actual value pushed the prediction TOWARDS 'successful'.
    """
    m = res["model"]
    med = train_X.median()
    out = []
    for r in rows:
        x = X.iloc[[r]]
        p0 = m.predict_proba(x.astype("float64"))[0, 1]
        batch = pd.concat([x] * X.shape[1], ignore_index=True).astype("float64")
        for j, c in enumerate(X.columns):
            batch.iloc[j, j] = med[c]
        p = m.predict_proba(batch)[:, 1]
        push = pd.Series(p0 - p, index=X.columns)
        top_feats = push.abs().sort_values(ascending=False).head(top).index
        out.append("; ".join(f"{c} {push[c]:+.2f}" for c in top_feats))
    return out


def error_tables(transform_state, res: dict, n_examples: int = 10):
    te = transform_state.test.reset_index(drop=True)
    y, proba, thr = res["y_test"], res["proba"], res["threshold"]
    pred = (proba >= thr).astype(int)
    owners = te.estimated_owners
    reviews = te.positive + te.negative
    df = pd.DataFrame({
        "appid": te.appid, "name": te.name, "release_date": te.release_date.dt.date,
        "estimated_owners": owners, "y_true": y, "proba": proba.round(3), "y_pred": pred,
        "reviews_pos_neg": reviews, "num_reviews_total": te.num_reviews_total,
        "recommendations": te.recommendations, "peak_ccu": te.peak_ccu, "price": te.price,
        "is_free": te.is_free, "age_days": te.age_days, "n_tags": te.n_tags,
        "developer": te.primary_developer, "publisher": te.primary_publisher,
        "edition_dup": te.edition_dup, "reviews_recovered": te.reviews_recovered,
    })
    df["outcome"] = np.select([(y == 1) & (pred == 1), (y == 0) & (pred == 0), (y == 0) & (pred == 1)],
                              ["TP", "TN", "FP"], "FN")
    # ---- breakdowns ----
    def breakdown(by: pd.Series, name: str) -> pd.DataFrame:
        g = df.groupby(by, observed=True)
        b = g.apply(lambda d: pd.Series({
            "games": len(d), "positives": int(d.y_true.sum()),
            "FP": int((d.outcome == "FP").sum()), "FN": int((d.outcome == "FN").sum()),
            "FP_rate_among_negatives": (d.outcome == "FP").sum() / max((d.y_true == 0).sum(), 1),
            "FN_rate_among_positives": (d.outcome == "FN").sum() / max(d.y_true.sum(), 1)}),
            include_groups=False).reset_index().rename(columns={by.name: "group"})
        b.insert(0, "dimension", name)
        return b
    bins = [-1, 0, 9, 49, 199, 999, 4999, np.inf]
    labels = ["0", "1-9", "10-49", "50-199", "200-999", "1k-5k", "5k+"]
    yr = pd.to_datetime(df.release_date).dt.year
    parts = [
        breakdown(df.estimated_owners.rename("estimated_owners"), "owner bin (label source)"),
        breakdown(pd.cut(df.reviews_pos_neg, bins, labels=labels).rename("reviews"), "reviews (positive+negative)"),
        breakdown(pd.cut(yr, [1990, 2014, 2018, 2021, 2023, 2024, 2025], labels=["<=2014", "2015-18", "2019-21", "2022-23", "2024", "2025"]).rename("year"), "release year"),
        breakdown(df.is_free.map({1: "free", 0: "paid"}).rename("price_type"), "free vs paid"),
        breakdown(df.edition_dup.map({1: "edition group", 0: "no"}).rename("edition"), "edition duplicate"),
        breakdown(df.reviews_recovered.map({1: "recovered", 0: "no"}).rename("rec"), "review counts recovered (1d)"),
    ]
    breakdown_df = pd.concat(parts, ignore_index=True)

    # ---- examples: most confident errors + a few borderline ones ----
    fp = df[df.outcome == "FP"].sort_values("proba", ascending=False)
    fn = df[df.outcome == "FN"].sort_values("proba", ascending=True)
    fp_ex = pd.concat([fp.head(n_examples), fp.tail(3)]).drop_duplicates("appid")
    fn_ex = pd.concat([fn.head(n_examples), fn.tail(3)]).drop_duplicates("appid")
    fp_ex["kind"] = ["most confident"] * min(n_examples, len(fp)) + ["borderline"] * (len(fp_ex) - min(n_examples, len(fp)))
    fn_ex["kind"] = ["most confident"] * min(n_examples, len(fn)) + ["borderline"] * (len(fn_ex) - min(n_examples, len(fn)))
    fz = res["featurizer"]
    X = fz.transform(te)
    tr = res["state"].train
    Xtr = fz.transform(tr)
    fp_ex["main_drivers (feature: push on P(success))"] = local_explanations(res, X, fp_ex.index.to_numpy(), Xtr)
    fn_ex["main_drivers (feature: push on P(success))"] = local_explanations(res, X, fn_ex.index.to_numpy(), Xtr)
    return df, breakdown_df, fp_ex, fn_ex


# --------------------------------------------------------------------------
# Supplementary: B and C with the final configuration
# --------------------------------------------------------------------------

def supplementary_variants(transform_state, spec) -> pd.DataFrame:
    cv3 = pd.read_csv(R / "stage3_cv_by_k.csv")
    family, est = S4.build_estimator(spec["chosen"])
    y = transform_state.train.success.astype(int).to_numpy()
    rows = []
    for v in ("A_all", "B_no_review_volume", "C_no_popularity"):
        k = S3.chosen_k(cv3, v)
        folds = S4.fold_matrices(transform_state, k, C.SEED, variant=v)
        oof, _ = S4.run_oof(est, family, folds, y)
        s = S4.score_oof(y, oof, folds)
        del folds
        C.gc.collect()
        r = final_fit(transform_state, spec, variant=v, k=k, threshold=s["threshold_pooled"])
        m = metrics(r["y_test"], r["proba"], r["threshold"])
        rows.append({"variant": v, "k": k or "all", "threshold_from_cv": round(s["threshold_pooled"], 4),
                     "cv_f1_tuned": round(s["cv_f1_tuned"], 4), "cv_f1_tuned_se": round(s["cv_f1_tuned_se"], 4),
                     **{f"test_{a}": round(b, 4) for a, b in m.items()}})
        C.save_predictions(f"stage5_final_{v}", r, r["threshold"])
        C.log(f"  supplementary {v}: CV F1 {s['cv_f1_tuned']:.4f}, test F1 {m['f1']:.4f}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def run(transform_state: C.StageData) -> dict:
    spec = load_spec()
    summary: dict = {"spec": {k: spec[k] for k in ("chosen", "threshold", "k", "variant", "params")}}

    # ---- 1. final fit + test metrics ----
    res = final_fit(transform_state, spec)
    y, proba, thr = res["y_test"], res["proba"], res["threshold"]
    C.save_predictions("stage5_final_A_all", res, thr)
    m_final = metrics(y, proba, thr)
    C.log(f"final model test: F1={m_final['f1']:.4f} P={m_final['precision']:.4f} R={m_final['recall']:.4f}")

    # comparison predictions (all on the same fixed test rows)
    def load(name, t=0.5):
        p = pd.read_parquet(PRED / f"{name}.parquet").set_index("appid").loc[res["appid"]]
        assert (p.y_true.to_numpy() == y).all()
        return p.proba.to_numpy(), t
    cmp = {"final (tuned HGB, thr %.3f)" % thr: (proba, thr),
           "final model @ 0.5": (proba, 0.5),
           "baseline (raw, HGB default)": load("baseline__hgb"),
           "after cleaning (HGB default)": load(f"{S1.CHOSEN}__hgb"),
           "after transformation (HGB default)": load("2f_target_encoding__hgb"),
           "after feature selection A (HGB default)": load("3_A_all_k60__hgb")}
    preds = {k: (p >= t).astype(int) for k, (p, t) in cmp.items()}
    fkey = list(cmp)[0]
    pairs = [(fkey, "baseline (raw, HGB default)"), (fkey, "after feature selection A (HGB default)"),
             ("after feature selection A (HGB default)", "baseline (raw, HGB default)")]
    ci, deltas = bootstrap(y, preds, pairs)
    rows = []
    for k, (p, t) in cmp.items():
        mm = metrics(y, p, t)
        rows.append({"model": k, "threshold": t, **{a: round(b, 4) for a, b in mm.items()},
                     "f1_ci95": f"[{ci[k]['f1'][0]:.4f}, {ci[k]['f1'][1]:.4f}]",
                     "precision_ci95": f"[{ci[k]['precision'][0]:.4f}, {ci[k]['precision'][1]:.4f}]",
                     "recall_ci95": f"[{ci[k]['recall'][0]:.4f}, {ci[k]['recall'][1]:.4f}]"})
    pd.DataFrame(rows).to_csv(R / "stage5_test_metrics.csv", index=False)
    deltas.round(4).to_csv(R / "stage5_bootstrap_deltas.csv", index=False)

    # ---- 2. confusion matrix ----
    cm = confusion_matrix(y, (proba >= thr).astype(int), labels=[0, 1])
    pd.DataFrame(cm, index=["true_unsuccessful", "true_successful"],
                 columns=["pred_unsuccessful", "pred_successful"]).to_csv(R / "stage5_confusion_matrix.csv")
    plot_confusion(cm, C.FIGURES_DIR / "stage5_confusion_matrix.png")

    # ---- 3. threshold sensitivity (test, report only) + CV curve ----
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    oof = pd.read_parquet(C.PROCESSED_DIR / "stage4_oof_seed42.parquet")
    curve = pd.DataFrame([{"threshold": t, "precision": precision_score(y, proba >= t, zero_division=0),
                           "recall": recall_score(y, proba >= t), "f1": f1_score(y, proba >= t),
                           "cv_oof_f1": f1_score(oof.y, oof[spec["chosen"]] >= t)} for t in grid])
    curve.round(4).to_csv(R / "stage5_threshold_curve.csv", index=False)
    plot_threshold(curve, thr, C.FIGURES_DIR / "stage5_threshold_curve.png")
    best = curve.loc[curve.f1.idxmax()]
    summary["threshold"] = {"chosen": thr, "test_f1_at_chosen": m_final["f1"],
                            "test_optimal_threshold (hindsight, not used)": float(best.threshold),
                            "test_f1_at_test_optimal": float(best.f1),
                            "test_f1_range_thr_0.6_to_0.85": [float(curve[curve.threshold.between(0.6, 0.85)].f1.min()),
                                                              float(curve[curve.threshold.between(0.6, 0.85)].f1.max())]}

    # ---- 4. sanity + leakage ----
    trX = res["featurizer"].transform(res["state"].train)
    p_tr = res["model"].predict_proba(trX.astype("float64"))[:, 1]
    summary["train_cv_test_gap"] = {
        "train_f1 (refit on all train, in-sample)": float(f1_score(res["state"].train.success, p_tr >= thr)),
        "cv_f1_tuned (stage 4)": spec["cv_f1_tuned_seed42"], "test_f1": m_final["f1"]}
    del trX
    summary["leakage_audit"] = leakage_audit(transform_state, res)
    C.log("  leakage audit done; running shuffled-label check")
    summary["shuffled_labels"] = shuffled_label_check(transform_state, spec)
    summary["confusion_matrix"] = {"TN": int(cm[0, 0]), "FP": int(cm[0, 1]), "FN": int(cm[1, 0]), "TP": int(cm[1, 1])}
    summary["final_test_metrics"] = {k: round(v, 4) for k, v in m_final.items()}

    # ---- 5. error analysis ----
    table, breakdown, fp_ex, fn_ex = error_tables(transform_state, res)
    table.to_parquet(C.PROCESSED_DIR / "stage5_test_predictions_detailed.parquet", index=False)
    breakdown.round(4).to_csv(R / "stage5_error_breakdown.csv", index=False)
    fp_ex.to_csv(R / "stage5_errors_fp.csv", index=False)
    fn_ex.to_csv(R / "stage5_errors_fn.csv", index=False)

    # ---- 6. supplementary B / C with the final configuration ----
    C.log("  supplementary variants with the final configuration")
    supplementary_variants(transform_state, spec).to_csv(R / "stage5_supplementary_variants.csv", index=False)

    # ---- 7. pipeline summary (baseline -> steps -> final), test F1 / P / R ----
    order = ["baseline (raw, HGB default)", "after cleaning (HGB default)", "after transformation (HGB default)",
             "after feature selection A (HGB default)", fkey]
    tm = pd.read_csv(R / "stage5_test_metrics.csv").set_index("model").loc[order]
    base_f1 = tm.f1.iloc[0]
    fr = tm[["threshold", "f1", "precision", "recall", "f1_ci95"]].reset_index()
    fr["delta_f1_vs_baseline"] = (fr.f1 - base_f1).round(4)
    fr.to_csv(R / "final_results.csv", index=False)

    C.save_json(summary, R / "stage5_sanity_checks.json")
    return summary
