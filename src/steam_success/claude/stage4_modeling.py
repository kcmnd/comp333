"""Stage 4 -- Modeling (feature set A, chosen in stage 3).

Goal: maximise F1 without overfitting or leakage. The TEST SET IS NOT USED in this stage;
everything is decided on 5-fold CV of the training split, and the final evaluation happens
in stage 5.

Protocol
--------
1. Fold matrices. For each of the 5 stage-3 folds (same seed -> same folds), the stage-2
   featurizer and the stage-3 selection (filter + permutation ranking, top-k, variant A) are
   re-learned on the fold's training rows only. Every candidate model is trained and
   validated on exactly these matrices, so the model comparison is paired and free of
   selection bias.
2. Candidates.
   * hgb_default: HistGradientBoosting with sklearn defaults (the model used in stages 0-3)
   * hgb_rs_XX:   random search, N_HGB configs (learning rate, leaves, min leaf size, L2,
                  feature subsampling, class weights; early stopping on an inner 10% split)
   * lr_*:        logistic regression grid (C x class weights); inputs are z-scored in stage 2
   * rf_*:        random-forest grid (min leaf size x max_features x class weights)
   * ensemble:    mean of the out-of-fold probabilities of the best HGB, RF and LR
3. Scoring, per candidate, on out-of-fold (OOF) probabilities:
   * cv_f1_05       mean per-fold F1 at threshold 0.5
   * cv_f1_tuned    CROSS-FITTED threshold: for fold j the F1-optimal threshold is found on
                    the OOF predictions of the other four folds and applied to fold j. This
                    estimates F1 *including* the threshold choice without optimism.
   * oof_ap, oof_auc  threshold-free ranking quality
4. Selection. Best cv_f1_tuned. Because the random search compares many configurations
   (winner's curse), the top configurations and hgb_default are RE-VALIDATED on a fresh,
   independent 5-fold split (different seed, selection re-learned per fold); the final pick
   is the best mean over both splits. A more complex choice (tuned model / ensemble) is kept only
   if it beats the simpler one by more than one paired standard error.
5. Final threshold: the F1-optimal threshold on the pooled OOF probabilities of the chosen model
   (65k rows), saved with the model spec for stage 5.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from steam_success.claude import common as C
from steam_success.claude import stage3_feature_selection as S3

R = C.RESULTS_DIR
VARIANT = "A_all"
N_HGB = 24
REVALIDATE_SEED = 2025
TOP_REVALIDATE = 4


# --------------------------------------------------------------------------
# Fold matrices (selection re-learned inside every fold)
# --------------------------------------------------------------------------

def fold_matrices(state: C.StageData, k: int | None, seed: int = C.SEED, variant: str = VARIANT):
    """List of (fit_idx, val_idx, X_fit, X_val) on the training split; cached on disk."""
    cache = C.CACHE_DIR / f"stage4_folds_{variant}_k{k or 'all'}_seed{seed}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    tr = state.train.reset_index(drop=True)
    y = tr.success.astype(int)
    excl = {**S3.VARIANTS, **S3.SENSITIVITY, **S3.EXTRA}[variant]
    folds = StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y)
    out = []
    for i, (fit_idx, val_idx) in enumerate(folds):
        base = state.make_featurizer()
        X_fit = base.fit_transform(tr.iloc[fit_idx], y.iloc[fit_idx])
        X_val = base.transform(tr.iloc[val_idx])
        X_fit = X_fit[[c for c in X_fit.columns if c not in excl]]
        sel = S3.select(X_fit, y.iloc[fit_idx], k)["selected"]
        out.append((fit_idx, val_idx, X_fit[sel].astype("float32"), X_val[sel].astype("float32")))
        C.log(f"  fold matrices seed={seed} {i + 1}/5 ({len(sel)} features)")
        del base, X_fit, X_val
        C.gc.collect()
    pd.to_pickle(out, cache)
    return out


# --------------------------------------------------------------------------
# Candidates
# --------------------------------------------------------------------------

def hgb_search_space(n: int = N_HGB, seed: int = C.SEED) -> list[dict]:
    rng = np.random.default_rng(seed)
    cfgs = []
    for _ in range(n):
        cfgs.append(dict(
            learning_rate=float(np.exp(rng.uniform(np.log(0.02), np.log(0.2)))),
            max_leaf_nodes=int(rng.choice([15, 31, 63, 127])),
            min_samples_leaf=int(rng.choice([10, 20, 50, 100, 200])),
            l2_regularization=float(np.exp(rng.uniform(np.log(1e-3), np.log(10)))),
            max_features=float(rng.choice([0.5, 0.75, 1.0])),
            class_weight=[None, "balanced"][int(rng.integers(0, 2))],
        ))
    return cfgs


def candidates() -> list[tuple[str, str, object, dict]]:
    """(name, family, estimator, params)."""
    out = [("hgb_default", "hgb", HistGradientBoostingClassifier(random_state=C.SEED), {})]
    for i, p in enumerate(hgb_search_space()):
        est = HistGradientBoostingClassifier(max_iter=1000, early_stopping=True, n_iter_no_change=30,
                                             validation_fraction=0.1, random_state=C.SEED, **p)
        out.append((f"hgb_rs_{i:02d}", "hgb", est, p))
    for c in (0.01, 0.1, 1.0, 10.0):
        for cw in (None, "balanced"):
            p = dict(C=c, class_weight=cw)
            out.append((f"lr_C{c}_{cw or 'none'}", "lr", LogisticRegression(max_iter=2000, **p), p))
    for leaf in (1, 5, 20):
        for mf in ("sqrt", 0.33):
            p = dict(min_samples_leaf=leaf, max_features=mf, class_weight=None)
            out.append((f"rf_leaf{leaf}_mf{mf}", "rf",
                        RandomForestClassifier(n_estimators=300, n_jobs=C.N_JOBS, random_state=C.SEED, **p), p))
    for leaf in (5, 20):
        p = dict(min_samples_leaf=leaf, max_features="sqrt", class_weight="balanced_subsample")
        out.append((f"rf_leaf{leaf}_mfsqrt_bal", "rf",
                    RandomForestClassifier(n_estimators=300, n_jobs=C.N_JOBS, random_state=C.SEED, **p), p))
    return out


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def best_threshold(y, p) -> tuple[float, float]:
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0)[:-1]
    i = int(np.argmax(f1))
    return float(thr[i]), float(f1[i])


def score_oof(y: np.ndarray, oof: np.ndarray, folds) -> dict:
    val_sets = [v for _, v, *_ in folds]
    f1_05 = [f1_score(y[v], oof[v] >= 0.5) for v in val_sets]
    f1_tuned, thrs = [], []
    for j, v in enumerate(val_sets):
        others = np.concatenate([w for i, w in enumerate(val_sets) if i != j])
        t, _ = best_threshold(y[others], oof[others])
        thrs.append(t)
        f1_tuned.append(f1_score(y[v], oof[v] >= t))
    t_pooled, f1_pooled = best_threshold(y, oof)
    se = lambda a: float(np.std(a, ddof=1) / np.sqrt(len(a)))
    return {"cv_f1_05": float(np.mean(f1_05)), "cv_f1_05_se": se(f1_05),
            "cv_f1_tuned": float(np.mean(f1_tuned)), "cv_f1_tuned_se": se(f1_tuned),
            "threshold_pooled": t_pooled, "threshold_fold_min": min(thrs), "threshold_fold_max": max(thrs),
            "f1_pooled_at_pooled_thr (optimistic)": f1_pooled,
            "oof_ap": float(average_precision_score(y, oof)), "oof_auc": float(roc_auc_score(y, oof)),
            **{f"fold{j + 1}_f1_tuned": f for j, f in enumerate(f1_tuned)}}


def run_oof(est, family: str, folds, y: np.ndarray) -> tuple[np.ndarray, list[int]]:
    oof = np.zeros(len(y))
    n_iter = []
    for fit_idx, val_idx, X_fit, X_val in folds:
        m = clone(est)
        oof[val_idx] = C.fit_predict_proba(m, family, X_fit, y[fit_idx], [X_val])[0]
        n_iter.append(int(np.max(getattr(m, "n_iter_", 0))))
    return oof, n_iter


def evaluate_candidates(folds, y: np.ndarray, cands, tag: str) -> tuple[pd.DataFrame, dict]:
    rows, oofs = [], {}
    for name, family, est, params in cands:
        t0 = C.time.time()
        oof, n_iter = run_oof(est, family, folds, y)
        oofs[name] = oof
        s = score_oof(y, oof, folds)
        rows.append({"split": tag, "candidate": name, "family": family, "params": json.dumps(params),
                     **s, "hgb_iters_mean": np.mean(n_iter) if family == "hgb" else None,
                     "seconds": round(C.time.time() - t0, 1)})
        C.log(f"  [{tag}] {name:24s} F1@0.5={s['cv_f1_05']:.4f}  F1@tuned={s['cv_f1_tuned']:.4f}"
              f"±{s['cv_f1_tuned_se']:.4f}  AP={s['oof_ap']:.4f}  ({rows[-1]['seconds']}s)")
    return pd.DataFrame(rows), oofs


def add_ensemble(table: pd.DataFrame, oofs: dict, folds, y, tag: str) -> pd.DataFrame:
    best = {f: table[table.family == f].sort_values("cv_f1_tuned").candidate.iloc[-1] for f in ("hgb", "rf", "lr")}
    combos = {"ens_hgb_rf_lr": [best["hgb"], best["rf"], best["lr"]], "ens_hgb_rf": [best["hgb"], best["rf"]]}
    rows = []
    for name, members in combos.items():
        oof = np.mean([oofs[m] for m in members], axis=0)
        oofs[name] = oof
        s = score_oof(y, oof, folds)
        rows.append({"split": tag, "candidate": name, "family": "ensemble", "params": json.dumps(members), **s})
        C.log(f"  [{tag}] {name:24s} F1@0.5={s['cv_f1_05']:.4f}  F1@tuned={s['cv_f1_tuned']:.4f}±{s['cv_f1_tuned_se']:.4f}")
    return pd.concat([table, pd.DataFrame(rows)], ignore_index=True)


def paired(table: pd.DataFrame, a: str, b: str) -> tuple[float, float]:
    """Mean and SE of per-fold (a - b) cross-fitted F1."""
    cols = [f"fold{j}_f1_tuned" for j in range(1, 6)]
    d = table.set_index("candidate").loc[a, cols].to_numpy(float) - table.set_index("candidate").loc[b, cols].to_numpy(float)
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(5))


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def run(transform_state: C.StageData) -> dict:
    cv3 = pd.read_csv(R / "stage3_cv_by_k.csv")
    k = S3.chosen_k(cv3, VARIANT)
    y = transform_state.train.success.astype(int).to_numpy()

    # ---- main split (stage-3 folds) ----
    folds = fold_matrices(transform_state, k, C.SEED)
    saved = json.loads((C.PROCESSED_DIR / "stage3_cv_fold_val_indices.json").read_text())
    assert [v.tolist() for _, v, *_ in folds] == saved, "stage 4 must use the stage 3 folds"
    cands = candidates()
    table, oofs = evaluate_candidates(folds, y, cands, "seed42")
    table = add_ensemble(table, oofs, folds, y, "seed42")
    pd.DataFrame(oofs).assign(appid=transform_state.train.appid.to_numpy(), y=y).to_parquet(
        C.PROCESSED_DIR / "stage4_oof_seed42.parquet", index=False)

    # ---- re-validation of the top configurations on fresh folds ----
    singles = table[table.family != "ensemble"].sort_values("cv_f1_tuned", ascending=False)
    top = list(dict.fromkeys(list(singles.candidate.head(TOP_REVALIDATE)) + ["hgb_default"]))
    best_rf = singles[singles.family == "rf"].candidate.iloc[0]
    best_lr = singles[singles.family == "lr"].candidate.iloc[0]
    top = list(dict.fromkeys(top + [best_rf, best_lr]))
    del folds
    C.gc.collect()
    folds2 = fold_matrices(transform_state, k, REVALIDATE_SEED)
    by_name = {c[0]: c for c in cands}
    t2, oofs2 = evaluate_candidates(folds2, y, [by_name[n] for n in top], f"seed{REVALIDATE_SEED}")
    best_hgb2 = t2[t2.family == "hgb"].sort_values("cv_f1_tuned").candidate.iloc[-1]
    members = [best_hgb2, best_rf, best_lr]
    oofs2["ens_hgb_rf_lr"] = np.mean([oofs2[m] for m in members], axis=0)
    s = score_oof(y, oofs2["ens_hgb_rf_lr"], folds2)
    t2 = pd.concat([t2, pd.DataFrame([{"split": f"seed{REVALIDATE_SEED}", "candidate": "ens_hgb_rf_lr",
                                       "family": "ensemble", "params": json.dumps(members), **s}])],
                   ignore_index=True)
    full = pd.concat([table, t2], ignore_index=True)
    full.to_csv(R / "stage4_candidates.csv", index=False)

    # ---- choose ----
    both = full.pivot_table(index="candidate", columns="split", values="cv_f1_tuned").dropna()
    both["mean_both_splits"] = both.mean(axis=1)
    both = both.sort_values("mean_both_splits", ascending=False)
    winner = both.index[0]
    decision = {"k": k, "variant": VARIANT, "ranking_both_splits": both.round(4).reset_index().to_dict("records")}
    # simplicity rule: a complex winner must beat hgb_default by > 1 paired SE on BOTH splits
    checks = {}
    for tag, tab in (("seed42", table), (f"seed{REVALIDATE_SEED}", t2)):
        checks[tag] = paired(tab, winner, "hgb_default") if winner != "hgb_default" else (0.0, 0.0)
    decision["paired_vs_default"] = {t: {"delta": round(d, 4), "se": round(s_, 4)} for t, (d, s_) in checks.items()}
    if winner != "hgb_default" and not all(d > s_ for d, s_ in checks.values()):
        decision["note"] = f"{winner} not better than hgb_default by > 1 paired SE on both splits -> keep hgb_default"
        winner = "hgb_default"
    # an ensemble is kept only if it beats the best single model by > 1 paired SE on both splits
    if winner.startswith("ens"):
        best_single = both[~both.index.str.startswith("ens")].index[0]
        ok = all(paired(tab, winner, best_single)[0] > paired(tab, winner, best_single)[1]
                 for tab in (table, t2) if best_single in set(tab.candidate))
        if not ok:
            decision["note_ensemble"] = f"ensemble not > 1 SE better than {best_single} -> use {best_single}"
            winner = best_single
    decision["chosen"] = winner

    # ---- final spec: threshold from pooled OOF on the stage-3 folds ----
    row = table.set_index("candidate").loc[winner]
    decision["threshold"] = float(row.threshold_pooled)
    decision["cv_f1_tuned_seed42"] = float(row.cv_f1_tuned)
    decision["cv_f1_tuned_se_seed42"] = float(row.cv_f1_tuned_se)
    decision["cv_f1_05_seed42"] = float(row.cv_f1_05)
    if winner.startswith("ens"):
        decision["members"] = json.loads(row.params)
        decision["member_params"] = {m: json.loads(table.set_index("candidate").loc[m, "params"])
                                     for m in decision["members"]}
    else:
        decision["family"] = row.family
        decision["params"] = json.loads(row.params)
    C.save_json(decision, R / "stage4_final_model.json")
    return decision


def build_estimator(name: str):
    """Re-create a candidate estimator by name (used by stage 5)."""
    for n, family, est, _ in candidates():
        if n == name:
            return family, est
    raise KeyError(name)
