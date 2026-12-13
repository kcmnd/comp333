"""Run the Claude Phase Two pipeline stage by stage and save every number.

    uv run python -m steam_success.claude.run_all --stages 0 1 2 3

Outputs (results/claude/):
    stage0_baseline.csv            baseline, three fixed models
    stage1_cleaning.csv            every cleaning sub-step (HGB CV + test for all models)
    stage2_transformation.csv      every transformation sub-step
    stage3_feature_groups.csv      every feature, its popularity group and the variants keeping it
    stage3_cv_by_k.csv             CV F1 for every (variant, k), same 5 folds for all variants
    stage3_variants.csv            per variant: chosen k, CV F1, test F1 for the three models
    stage3_selected_<variant>.csv  final ranking + selected flag per variant
    stage3_filter_<variant>.csv    columns dropped by the filter and why
    improvement_table.csv          baseline -> cleaning -> transformation -> feature selection
"""

from __future__ import annotations

import argparse

import pandas as pd

from steam_success import evaluate
from steam_success.claude import common as C
from steam_success.claude import stage0_baseline as S0
from steam_success.claude import stage1_cleaning as S1
from steam_success.claude import stage2_transformation as S2
from steam_success.claude import stage3_feature_selection as S3
from steam_success.claude import stage4_modeling as S4
from steam_success.claude import stage5_testing as S5

R = C.RESULTS_DIR


def _score_state(d: C.StageData, stage: str, models=C.MODEL_NAMES, cv: bool = True) -> list[dict]:
    rows = []
    cvres = C.cv_f1(d, C.MAIN_MODEL) if cv else {}
    for m in models:
        res = C.fit_test(d, m)
        C.save_predictions(f"{d.name}__{m}", res)
        row = {"stage": stage, "step": d.name, "model": m, "notes": d.notes,
               "n_train_fit": res["n_train"], "n_features": res["n_features"],
               **{k: round(res[k], 4) for k in ("f1", "precision", "recall", "accuracy")}}
        if m == C.MAIN_MODEL and cv:
            row.update(cv_f1=round(cvres["cv_f1"], 4), cv_f1_se=round(cvres["cv_f1_se"], 4))
        rows.append(row)
        C.log(f"{d.name:28s} {m:3s} test F1={res['f1']:.4f}"
              + (f"  CV F1={cvres['cv_f1']:.4f}±{cvres['cv_f1_se']:.4f}" if m == C.MAIN_MODEL and cv else ""))
    return rows


def stage0(raw):
    d = S0.build(raw)
    S0.check_labels(d)
    df = pd.DataFrame(_score_state(d, "0_baseline"))
    df.to_csv(R / "stage0_baseline.csv", index=False)
    return d, df


def stage1(raw):
    states = S1.build_all(raw)
    rows = []
    for k in list(states):
        rows += _score_state(states[k], "1_cleaning")
        if k != S1.CHOSEN:  # free memory as soon as a state is scored
            del states[k]
            C.gc.collect()
    df = pd.DataFrame(rows)
    df["chosen"] = df.step.eq(S1.CHOSEN)
    df.to_csv(R / "stage1_cleaning.csv", index=False)
    return states[S1.CHOSEN], df


def stage2(raw, clean_state):
    rows = _score_state(S2.phase_one_state(), "2_transformation")  # reference: Phase One table as-is
    states = S2.build_all(clean_state, raw)
    for k, d in states.items():
        rows += _score_state(d, "2_transformation")
    df = pd.DataFrame(rows)
    df["chosen"] = df.step.eq(S2.CHOSEN)
    df.to_csv(R / "stage2_transformation.csv", index=False)
    return states[S2.CHOSEN], df


def stage3(transform_state, sensitivity: bool = True):
    # feature inventory and group assignment (columns from a full-train fit)
    f = transform_state.make_featurizer()
    cols = list(f.fit_transform(transform_state.train, transform_state.train.success).columns)
    S3.check_groups(cols)
    S3.group_table(cols).to_csv(R / "stage3_feature_groups.csv", index=False)

    variants = dict(S3.VARIANTS)
    if sensitivity:
        variants.update(S3.SENSITIVITY)
    cv, _ = S3.choose_k_variants(transform_state, variants)
    cv.to_csv(R / "stage3_cv_by_k.csv", index=False)
    C.save_json(cv.attrs["fold_ids"], C.PROCESSED_DIR / "stage3_cv_fold_val_indices.json")

    rows, states = [], {}
    for v in variants:
        k = S3.chosen_k(cv, v)
        d = S3.make_state(transform_state, v, k)
        states[v] = d
        best = cv[(cv.variant == v) & cv.chosen].iloc[0]
        for m in C.MODEL_NAMES:
            res = C.fit_test(d, m)
            C.save_predictions(f"{d.name}__{m}", res)
            if m == C.MAIN_MODEL:
                fz = res["featurizer"]
                sel = fz.ranking.rename("perm_importance_ap").to_frame()
                sel["selected"] = sel.index.isin(fz.selected)
                sel["rank"] = range(1, len(sel) + 1)
                sel.to_csv(R / f"stage3_selected_{v}.csv", index_label="feature")
                fz.filter_report.to_csv(R / f"stage3_filter_{v}.csv", index=False)
            rows.append({"variant": v, "description": S3.VARIANT_DESCRIPTIONS[v],
                         "n_excluded_by_group": len(variants[v]), "k": k or "all",
                         "n_features": res["n_features"], "model": m,
                         "cv_f1": round(best.cv_f1, 4) if m == C.MAIN_MODEL else None,
                         "cv_f1_se": round(best.cv_f1_se, 4) if m == C.MAIN_MODEL else None,
                         **{x: round(res[x], 4) for x in ("f1", "precision", "recall", "accuracy")}})
            C.log(f"stage3 {v:20s} k={k or 'all'} {m} test F1={res['f1']:.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(R / "stage3_variants.csv", index=False)
    return states, df


def stage3_extra(transform_state, variants: dict[str, set[str]]):
    """Run extra variants on the SAME folds and append them to the stage 3 CSVs."""
    import json
    cv, _ = S3.choose_k_variants(transform_state, variants)
    saved = json.loads((C.PROCESSED_DIR / "stage3_cv_fold_val_indices.json").read_text())
    assert cv.attrs["fold_ids"] == saved, "extra variants must use the same CV folds"
    old = pd.read_csv(R / "stage3_cv_by_k.csv")
    pd.concat([old[~old.variant.isin(variants)], cv]).to_csv(R / "stage3_cv_by_k.csv", index=False)
    rows = []
    for v in variants:
        k = S3.chosen_k(cv, v)
        d = S3.make_state(transform_state, v, k)
        best = cv[(cv.variant == v) & cv.chosen].iloc[0]
        for m in C.MODEL_NAMES:
            res = C.fit_test(d, m)
            C.save_predictions(f"{d.name}__{m}", res)
            if m == C.MAIN_MODEL:
                fz = res["featurizer"]
                sel = fz.ranking.rename("perm_importance_ap").to_frame()
                sel["selected"] = sel.index.isin(fz.selected)
                sel["rank"] = range(1, len(sel) + 1)
                sel.to_csv(R / f"stage3_selected_{v}.csv", index_label="feature")
                fz.filter_report.to_csv(R / f"stage3_filter_{v}.csv", index=False)
            rows.append({"variant": v, "description": S3.VARIANT_DESCRIPTIONS[v],
                         "n_excluded_by_group": len(variants[v]), "k": k or "all",
                         "n_features": res["n_features"], "model": m,
                         "cv_f1": round(best.cv_f1, 4) if m == C.MAIN_MODEL else None,
                         "cv_f1_se": round(best.cv_f1_se, 4) if m == C.MAIN_MODEL else None,
                         **{x: round(res[x], 4) for x in ("f1", "precision", "recall", "accuracy")}})
            C.log(f"stage3 {v:20s} k={k or 'all'} {m} test F1={res['f1']:.4f}")
    old = pd.read_csv(R / "stage3_variants.csv")
    pd.concat([old[~old.variant.isin(variants)], pd.DataFrame(rows)]).to_csv(R / "stage3_variants.csv", index=False)
    f = transform_state.make_featurizer()
    cols = list(f.fit_transform(transform_state.train, transform_state.train.success).columns)
    S3.group_table(cols).to_csv(R / "stage3_feature_groups.csv", index=False)


MAIN_VARIANT = "A_all"  # team decision (2026-12-12): keep popularity indicators; B/C are supplementary


def improvement_table() -> pd.DataFrame:
    """Baseline vs cumulative state after each preparation step, every model, test F1.

    Main table uses feature set A. B and C (stage 3 popularity experiments) go to
    supplementary_popularity_table.csv with the same baseline, for reference only.
    """
    s0 = pd.read_csv(R / "stage0_baseline.csv")
    s1 = pd.read_csv(R / "stage1_cleaning.csv")
    s2 = pd.read_csv(R / "stage2_transformation.csv")
    s3 = pd.read_csv(R / "stage3_variants.csv") if (R / "stage3_variants.csv").exists() else None
    rows, supp = [], []
    for m in C.MODEL_NAMES:
        base = s0[s0.model == m].f1.iloc[0]
        steps = [("cleaning", s1[(s1.model == m) & s1.chosen].iloc[0], f"stage1 {S1.CHOSEN}"),
                 ("transformation", s2[(s2.model == m) & s2.chosen].iloc[0], f"stage2 {S2.CHOSEN}")]
        if s3 is not None:
            r = s3[(s3.model == m) & (s3.variant == MAIN_VARIANT)].iloc[0]
            steps.append(("feature_selection", r, f"variant {MAIN_VARIANT}, k={r.k}, {r.n_features} features"))
            for v in s3.variant.unique():
                rv = s3[(s3.model == m) & (s3.variant == v)].iloc[0]
                row = evaluate.improvement_row(f"feature_selection[{v}]", base, rv.f1)
                supp.append({**row, "model": m, "k": rv.k, "description": rv.description})
        for step, r, note in steps:
            row = evaluate.improvement_row(step, base, r.f1)
            rows.append({"step": row["step"], "model": m, "baseline_f1": row["baseline_f1"],
                         "new_f1": row["new_f1"], "delta": row["delta"], "notes": note})
    df = pd.DataFrame(rows)
    df.to_csv(R / "improvement_table.csv", index=False)
    if supp:
        pd.DataFrame(supp).to_csv(R / "supplementary_popularity_table.csv", index=False)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="*", type=int, default=[0, 1, 2, 3])
    ap.add_argument("--no-sensitivity", action="store_true")
    ap.add_argument("--extra", action="store_true", help="also run stage3 EXTRA variants (same folds)")
    a = ap.parse_args(argv)
    raw = C.load_raw_games()
    if 0 in a.stages:
        stage0(raw)
        C.gc.collect()
    if 1 in a.stages:
        clean_state, _ = stage1(raw)
    else:
        clean_state = S1.build_all(raw)[S1.CHOSEN]
    if 2 in a.stages:
        transform_state, _ = stage2(raw, clean_state)
    else:
        transform_state = S2.build_all(clean_state, raw)[S2.CHOSEN]
    C.gc.collect()
    if 3 in a.stages:
        stage3(transform_state, sensitivity=not a.no_sensitivity)
    if a.extra:
        stage3_extra(transform_state, S3.EXTRA)
    if 4 in a.stages:
        decision = S4.run(transform_state)
        C.log(f"stage 4 chosen: {decision['chosen']}  threshold={decision['threshold']:.3f}  "
              f"CV F1 (cross-fitted thr)={decision['cv_f1_tuned_seed42']:.4f}")
    if 5 in a.stages:
        summary = S5.run(transform_state)
        C.log(f"stage 5 final test metrics: {summary['final_test_metrics']}")
    if {0, 1, 2} <= set(a.stages) or (R / "stage2_transformation.csv").exists():
        print(improvement_table().to_string(index=False))


if __name__ == "__main__":
    main()
