"""Phase Two pipeline (Claude track).

One module per stage, each runnable on its own and all orchestrated by
``run_all``::

    uv run python -m steam_success.claude.run_all            # every stage, ~10-15 min
    uv run python -m steam_success.claude.run_all --fast     # skips the slow LR/RF refits

Stages
------
common                 paths, raw-data cache, fixed models, train-only CV, scoring log
stage0_baseline        model on the collected data before any preparation
stage1_cleaning        Phase One cleaning (reused) + Claude's fixes, measured separately
stage2_transformation  train-fitted transformation (dates, reviews join, logs, encodings, new features)
stage3_feature_selection  filter + embedded selection, k chosen by CV on the training split
stage4_modeling        model comparison, tuning, class weights, F1-optimal threshold (CV only)
stage5_testing         final test-set evaluation, bootstrap CIs, sanity / leakage checks, error analysis
direct_llm             data package + prompt + scorer for the direct LLM prediction (Section 3)

Rules followed everywhere
-------------------------
* The fixed test split (``data/splits/test_appids.csv``) and ``steam_success.evaluate.scores``
  are used for every reported number; test rows are never dropped or used for fitting.
* Every decision (which sub-step to keep, k, hyper-parameters, threshold) is made with
  5-fold CV on the training split only; the test set is only used to report.
* Nothing in the Phase One package (``steam_success.prep`` etc.) is modified; it is imported.
"""
