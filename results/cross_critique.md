# Cross-critique: each LLM checks the other's pipeline

The course asks us to report whether working with two LLMs helped, for example by asking one to critique the other's output. We gave each LLM the other pipeline's original report in a fresh chat with no memory, and asked it to critique it as a skeptical reviewer. The critic saw only the original report, not `gemini_audit.md` or `llm_comparison.md`, so anything it found, it found without our help. We then checked every point against the repository.

Each critic is the same model that built the other pipeline: Claude Opus 5.5 (Claude Code) and Gemini 3 Flash Preview (Gemini CLI). The models are not equally strong, so the comparison shows the two assistants as we used them, not two equal models. The chat models from the direct prediction and awareness check (Sonnet 5.5 and Gemini 4 Neon) are not used here.

| Direction | Critic | Report given | Prompt and full response |
|---|---|---|---|
| Claude → Gemini | Claude Opus 5.5 (High), claude.ai incognito, web search off | `results/gemini/REPORT.md` | [`prompts/07_cross_critique/claude/01_critique_of_gemini.md`](../prompts/07_cross_critique/claude/01_critique_of_gemini.md) |
| Gemini → Claude | Gemini 3 Flash Preview, Gemini CLI v0.73.0, fresh session, told not to browse, run code or open other files | `results/claude/REPORT.md` | [`prompts/07_cross_critique/gemini/01_critique_of_claude.md`](../prompts/07_cross_critique/gemini/01_critique_of_claude.md) |

The two runs were not set up identically. The Gemini run was done by a different team member in Gemini CLI, which has file and web access, so its prompt adds one line telling it not to browse, run code or open other files, and the report was passed with the CLI's `@` file reference. The rest of the prompt is the same.

Verdicts: ✅ valid and new · 🔁 valid, but the team had already found or handled it · ❌ wrong or overstated.

## 1. Claude critiques the Gemini pipeline

### Main problems

| # | Claude's point | Verdict | Evidence |
|---|---|---|---|
| 1 | Review and player counts are close to the label's own inputs (proxy leakage); no ablation shows how much of 0.78 survives without them | ✅ for Gemini's report · 🔁 handled by the team | Gemini's report only lists it as a limitation (`results/gemini/REPORT.md`, line 117). The Claude pipeline measured it: without popularity features F1 falls to about 0.67 (`results/claude/REPORT.md` §5). The team kept these features on purpose (§5.3). |
| 2 | The test set was used as a development set: test F1 is listed under Stage 5, and §6 compares tuned and default models on test | ❌ mostly | Stage 5 does score the test set (`src/steam_success/gemini/stage5_modeling.py`, line 220) and Stage 6 repeats it, but the model was "selected exclusively via mean CV F1" (§4.2). The course requires a test F1 after every step, and §6 only reports the gap. We found no choice that was made on test scores. |
| 3 | No uncertainty is reported, so most deltas are noise; measuring every stage against the baseline hides that Stages 4 and 5 are worse than Stage 3 | ✅ | The −0.0005 and +0.0009 changes carry no information. The fold spread exists in `results/gemini/stage5_model_comparison.csv` (std ≈ 0.004–0.008) but the report doesn't show it. Claude's ±0.017 is a little wide: the Claude pipeline's bootstrap interval is about ±0.013 (`results/claude/final_results.csv`). The regression point is fair, although the "New F1" column does show it. |
| 4a | Log and scaled copies add nothing for HGB, which bins each feature by quantiles | ✅ | Gemini's own numbers confirm it: dropping the scaled copies (`mm_`, `z_`, `dec_`) gives exactly the same CV F1 for all 10 HGB settings (`results/gemini/stage5_modeling.json`, "full" vs "non_redundant"). The Claude pipeline found the same for log and scaling: 0.7755 → 0.7744 (`results/claude/stage2_transformation.csv`). |
| 4b | Permutation importance spreads importance across near-duplicate features, so selection can drop every copy of a useful feature; this explains the Stage 4 drop | ✅ new, plausible | The scaled copies were removed before permutation (`stage4_feature_selection.py`, line 76), but raw and `log_` pairs stayed. Both copies of four features were dropped, including both playtime fields (`results/gemini/stage4_selected_features.json`). We did not rerun selection to prove this is the cause. |
| 5a | The class-weight comparison is uncontrolled, because "Iteration 1" and "Iteration 2" differ in other settings too | ❌ | They don't: both runs are learning rate 0.05, 100 iterations, 31 leaves, and differ only in class weight (`stage5_modeling.json`). The broader point, that weighting is confounded with the 0.5 cutoff, is fair and the team's audit had already found weighting helped random forests (`results/gemini_audit.md`). |
| 5b | The decision threshold was never tuned (precision 0.874, recall 0.705) | ✅ new | `stage6_testing.py` line 114 and `stage5_modeling.py` line 220 use `predict()`, so the default 0.5 cutoff. The Claude pipeline tuned its cutoff on cross-validation (0.764). |

### Suggested changes

| Claude's suggestion (estimate) | Verdict | Evidence |
|---|---|---|
| Tune the threshold on out-of-fold probabilities (+0.01) | Not tested | In the Claude pipeline, tuning including the cutoff added only +0.0025 F1 (`results/claude/REPORT.md`), so +0.01 looks optimistic. |
| Recover the high-cardinality columns: multi-hot tags and genres, publisher track record, target encoding (+0.005 to +0.02) | Partly supported | In the Claude pipeline, categorical encodings gave the largest single gain (0.7744 → 0.7865), but target encoding added nothing (0.7903 → 0.7897) (`results/claude/stage2_transformation.csv`). |
| Larger tuning search; the winner (lr 0.05, 100 iterations, "no early stopping") is under-trained | ❌ | Early stopping is not turned off: scikit-learn's default switches it on for datasets this size, and the Gemini code doesn't change it. The 200-iteration settings did not beat the winner in CV (0.7823 vs 0.7831, `stage5_modeling.json`). The defaults' test edge (0.7820 vs 0.7802) is within noise. |

### Conclusions it would not trust

| Claude's point | Verdict | Evidence |
|---|---|---|
| The Stage 3 gain comes from the review and date features | ❌ | Gemini's Stage 3 also adds categorical encodings (`stage3_transformation.py`, line 50). In the Claude pipeline, adding the review join went 0.7757 → 0.7755, and the real jump came from the encodings (0.7744 → 0.7865). |
| Cleaning "necessary for data integrity" is unsupported, and a stage may have dropped test rows | 🔁 / ❌ | The audit already found the real input counts were 23, 24 and 37, not 40, 40 and 48 (`results/gemini_audit.md`). The final model is scored on all 16,259 test games, checked against `test_appids.csv` (`stage5_modeling.py`, line 29). |
| "Hyperparameter Stability" is not shown | ✅ new | The winner's fold spread (std 0.0067) is larger than the runner-up's (0.0039, lr 0.1, 200 iterations), so "performed consistently" is not supported (`stage5_modeling.json`). |
| "Balanced weighting hurts F1" | 🔁 | True for every HGB run (0.73–0.75 vs 0.78), but the best random forests used balanced weighting, as the team's audit found. |
| HGB beats RF by too small a margin | ✅ | 0.7831 vs 0.7806 in CV, smaller than one fold standard deviation. |
| Intervention #1 is mislabeled as target leakage, and the ≥50,000 bound is not stated | ✅ wording · 🔁 | Learning a category vocabulary from test data is train/test contamination, not target leakage. The bound is defined in the shared code: success means the lower end of the owner range is at least 50,000 (`src/steam_success/config.py`, line 33), but the Gemini report doesn't say so. |
| The `response_*.md` files are "generated summaries", and SHA-256 hashes only show the transcripts weren't changed | ✅ new, most important | Gemini's report says so itself (line 159). `prompts/02_data_preparation/feature_selection/gemini/response_stage4.md` is titled "Simulated Gemini Response Summary (Generated)". The real exchanges are the CLI transcripts in `prompts/gemini/transcripts/`. |

**Summary:** 8 valid points the team had not raised (no intervals, scaled copies add nothing, permutation importance with duplicates, untuned threshold, "stability" not shown, HGB margin within noise, leakage wording, simulated response files), 4 the team had already found or answered (proxy leakage, cleaning and feature counts, class weights, label bound), and 5 wrong or overstated (test set as development set, uncontrolled class-weight comparison, under-trained winner, source of the transformation gain, dropped test rows).

### Our change and why (human judgment)

- **Proxy leakage:** no change. The team already measured it in the Claude pipeline and kept the features on purpose; this is a scope decision, not a bug.
- **Transformation explanation:** we used the Claude pipeline's step-by-step results to settle Claude's guess. One pipeline's numbers corrected a claim made about the other.
- **Simulated response files:** reported to the team. They should be removed or clearly labelled as not real LLM output.
- **Threshold:** not tested. Tuning it properly means choosing the cutoff on cross-validation, not the test set, which needs a rerun of Gemini's modeling stage. In the Claude pipeline, tuning (including its cutoff) added only +0.0025 F1, within noise, so we expect a small gain at most.

### Did it help?

Yes, but by improving how we understand the Gemini pipeline, not its score. We changed no model, so this critique has no F1 effect. It did three useful things:

- It found issues the team had not raised, most importantly that the `response_*.md` files in the Gemini prompt folder are generated summaries, not real LLM output. It also explained the Stage 4 drop better than Gemini's own report.
- Some of its points could be checked with Gemini's own results files (the scaled copies, the "stability" claim), which the report never looked at.
- It made a wrong guess (that the transformation gain came from review data), and the Claude pipeline's step-by-step results corrected it. The comparison worked in both directions: each pipeline's evidence checked the other.

It also made 5 claims that were wrong or overstated, which shows that a critique from an LLM needs checking just like its other output.

## 2. Gemini critiques the Claude pipeline

### Main problems

| # | Gemini's point | Verdict | Evidence |
|---|---|---|---|
| 1 | The model is a "SteamSpy emulator": review counts, peak CCU and playtime come from the same snapshot as the label, so 0.794 measures data consistency, not predictive power | 🔁 | It quotes the Claude report's own warning (§5.4). The report already measured this (without popularity features F1 is 0.673, §5.2) and states how to read the result (§5.3). The team kept these features on purpose. |
| 2 | The shuffled-label check gives test AUC 0.45, which points to a "negative leak" or a target-encoding problem and "invalidates the reliability of the entire pipeline" | ❌ overstated | The report flags this as an open question (§6.7). It already rules out target encoding as the cause (the tendency stays without it, mean 0.47), and default HGB scatters on both sides of 0.5 (0.45–0.58). Leakage would push AUC above 0.5, not below. It is a loose end, not evidence the pipeline is broken. |
| 3 | Cleaning and tuning gains are within noise, the +0.002 tuning gain "is treated as a victory", and the preparation stages are "largely cosmetic" | ❌ | The report itself says cleaning and tuning are within noise (§1, §7) and never claims them as a gain. Preparation is not cosmetic: the transformation step adds +0.024 F1, and the total gain over the baseline is +0.029 with a paired 95% interval of +0.019 to +0.038 (§1). |
| 4 | Review counts are rebuilt from the Zenodo sample, which keeps at most 100 reviews per game; this explains the misses on low-engagement games | ❌ | The review counts come from the Kaggle/SteamSpy table. "Rebuild" in §3 means rebuilding `num_reviews_total` from positive and negative counts. The report says the 100-review cap makes `rv_count` a sample size, not a popularity measure (§3). Its error analysis gives a different reason for the misses: bundles, giveaways and free downloads create owners without reviews (§5.4). |

### Suggested changes

| Gemini's suggestion (estimate) | Verdict | Evidence |
|---|---|---|
| Normalize reviews by each genre's median owners-per-review ratio (+0.010) | Not tested | The ratio uses the owner estimates, so it is a target encoding and has to be fitted out-of-fold. The developer/publisher target encoding added only +0.003 CV F1 (`results/claude/stage2_transformation.csv`, 2e → 2f), so +0.010 looks optimistic. |
| Add discount and sale features (+0.008) | ❌ | `discount` is already a feature, kept in the final set with almost no importance (`results/claude/stage3_selected_A_all.csv`, rank 37). A one-day snapshot has no sale history. |
| Time-based CV or weighting recent games more (+0.005) | Not tested | The report does show more misses on 2019–2024 games (§5.4), but the test set is a random split, so it is unclear this would raise test F1. |

### Conclusions it would not trust

| Gemini's point | Verdict | Evidence |
|---|---|---|
| The CV-to-test match (0.795 vs 0.794) is not proof of real-world prediction | 🔁 | Fair, and the report makes the same distinction: the match shows no overfitting to the folds, and §5.3 says A's F1 is not a measure of predicting success from game design. |
| The final model is not better than the baseline; its gains are "a lucky random search seed" | ❌ | The gain over the baseline (+0.029, interval +0.019 to +0.038) comes mainly from transformation, not the search. Stage 4 re-validated the leading settings on a fresh CV split precisely to guard against a lucky pick (§4). |
| The model is a "snapshot summarizer"; without popularity, F1 drops by about 0.12 | 🔁 | Correct number, but it is the report's own finding (§5.2) and its own recommendation (§7). |

**Summary:** no valid points the team had not already raised, 3 that repeat the Claude report's own disclosures (proxy dependence, CV-to-test match, F1 without popularity), and 5 wrong or overstated (shuffled-label result as pipeline failure, cosmetic preparation, review counts from the 100-review sample, lucky final model, discount features). The 2 other suggestions are plausible but untested.

### Our change and why (human judgment)

- **No change.** Every point Gemini raised was either already disclosed in the Claude report or contradicted by it.
- **Shuffled-label result:** stays an open question, as the report says. Gemini's target-encoding explanation was already ruled out.

### Did it help?

Not much, for the Claude pipeline. Gemini mostly repeated the limitations the Claude report already discloses, and presented them as discoveries. Its new claims did not hold up when checked against the report it was given: it misread where the review counts come from and said a gain with a confidence interval above zero was cosmetic.

## 3. Comparing the two critiques

| | Claude (Opus 5.5) on Gemini's pipeline | Gemini (3 Flash Preview) on Claude's pipeline |
|---|---|---|
| Valid points the team had not raised | 8 | 0 |
| Already found or disclosed | 4 | 3 |
| Wrong or overstated | 5 | 5 |

The two directions are not a fair contest. Opus 5.5 is a stronger model than Gemini 3 Flash Preview. The Gemini report also left more to find: it reports no intervals and no ablations, while the Claude report already discloses its main weaknesses (§5, §6.7, §7). What both critiques show is that an LLM critique has to be checked: each made 5 claims that were wrong or overstated, often stated with confidence.

Working with two LLMs helped in one direction. The Claude critique found real problems in the Gemini pipeline, including the simulated response files, and the Claude pipeline's own measurements settled one of its wrong guesses. The Gemini critique added nothing we had not already found.
