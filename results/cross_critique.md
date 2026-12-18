# Claude and Gemini review each other's pipelines

**Both submitted classifiers and test scores are unchanged.** We [tested Claude’s cutoff suggestion](#threshold-experiment-on-geminis-training-games) after the presentation. Mean validation F1 rounded to 0.7831 with either cutoff strategy. Gemini challenged whether tuning helped Claude’s model. We checked that claim with paired bootstrap results.

We gave each pipeline assistant the other pipeline's original report in a fresh session and asked for weaknesses, proposed improvements and conclusions it would question. The prompts requested estimates, so we distinguish those forecasts from measured changes. We used the pipeline models here. The [direct prediction experiment](pipeline_vs_direct_llm.csv) used different chat models.

| Direction | Critic | Report given | Prompt and full response |
|---|---|---|---|
| Claude → Gemini | Claude Opus 5.5 (High), claude.ai incognito, web search off | [Gemini report](gemini/REPORT.md) | [`prompts/07_cross_critique/claude/01_critique_of_gemini.md`](../prompts/07_cross_critique/claude/01_critique_of_gemini.md) |
| Gemini → Claude | Gemini 3 Flash Preview, Gemini CLI v0.73.0, fresh session, instructed to use only the report without browsing or executing code | [Claude report](claude/REPORT.md) | [`prompts/07_cross_critique/gemini/01_critique_of_claude.md`](../prompts/07_cross_critique/gemini/01_critique_of_claude.md) |

Different teammates ran the two reviews. Claude received the report as an attachment. Gemini received it through the CLI’s `@` file reference, with an extra instruction to avoid browsing, executing code or opening other files.

✅ marks a finding we confirmed, 🔁 a point already documented and ❌ a claim the evidence contradicts or cannot support.

## 1. Claude critiques the Gemini pipeline

### Main problems

| # | Claude's point | Verdict | Evidence |
|---|---|---|---|
| 1 | Review and player counts may act as proxies for ownership. Gemini did not test removing them. | ✅ for Gemini's report · 🔁 handled by the team | Gemini's report only lists it as a limitation (`results/gemini/REPORT.md`, line 117). We have no equivalent Gemini run. In the Claude pipeline, without popularity features F1 falls to about 0.67 (`results/claude/REPORT.md` §5). The team kept these features on purpose (§5.3). |
| 2 | Reporting test F1 during development means the team selected models on test scores. | ❌ mostly | Stage 5 does score the test set (`src/steam_success/gemini/stage5_modeling.py`, line 220) and Stage 6 repeats it, but the model was "selected exclusively via mean CV F1" (§4.2). Repeated scoring creates a risk of adapting to the test set. The [selection code](../src/steam_success/gemini/stage5_modeling.py#L180) chooses the winner before the final test prediction. |
| 3 | Reporting only changes from baseline obscures small losses. | ✅ | [Test F1](gemini/final_results.csv) peaked at 0.7820 after transformation, fell to 0.7763 after selection and recovered to 0.7802 after tuning. The report gives no paired intervals for these differences. Fold variation alone cannot tell us which differences are reliable. |
| 4a | Scaling and log copies add nothing for histogram gradient boosting (HGB). | ✅ for scaling only | All ten HGB configurations had identical scores on each fold with and without scaled copies in the [CV results](gemini/stage5_modeling.json). Both runs retained log features, so this comparison cannot isolate their effect. |
| 4b | Permutation importance spreads importance across near-duplicate features, so selection can drop every copy of a useful feature. This could explain the Stage 4 drop. | ✅ duplicates confirmed, cause uncertain | The scaled copies were removed before permutation (`stage4_feature_selection.py`, line 76), but raw and `log_` pairs stayed. Both copies of four features were dropped, including average and median lifetime playtime (`results/gemini/stage4_selected_features.json`). We did not rerun selection to prove this is the cause. |
| 5a | The class-weight comparison is uncontrolled, because "Iteration 1" and "Iteration 2" differ in other settings too | ❌ | Both runs use learning rate 0.05, 100 iterations and 31 leaves. Only class weight differs (`stage5_modeling.json`). The broader point, that weighting is confounded with the 0.5 cutoff, is fair and the team's audit had already found weighting helped random forests (`results/gemini_audit.md`). |
| 5b | The submitted classifier used the default decision threshold (precision 0.874, recall 0.705) | ✅ new | `stage6_testing.py` line 115 and `stage5_modeling.py` line 220 use `predict()`, so the default 0.5 cutoff. The Claude pipeline tuned its cutoff on cross-validation (0.764). |

### Suggested changes

| Claude's suggestion (estimate) | Verdict | Evidence |
|---|---|---|
| Tune the threshold on out-of-fold probabilities (+0.01) | Tested after the presentation | [Mean validation F1 rose by 0.000064](#threshold-experiment-on-geminis-training-games) across five training folds. |
| Encode tags, genres and publisher track records (+0.005 to +0.02) | Partly supported | In the Claude pipeline, categorical encodings gave the largest single gain (0.7744 → 0.7865), but target encoding added nothing (0.7903 → 0.7897) (`results/claude/stage2_transformation.csv`). |
| Expand the search because the winner allegedly trained without early stopping | ❌ | The Gemini code retains scikit-learn’s default, which enables early stopping for datasets this size. The 200-iteration settings did not beat the winner in CV (0.7823 vs 0.7831, `stage5_modeling.json`). The test gap alone cannot establish under-training. |

### Conclusions it would not trust

| Claude's point | Verdict | Evidence |
|---|---|---|
| Only review and date features could explain the Stage 3 gain. | ❌ | [Gemini also encoded categories](../src/steam_success/gemini/stage3_transformation.py#L51). In [Claude’s staged tests](claude/stage2_transformation.csv), adding review summaries moved F1 from 0.7757 to 0.7755 and categorical encoding moved it from 0.7744 to 0.7865. Gemini combined those steps, so its results cannot tell us how much each contributed. |
| Cleaning "necessary for data integrity" is unsupported, and a stage may have dropped test rows | 🔁 / ❌ | The audit already found the real input counts were 23, 24 and 37, not 40, 40 and 48 (`results/gemini_audit.md`). The final model is scored on all 16,259 test games, checked against `test_appids.csv` (`stage5_modeling.py`, line 29). |
| "Hyperparameter Stability" is not shown | ✅ new | The winner's fold spread (std 0.0067) is larger than the runner-up's (0.0039, lr 0.1, 200 iterations), so "performed consistently" is not supported (`stage5_modeling.json`). |
| "Balanced weighting hurts F1" | 🔁 | True for every HGB run (0.73–0.75 vs 0.78), but the best random forests used balanced weighting, as the team's audit found. |
| HGB beats RF by too small a margin | ✅ narrow lead | [CV means](gemini/stage5_model_comparison.csv) were 0.7831 and 0.7806. We chose the higher mean without claiming a reliable advantage. |
| Intervention #1 is mislabeled as target leakage, and the ≥50,000 bound is not stated | ✅ wording · 🔁 | Learning a category vocabulary from test data is train/test contamination, not target leakage. The shared code defines success as an owner range whose lower end is at least 50,000 (`src/steam_success/config.py`, line 33), but the Gemini report doesn't say so. |
| The `response_*.md` files are "generated summaries", and SHA-256 hashes only show the transcripts weren't changed | 🔁 already labelled | Gemini's report says so itself (line 159). `prompts/02_data_preparation/feature_selection/gemini/response_stage4.md` is titled "Simulated Gemini Response Summary (Generated)". The real exchanges are the CLI transcripts in `prompts/gemini/transcripts/`. |

### Threshold experiment on Gemini’s training games

**Tuning the cutoff left mean validation F1 at 0.7831 to four decimals.** In this follow-up after the presentation, the lower cutoffs caught 242 more successful games and produced 377 more false alarms. The submitted classifier kept its 0.5 cutoff. Its [test F1 of 0.7802](gemini/stage6_final_evaluation.json) is unchanged.

[Claude Opus 5.5 suggested](../prompts/07_cross_critique/claude/01_critique_of_gemini.md#L74-L77) choosing the cutoff that maximizes F1 on predictions for games held out during training. It estimated a gain of 0.01. Since we already knew the test score, we evaluated the suggestion entirely within the 65,033 training games. We excluded all [16,259 test IDs](../data/splits/test_appids.csv) before fitting or scoring.

1. We used the [Gemini-assisted Stage 5 configuration](gemini/stage5_modeling.json) for every fit. The histogram-based gradient boosting classifier used all features, a learning rate of 0.05, up to 100 iterations, up to 63 leaves per tree and no class weighting.
2. We reused the five stratified Stage 5 folds. For each outer fold, we set aside one fifth of the games for scoring. On the remaining four fifths, we ran another five-fold split to give every game a probability from a model trained without it. We picked the lowest cutoff that maximized F1 across those inner predictions.
3. We refit the classifier on all four fifths and applied both cutoffs to the **same probabilities** on the untouched outer fold. Both split levels used seed 42. Each fit learned missing-value fills, outlier limits, scaling and category encodings from its own training rows.

| Outer fold | Games | Chosen cutoff | F1 at 0.5 | F1 at chosen cutoff | Change |
|---|---:|---:|---:|---:|---:|
| 1 | 13,007 | 0.436671 | 0.789939 | 0.784892 | −0.005048 |
| 2 | 13,007 | 0.404141 | 0.775959 | 0.777208 | +0.001248 |
| 3 | 13,007 | 0.429057 | 0.786130 | 0.784735 | −0.001395 |
| 4 | 13,006 | 0.384193 | 0.774194 | 0.776745 | +0.002552 |
| 5 | 13,006 | 0.480361 | 0.789165 | 0.792129 | +0.002964 |
| **Mean** | | | **0.783078** | **0.783142** | **+0.000064** |

We used mean fold F1 because [Stage 5](../src/steam_success/gemini/stage5_modeling.py#L145-L181) ranked models that way. The five default scores reproduce the saved fold scores to six decimals. Changes use unrounded scores.

Combining the predictions first and computing F1 once gives a slightly different result. Of 9,777 successful games, the default caught 7,014 with 1,122 false alarms (pooled F1 **0.783118**). Tuning caught 7,256 with 1,499 false alarms (pooled F1 **0.783078**). The tiny difference changes sign between the two summaries. Neither supports the estimated 0.01 gain. Stage 5 had already used these training games to choose the classifier, so this comparison isolates the cutoff decision for that configuration. It cannot establish an overall benefit from using two assistants.

Run the [experiment script](../scripts/gemini_threshold.py) from the repository root with dependencies installed and both [raw CSVs](../data/README.md) in place.

```bash
uv run --offline python scripts/gemini_threshold.py
```

The script fits 30 models, prints the fold scores and pooled counts, and writes no results files. If inputs are missing, it prints download or restore instructions and exits without fetching anything.

### What we decided

We kept the Stage 5 classifier and the default cutoff because tuning yielded no meaningful F1 gain. We also checked the [prompt index](../prompts/README.md), which links separately to Gemini’s written recommendations and original conversation logs. We use the transcripts as evidence of what Gemini said.

## 2. Gemini critiques the Claude pipeline

### Four concerns

| Gemini's claim | Verdict | What we checked |
|---|---|---|
| The model reverse-engineers SteamSpy. | 🔁 shared source, ❌ mechanism unproven | Removing review volume reduced [test F1](claude/stage5_supplementary_variants.csv) from 0.7940 to 0.7459. Removing more popularity features reduced it to 0.6732. The model relies on popularity, but [our source checks](claude/owner_provenance_checks.md) could not establish which inputs SteamSpy uses. |
| Below-chance results after shuffling labels invalidate the pipeline. | 🔁 anomaly, ❌ diagnosis | [All six runs](claude/stage5_shuffled_labels_seeds.csv) scored below 0.5 AUC, averaging 0.4503. [Without target encoding](claude/stage5_shuffled_labels_diagnosis.csv), two of three tuned runs still scored below 0.5 (mean 0.4701). Default HGB runs ranged from 0.4547 to 0.5841 across both encoding settings. The cause remains open. These tests establish neither a specific leak nor that the pipeline is free of bias. |
| Cleaning and tuning added little, so preparation was cosmetic. | 🔁 small changes, ❌ broader claim | [Cleaning](claude/final_results.csv) cost 0.0010 F1 and tuning added 0.0025. Transformation put F1 0.0242 above baseline. By the end of feature selection, before tuning, the model had already gained 0.0260 over baseline. |
| The 100-review cap distorted reconstructed totals and caused misses on low-engagement games. | ❌ wrong source | [Cleaning](../src/steam_success/prep.py#L141) rebuilds missing totals from Kaggle positive and negative counts. The [reverse repair](../src/steam_success/claude/stage1_cleaning.py#L46) also uses Kaggle. Zenodo summaries enter [later](../src/steam_success/claude/stage2_transformation.py#L67). The model missed 271 of 297 successful games with fewer than 50 reviews, but the cap does not explain that through the proposed mechanism. |

### Three proposed changes

Gemini supplied all three F1 estimates. We did not run these experiments or count the estimates as improvements.

| Proposal | Estimated gain | Decision |
|---|---:|---|
| Compare each game's owners per review with its genre median | +0.010 | Reject as written. The game's own ratio requires the owner estimate used to define success. Computing the genre median on training folds would still leave that leak in the individual ratio. |
| Add discount depth and time since the last sale | +0.008 | [The 60 selected features](claude/stage3_selected_A_all.csv) already include price and discount. Discount ranked 37th. The [game snapshot](../data/README.md) provides no sale history to compute the second feature. |
| Weight recent games more heavily or tune the cutoff on a later period | +0.005 | Worth testing for a future cohort. The [miss rate among successful games](claude/stage5_error_breakdown.csv) was 7.1% through 2014 and 37.5% for 2024 releases. Age at the snapshot also differs, so this gap alone cannot tell us whether weighting helps. We kept the shared split for comparison. |

### Three conclusions Gemini questioned

1. **Does the model generalize?** Cross-validation F1 of 0.7946 and test F1 of 0.7940 agree for games from this snapshot. Both sets share the same source and labeling process. We cannot infer performance on later releases.
2. **Did the final model beat the baseline by luck?** We compared predictions on the same games in [2,000 paired bootstrap samples](../src/steam_success/claude/stage5_testing.py#L79). The [95% interval](claude/stage5_bootstrap_deltas.csv) for final minus baseline was **+0.0188 to +0.0382**. For tuning alone it was **−0.0050 to +0.0098**. The overall gain is supported, while tuning's contribution is uncertain. The team also [rechecked leading settings on a second fold split](claude/stage4_final_model.json). Neither check measures variation across random search seeds.
3. **Can we predict success before release?** We agree with Gemini's caution. Removing popularity features cost 0.1208 F1. Even that reduced model uses information gathered after launch, so 0.6732 is not a pre-release score.

### What we decided

We kept the existing classifier and describe its task as identifying games that had reached 50,000 estimated owners at the snapshot date. Gemini's most useful challenge was to separate the evidence for the full pipeline from the evidence for tuning. Its proposed ownership ratio also illustrates why we check whether a feature would be available when making a prediction.

## 3. Comparing the two critiques

Claude identified more issues we could check directly. Across ten HGB settings, dropping scaled copies left every fold score unchanged. The code also confirmed that Gemini used the default cutoff. Gemini mainly revisited limitations already discussed in Claude’s report, including reliance on popularity and the unexplained shuffled-label result.

The reports gave the reviewers different starting points. Claude’s report already included uncertainty intervals and tests that removed popularity features. Gemini’s omitted both. That difference limits what the [initial review counts](llm_comparison.md#5-cross-critique) tell us about the assistants themselves.

Both reviewers made claims we could check against the code. Claude overlooked category encoding in Gemini’s transformation step. Gemini confused the source of the review counts. Checking those claims improved our explanation without changing either model’s predictions.
