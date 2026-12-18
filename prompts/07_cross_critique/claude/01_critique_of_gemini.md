# Cross-critique · Claude critiques the Gemini pipeline

- **Date:** December 17, 2026
- **Team member:** Nicolas Sorescu
- **Model / interface:** Claude Opus 5.5 (the model that built the Claude pipeline), effort High, claude.ai web app in an incognito chat (no memory, no project files, web search off)
- **Input:** the prompt below, plus the full text of `results/gemini/REPORT.md` (160 lines) pasted as an attachment. The critic did **not** see `results/gemini_audit.md` or `results/llm_comparison.md`, so every issue it raised was found without the team's own findings.

## Prompt
```
Here is a report from a data science pipeline built by another AI assistant.
Task: binary classification of Steam games (successful = ≥50,000 estimated owners),
metric = binary F1 on the successful class, fixed held-out test set of 16,259 games.

Critique it as a skeptical reviewer:
1. List the 3–5 most important problems (leakage, flawed validation, wrong claims,
   weak choices). For each, quote the part of the report it refers to.
2. List up to 3 concrete changes that would most likely improve test F1, and estimate by how much.
3. Say which of its conclusions you would NOT trust, and why.
Be specific. Don't praise.

REPORT:
[full text of results/gemini/REPORT.md]
```

## Response
Copied unedited with the chat's copy button. The chat's thinking summary is not included.

# Skeptical review: Steam success pipeline (Gemini)

## 1. Most important problems

**1. The label is probably predicted from proxies of itself, not just from "temporal" leakage.**
> "Features derived from review counts or CCU at the time of the March 2025 scrape may contain information not available at the game's actual release date, potentially inflating predictive performance."

The report calls this a limitation. It is more serious than that. Steam owner ranges are commonly estimated from review counts (SteamSpy- or Boxleiter-style methods). Several features are measured at the same snapshot as the label:

- `positive`, `negative`, `num_reviews_total`, `recommendations`
- `peak_ccu` and playtime fields
- the per-game aggregates from the Zenodo `reviews.csv`

These are close to the label's own inputs, not causes of success. The biggest gain in the table comes at Stage 3, which is exactly where "review aggregation" was added. There is no ablation showing how much of the 0.78 survives without these features. Until that exists, the task is mostly "reconstruct SteamSpy's estimate," not "predict success."

**2. The test set was used as a development set.**
> "each validated using a fixed test split" / "This stage achieved the highest test F1 (0.7820)"

Stages 0–4 were each scored on the test set, and later decisions built on those scores. The table also lists a test F1 of 0.7802 under Stage 5, before Stage 6 supposedly ran the "final" test. Section 6 then compares tuned and default models on test. So the "fixed held-out test set" is not held out. The careful CV in Intervention #5 cannot fix this, because feature-engineering choices were already made while looking at test scores.

**3. No uncertainty is reported, and most deltas are noise.**
> "Stage 1: Cleaning … -0.0005" / "Stage 2: Outliers … +0.0009" / "HGB (Full Features): 0.7831 … Random Forest (Non-Redundant): 0.7806"

With about 2,444 positives, the standard error of test F1 is roughly ±0.009, so a 95% interval is about ±0.017. Paired bootstrap differences would be tighter, but likely still larger than 0.001–0.002. That means Stages 1, 2, 4 and 5 cannot be distinguished from each other or from Stage 3. The CV comparison reports means only, with no fold standard deviation, so "Best Overall" is unsupported.

The table also measures every stage against the baseline. This hides that Stages 4 and 5 are regressions relative to Stage 3.

**4. The feature engineering and selection mechanics don't fit the model.**
> "log transforms, and multiple scalings" / "While tree-based models are often transformation-invariant, the specific engineered features provided varied representations of skewed data."

HGB bins each feature by quantiles. A log transform, standard scaling or min-max scaling of the same column produces essentially the same bins, so the model gains nothing from them. Most of the jump from 40 to 188 features is therefore redundant copies of the same information. Any Stage 3 gain must come from the date-derived and review features.

These copies then break Stage 4. Permutation importance with near-duplicate features spreads importance across the copies: when one copy is permuted, the model falls back on another. Each copy then looks unimportant, and selection can drop every copy of a useful feature. That explains the Stage 4 drop more simply than the report's explanation:
> "indicates that some engineered features provided collective signal despite redundancy"

**5. The class-weight conclusion confuses weighting with the decision threshold, and the threshold is never tuned.**
> "Experiments with `class_weight='balanced'` consistently resulted in **lower** F1 … dropped from **0.7803** (Iteration 1) to **0.7324** (Iteration 2)"

"Iteration 1" and "Iteration 2" are different random-search draws, so other hyperparameters changed too. This is not a controlled comparison.

More importantly, balanced weighting mainly shifts predicted probabilities. Evaluated at a fixed 0.5 cutoff, it overshoots toward recall. The final model shows the opposite imbalance: precision 0.874, recall 0.705. That pattern points to a threshold set too high for F1, and the pipeline never tunes it.

## 2. Changes most likely to improve test F1

These estimates assume the current feature set. If the proxy features from problem 1 are removed, expect a large drop first.

1. **Tune the decision threshold on out-of-fold probabilities.**
   - Choose the F1-maximizing cutoff from the 5-fold CV predictions, then apply it once to test.
   - With precision and recall this lopsided, the optimum is likely around 0.3–0.4 rather than 0.5.
   - Expected gain: **+0.01 (range +0.005 to +0.02)**. It is the cheapest and most reliable of the three.

2. **Recover the information thrown away by the >255-level filter (Intervention #2).**
   - Developer and publisher: out-of-fold target encoding, or better, the publisher's prior success rate computed only from games released earlier.
   - Tags, genres and categories: multi-hot encoding of the top ~200 values.
   - Language counts.
   - Alternatively, use CatBoost, which handles high-cardinality categoricals natively.
   - Expected gain: **+0.005 to +0.02**, smaller if review counts stay in, since they already absorb much of this signal.

3. **Fix the tuning.**
   - Drop the monotone duplicate features.
   - Allow up to 1,000–2,000 iterations with early stopping.
   - Search `l2_regularization` and `min_samples_leaf`.
   - Run about 100 trials instead of 10, and include the default configuration as a candidate.
   - The winner (lr 0.05, max_iter 100, no early stopping) is probably under-trained. That would explain why plain defaults scored higher on test.
   - Expected gain: **+0.003 to +0.01**.

## 3. Conclusions I would not trust

- **That 0.7802 measures ability to predict commercial success.** It mainly measures agreement with a label built from the same snapshot data (problem 1). It is also not an unbiased test estimate (problem 2).
- **That "Transformation" helped.** Log and scaling transforms are no-ops for HGB. Any gain belongs to the review and date features, and that review signal is the leakage concern.
- **The Stage 4 explanation of "collective signal."** It is better explained by how permutation importance behaves with duplicate features.
- **That cleaning was "necessary for data integrity."** No evidence is given. The report also never shows whether any stage dropped rows from the test set. If one did, the stages were not scored on the same 16,259 games.
- **"Hyperparameter Stability."** Nothing shows the tuned configuration was more stable across folds, since no fold variance is reported. The simpler reading is noise plus an under-sized search.
- **"Balanced weighting hurts F1."** The comparison is uncontrolled and evaluated at a fixed threshold.
- **The model ranking (HGB > RF > LR).** HGB and RF differ by 0.0025 in CV with no variance shown.
- **The labeling of Intervention #1 as target-leakage prevention.** Learning a category vocabulary from test data is not target leakage. The label itself is also not fully specified: the source field is binned ("20000 – 50000", "50000 – 100000"), and the report doesn't say which bound defines "≥ 50,000."
- **The provenance claims.** Hashing transcripts "after exiting Gemini CLI" only shows they haven't changed since hashing, not that they are complete or original. Files presented as Gemini responses are admitted to be "generated summaries synthesized to illustrate" decisions. They should not be cited as evidence of what the LLM actually proposed.
