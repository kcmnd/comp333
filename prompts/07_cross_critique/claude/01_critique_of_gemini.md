# Cross-critique · Claude critiques the Gemini pipeline

- **Date:** December 15, 2026
- **Team member:** Nicolas Sorescu
- **Model / interface:** Claude Sonnet 5.5, effort High, claude.ai web app in an incognito chat (no memory, no project files, no web search)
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

## 1. Main problems

**1. The model probably predicts success from its consequences.**
> "Features derived from review counts or CCU at the time of the March 2025 scrape may contain information not available at the game's actual release date"

This is filed as a limitation, but it could invalidate the whole task. Review counts, concurrent players and playtime are results of having owners, and owner estimates are often inferred from such signals. This is target-proxy leakage, not just a timing issue, and a random split cannot detect it. The report gives no feature list, no ablation and no importance ranking, so there is no way to know how much of 0.78 is proxy.

**2. The test set was used as a development set.**
> "each validated using a fixed test split" / "This stage achieved the highest test F1 (0.7820)" / "Reproduced an F1 of 0.7802"

Test F1 was inspected after each stage, so Stage 6 is a rerun, not an unseen evaluation. Picking the final model by CV helps, but the pipeline it came from was built while watching test scores.

**3. Most reported differences are indistinguishable from noise.**
> "Improved F1 to 0.7651" / "**0.7831** (Best Overall)"

From your confusion matrix, the standard error of test F1 is about 0.007, or roughly ±0.014 at 95%. Paired comparisons are tighter, but none were run. The changes of -0.0005 and +0.0009 show nothing. HGB beats Random Forest by 0.0025 in CV with no fold variance reported.

**4. The feature engineering story is unsupported.**
> "the specific engineered features provided varied representations of skewed data"

Trees gain essentially nothing from log or scaled copies of a column. The Stage 3 gain more likely comes from the new review aggregates or date features, which points back to problem 1. Likewise, the Stage 4 drop doesn't show "collective signal": it is small, and permutation importance understates correlated features, which 188 columns of transformed duplicates will have in abundance.

**5. The decision threshold was apparently never tuned, and the class-weight finding is misread.**
> "`class_weight='balanced'` consistently resulted in **lower** F1 scores"

Balancing shifts the effective threshold. Comparing at a fixed cutoff only shows that this particular shift overshot. With precision at 0.874 and recall at 0.705, a lower threshold is the obvious thing to try. "Iteration 1 vs 2" may also differ in other hyperparameters.

## 2. Changes most likely to raise test F1

The gains are my judgment, not measurements, and they aren't additive. Choose everything by CV on training data only.

| Change | Estimated gain |
|---|---|
| Tune the threshold on out-of-fold probabilities (likely around 0.35–0.45) | +0.01 to +0.02 |
| Add the information lost to the 255-level filter: multi-hot tags and genres, plus developer and publisher track record from earlier releases only | +0.005 to +0.02 |
| Search far more than 10 configurations, including more iterations, regularization and early-stopping settings | +0.000 to +0.01 |

Removing proxy features would probably *lower* F1, possibly by 0.2 or more. Do it anyway if the goal is pre-release prediction.

## 3. Conclusions I would not trust

- **0.7802 as predictive performance.** It may describe how well current popularity signals recover current owner estimates. The metrics are arithmetically consistent with the confusion matrix, but that says nothing about validity.
- **HGB as the best model.** The margin is tiny, the search was small and the features are suspect.
- **"Balanced" weighting hurts.** It is confounded with the threshold.
- **The Stage 1 account.** It says features were dropped, yet the count stays 40 → 40. "Necessary for data integrity" is asserted, not shown.
- **The population evaluated.** An 80/20 split with 16,259 test games implies about 81k games, not 95k. The roughly 14k missing need explaining, as does the mapping of owner ranges to the 50,000 cutoff.
- **The LLM-process narrative.** The report says the `response_*.md` files are "**generated summaries** synthesized to illustrate" decision-making. They are not evidence of what Gemini said. Check every intervention claim against the raw transcripts; matching SHA-256 hashes only show that the copies are identical.

**First experiment to run:** remove every post-release feature, rerun CV, and report the mean and spread next to the current result. That tells you whether there is a real predictive model here.
