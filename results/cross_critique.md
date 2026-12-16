# Cross-critique: each LLM checks the other's pipeline

The course asks us to report whether working with two LLMs helped, for example by asking one to critique the other's output. We gave each LLM the other pipeline's original report in a fresh chat with no memory, and asked it to critique it as a skeptical reviewer. The critic saw only the original report, not `gemini_audit.md` or `llm_comparison.md`, so anything it found, it found without our help. We then checked every point against the repository.

The critics are the chat models the team also used for the direct predictions, not the models that built the pipelines (Claude Opus 5.5 in Claude Code and Gemini 3 Flash Preview in Gemini CLI). A different model reviewing the work is closer to an outside review.

| Direction | Critic | Report given | Prompt and full response |
|---|---|---|---|
| Claude → Gemini | Claude Sonnet 5.5 (High), incognito | `results/gemini/REPORT.md` | [`prompts/07_cross_critique/claude/01_critique_of_gemini.md`](../prompts/07_cross_critique/claude/01_critique_of_gemini.md) |
| Gemini → Claude | TODO | `results/claude/REPORT.md` | [`prompts/07_cross_critique/gemini/01_critique_of_claude.md`](../prompts/07_cross_critique/gemini/01_critique_of_claude.md) |

Verdicts: ✅ valid and new · 🔁 valid, but the team had already found or handled it · ❌ wrong or overstated.

## 1. Claude critiques the Gemini pipeline

### Main problems

| # | Claude's point | Verdict | Evidence |
|---|---|---|---|
| 1 | Review and player counts let the model predict success from its consequences (proxy leakage); no ablation shows how much | ✅ for Gemini's report · 🔁 handled by the team | Gemini's report only lists it as a limitation (`results/gemini/REPORT.md`, line 117). The Claude pipeline measured it: without popularity features F1 falls to about 0.67 (`results/claude/REPORT.md` §5). The team kept these features on purpose (§5.3). |
| 2 | The test set was used as a development set | ❌ mostly | The course requires a test F1 after every preparation step. Gemini's report says the final model was "selected exclusively via mean CV F1" (`REPORT.md` §4.2), and the winning setup (HGB with all 188 features) also had the highest CV score, 0.7831 (§4.1). The caution is fair, but we found no choice that was made on test scores. |
| 3 | Most reported differences are within noise (about ±0.014) | ✅ | The −0.0005 (cleaning) and +0.0009 (outliers) changes carry no information. Gemini's report gives no intervals. The fold spread exists in `results/gemini/stage5_model_comparison.csv` (std ≈ 0.005–0.007) but the report doesn't show it. The Claude pipeline reports bootstrap intervals (`results/claude/final_results.csv`). |
| 4a | Log and scaled copies add nothing for tree models | ✅ | Confirmed by the Claude pipeline's step-by-step results (`results/claude/stage2_transformation.csv`, HGB): adding log/scaling went 0.7755 → 0.7744. |
| 4b | The transformation gain probably comes from the review aggregates | ❌ | Same file: adding the review join went 0.7757 → 0.7755. The real jump came from the **categorical encodings**: 0.7744 → 0.7865. |
| 5a | The decision threshold was never tuned | ✅ new | `src/steam_success/gemini/stage6_testing.py` line 115 uses `model.predict()`, so the default 0.5 cutoff. The Claude pipeline tuned its cutoff on cross-validation (0.764). |
| 5b | The class-weight conclusion is misread | 🔁 | `results/gemini_audit.md` already found that balancing helped random forests in 6 of 12 matched runs. |

### Conclusions it would not trust

| Claude's point | Verdict | Evidence |
|---|---|---|
| Stage 1 says features were dropped, but the count stays 40 → 40 | 🔁 | `results/gemini_audit.md`: the real input counts were 23, 24 and 37, not 40, 40 and 48. |
| 16,259 test games implies about 81k games, not 95k | ❌ | Phase One cleaning removed games without an ownership label, leaving 81,292 (`data/README.md`). Gemini's report just doesn't say so. |
| The `response_*.md` files are "generated summaries", not evidence of what Gemini said | ✅ new, most important | Gemini's report says so itself (line 159). `prompts/02_data_preparation/feature_selection/gemini/response_stage4.md` is titled "Simulated Gemini Response Summary (Generated)". The real exchanges are the CLI transcripts in `prompts/gemini/transcripts/`. |
| HGB is the best model by too small a margin | ✅ | HGB 0.7831 vs random forest 0.7806 in CV, a gap smaller than one fold standard deviation. |

**Summary:** 4 valid points the team had not raised (no intervals in the report, untuned threshold, simulated response files, HGB margin within noise), 4 the team had already found or answered with its own numbers (proxy leakage, log/scaling, class weights, feature counts), and 3 wrong or overstated (test set as development set, source of the transformation gain, missing games).

### Our change and why (human judgment)

- **Proxy leakage:** no change. The team already measured it in the Claude pipeline and kept the features on purpose; this is a scope decision, not a bug.
- **Transformation explanation:** we used the Claude pipeline's step-by-step results to settle Claude's guess. One pipeline's numbers corrected a claim made about the other.
- **Simulated response files:** reported to the team. They should be removed or clearly labelled as not real LLM output.
- **Threshold:** not tested. Tuning it properly means choosing the cutoff on cross-validation, not the test set, which needs a rerun of Gemini's modeling stage. In the Claude pipeline, tuning (including its cutoff) added only +0.0025 F1, within noise, so we expect a small gain at most.

### Did it help?

Yes, but by improving how we understand the Gemini pipeline, not its score. We changed no model, so this critique has no F1 effect. It did three useful things:

- It found an issue the team had not raised: the `response_*.md` files in the Gemini prompt folder are generated summaries, not real LLM output.
- It confirmed, on its own, problems the team's audit had already found (feature counts, class weights). That makes those corrections more credible.
- It made a wrong guess (that the transformation gain came from review data), and the Claude pipeline's step-by-step results corrected it. The comparison worked in both directions: each pipeline's evidence checked the other.

It also made 3 claims that were wrong or overstated, which shows that a critique from an LLM needs checking just like its other output.

## 2. Gemini critiques the Claude pipeline

TODO: verdicts, our changes and "Did it help?", once the Gemini response is in.
