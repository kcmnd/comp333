# Results

| File | What |
|---|---|
| [Dataset awareness](dataset_awareness_report.md) | File descriptions and hidden values checked against both raw CSVs. |
| `phase1_reproduction_check.csv` | every number from the Phase One report vs. this recreation (45/46 match; the column count differs, see notebook 01) |
| `figures/fig2_missing_values.png`, `figures/fig3_boxplots.png` | Phase One Figures 2 and 3, regenerated |
| [Improvement table](improvement_table.csv) | Claude-assisted HGB after each preparation step, compared with the same raw baseline of 0.7655. Tuning is separate. |
| [Comparison by stage](llm_comparison.md) | Both pipelines, human decisions, validation, measured effects and limitations. Start here for the team's interpretation. |
| [Claude scores](claude/final_results.csv) and [Gemini scores](gemini/final_results.csv) | Baselines, preparation steps and final classifiers on the fixed test set. |
| [Claude report](claude/REPORT.md) and [Gemini report](gemini/REPORT.md) | Original accounts from each experiment. See the comparison and audit for corrections to the interpretation of review timing, feature counts and class weighting. |
| [Cross-critique](cross_critique.md) | Both assistants’ objections, our decisions and the [training-only test of Claude’s cutoff suggestion](cross_critique.md#threshold-experiment-on-geminis-training-games). |
| [Independent Gemini audit](gemini_audit.md) | Recalculated F1, model input counts, matched class-weight experiments and review timestamps. |
| [Direct prediction results](pipeline_vs_direct_llm.csv) | Compare both baselines, both final models and the chat predictions on the 300 games marked `sample_300`. The full test scores are separate. |
| [Sample predictions](pipeline_sample_predictions.csv) | Baseline and final predictions by Steam ID for both pipelines. [Reproduce the Gemini baseline](../prompts/05_direct_llm_prediction/README.md#reproduce-the-gemini-baseline). |

Main metric for every comparison: **binary F1 on the successful class** (`steam_success.evaluate.scores`).
