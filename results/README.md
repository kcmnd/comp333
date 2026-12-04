# Results

| File | What |
|---|---|
| `phase1_reproduction_check.csv` | every number from the Phase One report vs. this recreation (45/46 match; the column count differs, see notebook 01) |
| `figures/fig2_missing_values.png`, `figures/fig3_boxplots.png` | Phase One Figures 2 and 3, regenerated |
| `improvement_table.csv` | **TODO Phase 2:** baseline vs. cleaning / transformation / feature selection (binary F1, fixed test set) |
| `llm_comparison.md` | **TODO Phase 2:** Claude vs. Gemini per stage |
| `pipeline_vs_direct_llm.csv` | **TODO Phase 2:** baseline, final model, direct LLM prediction on the same test set |
| `verification.md` | **TODO Phase 2:** verification process + dataset-awareness check |

Main metric for every comparison: **binary F1 on the successful class** (`steam_success.evaluate.scores`).
