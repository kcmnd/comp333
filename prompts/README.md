# Prompts and LLM responses

Every prompt sent to an LLM and its full response go here, **by stage and by LLM**
(`claude/` and `gemini/`; record the exact model version in each file's header).

```
prompts/<stage>/<claude|gemini>/<NN>_<short-name>.md
```

Stages: `00_data_discovery` (optional), `01_data_integration`, `02_data_preparation/{cleaning,transformation,feature_selection}`,
`03_modeling`, `04_testing`, `05_direct_llm_prediction` (Section 3), `06_dataset_awareness_check` (Section 4).

Copy `TEMPLATE.md` for each exchange. The five "report" fields are graded (30%): they are what goes on the slides.
