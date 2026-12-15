# Independent verification of the Gemini pipeline

We reproduced Gemini’s test F1 of **0.7802**. When we checked the explanation behind that score, we found two errors in the report. It overstated how many inputs the model used and generalized a finding about class weights across models. We also found a limitation in how we handled review dates.

## What we caught during development

We reviewed our conversation with Gemini in `prompts/gemini/transcripts/session-2026-12-13T00-45-c238ce25.jsonl`.

- **Feature selection (lines 73 and 93).** Gemini suggested a method that requires feature importance scores our classifier doesn’t provide. We asked it to measure how much F1 fell when it shuffled one feature at a time.
- **Cross-validation (line 280).** Gemini’s draft transformed all training games before splitting them into folds. We asked it to fit those transformations using only the training games in each fold.
- **Reporting (lines 492, 783 and 805).** We asked Gemini to check the feature counts and final scores, back up its claim about class balancing, and explain whether any inputs could include activity after the snapshot.

## What we verified afterward

We matched the 16,259 game IDs in `data/processed/gemini/predictions/stage6_final_predictions.parquet` to the fixed test split in `data/splits/test_appids.csv`. Every label agreed with the ownership range in the raw games file. Recalculating F1 from those predictions gave the same value as `results/gemini/stage6_final_evaluation.json`.

### How many inputs did the model use?

We compared the counts in `results/gemini/REPORT.md` (lines 28–30) with the columns each stage passed to the classifier after dropping excluded fields. The report overstated the count at all three stages.

Stage | Reported | Measured | Training games | Test games
---|---:|---:|---:|---:
Baseline | 40 | 23 | 65,033 | 16,259
Cleaning | 40 | 24 | 65,033 | 16,259
Outliers | 48 | 37 | 65,033 | 16,259

### Did class balancing always lower F1?

Gemini reported that giving the minority class more weight consistently lowered F1 (`results/gemini/REPORT.md`, line 88). We checked the 78 runs in `results/gemini/stage5_modeling.json`. We compared mean validation F1 only for pairs of runs that used the same model, features, folds and settings apart from class weights.

Model | Pairs | Improved | Declined | Tied
---|---:|---:|---:|---:
Histogram-based gradient boosting | 9 | 0 | 9 | 0
Logistic regression | 9 | 0 | 9 | 0
Random forest | 12 | 6 | 6 | 0

Balancing lowered F1 in every matched comparison for gradient boosting and logistic regression. For random forests, it improved F1 half the time. We didn’t test whether those differences were statistically significant.

### Could the review data include later activity?

Gemini kept reviews written by 2025-03-13 00:00:00 UTC (`src/steam_success/gemini/stage6_testing.py`, lines 59–62). We checked the timestamps on the 83,080 reviews that remained across 6,855 test games.

- 2,386 reviews across 1,409 games had a last-played date after the cutoff.
- 251 reviews across 245 games had an edit date after the cutoff.

The two groups can overlap. The pipeline uses lifetime playtime and review votes (`src/steam_success/prep.py`, lines 264–275). Those values can change after someone posts a review. The timestamps alone can’t tell us how much the values changed or whether later activity affected F1.

## Reproducing the checks

With both raw datasets in `data/raw/`, run `uv run python scripts/verify_gemini.py` from the project root. The script prints the check results to the terminal without retraining the models or writing any files.
