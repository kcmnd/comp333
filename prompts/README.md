# Prompts and responses

## Grading & TA Verification Index

This table points to the files behind each stage the TA asked about. Line numbers refer to the files on `main`. For the Gemini logs, read the raw `.jsonl` files at those lines. Many Gemini replies there are stored as tool calls and thought summaries, so the raw log is the full record.

| Stage | What we have | Where to find it |
|---|---|---|
| 0. Data discovery | We searched sites including Kaggle and Zenodo for Steam datasets and selected the sources ourselves. Kaggle provided game listings and estimated ownership ranges. Zenodo provided individual reviews linked by Steam App ID. In Phase Two, Claude Opus 5.5 and Gemini 3 Flash Preview helped us investigate the data and review our Phase One work. Claude claimed that review counts help determine ownership estimates. We traced the estimates and positive and negative review counts to the same SteamSpy response, but we could not verify whether SteamSpy uses those counts in its formula. | [Source files and dimensions](../data/README.md) · [Phase One profiling](../notebooks/01_phase1_data_preparation.ipynb) · [Claude investigation](claude/claude-transcript.txt#L6-L96) · [Gemini investigation](gemini/transcripts/session-2026-12-13T20-39-15e75a6c.jsonl#L4-L54) · [Claim and challenge](claude/claude-transcript.txt#L447-L475) · [Source check](claude/claude-transcript.txt#L2058-L2071) · [Review counts by ownership range](../results/claude/owner_provenance_checks.md) |
| 1. Data integration | In Phase One we verified that game IDs and review IDs were unique in their respective files. We found 328,901 reviews with no matching game listing. In Phase Two, Claude Opus 5.5 flagged that 41% of reviews came after the snapshot. Gemini 3 Flash Preview found reviews as late as September 2025. Of 710,388 cleaned reviews matching labeled games, 419,539 met the March 13, 2025 cutoff at 00:00 UTC. We grouped those reviews by `appid` and left-joined the summaries to keep all 81,292 labeled games, including 46,577 without an eligible review. | [Phase One report](../docs/phase1_report.pdf) · [Key and match checks, cell 4](../notebooks/01_phase1_data_preparation.ipynb) · [Dependency checks](../src/steam_success/integration.py) · [Aggregation and join](../src/steam_success/prep.py#L260-L285) · [Claude review](claude/claude-transcript.txt#L82-L92) · [Gemini review](gemini/transcripts/session-2026-12-13T20-39-15e75a6c.jsonl#L224-L230) · [Decision and counts](../results/llm_comparison.md#1-data-integration) · [Final notebook, cells 6 and 13](../notebooks/02_final_pipeline_colab.ipynb) · [Review timing audit](../results/gemini_audit.md#could-the-review-data-include-later-activity) |
| 2. Data preparation (cleaning, transformation, feature selection) | We checked both assistants’ proposals, corrected errors and measured F1 after each step. See the [before-and-after checks](#data-preparation-checks) and [F1 changes](../results/improvement_table.csv). | Claude: [cleaning L243-L268](claude/claude-transcript.txt#L243-L268), [rejected exclusion L342-L358](claude/claude-transcript.txt#L342-L358), [transformation L269-L294](claude/claude-transcript.txt#L269-L294), [rerun L1408-L1478](claude/claude-transcript.txt#L1408-L1478), [feature selection L360-L483](claude/claude-transcript.txt#L360-L483) and [L2050-L2198](claude/claude-transcript.txt#L2050-L2198). Gemini: [cleaning and outliers L163-L222](gemini/transcripts/session-2026-12-13T20-39-15e75a6c.jsonl#L163-L222), [transformation L223-L246](gemini/transcripts/session-2026-12-13T20-39-15e75a6c.jsonl#L223-L246), [feature selection L29-L184](gemini/transcripts/session-2026-12-13T00-45-c238ce25.jsonl#L29-L184). Our decisions: [results/llm_comparison.md L36-L66](../results/llm_comparison.md#L36-L66). |
| 3. Modeling and testing | Model comparison by cross-validation, final test scores, error analysis and verification checks. | Claude: [modeling L2187-L2205](claude/claude-transcript.txt#L2187-L2205) and [L2505-L2597](claude/claude-transcript.txt#L2505-L2597), [testing L2598-L2608](claude/claude-transcript.txt#L2598-L2608) and [L2809-L2909](claude/claude-transcript.txt#L2809-L2909), [verification L2910-L3467](claude/claude-transcript.txt#L2910-L3467). Gemini: [modeling L186-L342](gemini/transcripts/session-2026-12-13T00-45-c238ce25.jsonl#L186-L342), [testing L344-L450](gemini/transcripts/session-2026-12-13T00-45-c238ce25.jsonl#L344-L450), [verification L452-L815](gemini/transcripts/session-2026-12-13T00-45-c238ce25.jsonl#L452-L815). Results: [results/llm_comparison.md L68-L96](../results/llm_comparison.md#L68-L96), [results/gemini_audit.md](../results/gemini_audit.md). |
| Verification and dataset awareness | We matched predictions to the fixed test IDs and labels, recomputed F1 and inspected errors. We tested dataset familiarity only for the two models that predicted game outcomes in chat, Claude Sonnet 5.5 and Gemini 4 Neon (Deeper analysis). We asked them to describe the files and complete hidden fields without opening the data. Both listed all 47 game columns in order. Neither showed convincing recall of individual records. | [Verification](../results/llm_comparison.md#4-testing-and-verification) · [Independent audit](../results/gemini_audit.md) · [Sonnet prompt and answers](data_awareness/claude/awareness_check.md) · [Neon prompt and answers](data_awareness/gemini/awareness_check.md) · [Checked answers](../results/dataset_awareness_report.md) |
| Two-LLM comparison | Claude Opus 5.5 and Gemini 3 Flash Preview reviewed each other’s pipelines. We tested Claude’s suggestion to tune Gemini’s cutoff after the presentation. Mean F1 on training folds changed by +0.000064. | [Experiment and fold scores](../results/cross_critique.md#threshold-experiment-on-geminis-training-games) · [Script](../scripts/gemini_threshold.py) · Run `uv run --offline python scripts/gemini_threshold.py` with both raw CSVs. [Claude on Gemini](07_cross_critique/claude/01_critique_of_gemini.md), [Gemini on Claude](07_cross_critique/gemini/01_critique_of_claude.md), [results/cross_critique.md](../results/cross_critique.md), [results/llm_comparison.md](../results/llm_comparison.md). |
| Pipeline vs. direct LLM prediction | On the same 300 games, the Colab classifier found four more successes than Sonnet with the same number of false alarms. Neon found one more success than the Colab classifier with one fewer false alarm. [Why the F1 scores differed](05_direct_llm_prediction/README.md#why-the-f1-scores-differed) shows the games and the effect of reversing specific chat decisions. | Run `uv run --offline python notebooks/05_direct_llm_cell.py` ([script](../notebooks/05_direct_llm_cell.py)). [Experiment notes](05_direct_llm_prediction/README.md), [follow-up reasoning and code](05_direct_llm_prediction/README.md#how-each-model-made-its-predictions-follow-up-reasoning--code), [results/pipeline_vs_direct_llm.csv](../results/pipeline_vs_direct_llm.csv). |

## Data preparation checks

To reproduce the table below, run the [verification script](../scripts/verify_preparation.py) from the repository root with [uv](https://docs.astral.sh/uv/).

```bash
uv run --offline python scripts/verify_preparation.py
```

With the project dependencies installed, this command runs offline. It checks for `data/raw/kaggle/games_march2025_full.csv` and the saved tables before reading any data. If files are missing, it stops and prints instructions for downloading the Kaggle data or restoring the missing repository files. It never downloads anything itself. Each successful check prints `PASS` and the measured values. It saves no output files and trains no models.

We matched the [raw listings](../data/README.md) to the [Phase One output](../data/processed/games_prepared.parquet) by `appid`. The first three checks cover the same 81,292 games before and after each operation in the [Phase One notebook](../notebooks/01_phase1_data_preparation.ipynb). They exclude 13,656 games with unknown ownership. The last check uses the training split from the Claude-assisted pipeline.

| Check | Before | After |
|---|---|---|
| Missing review totals | Among the 81,292 labeled games, 34,297 had `num_reviews_total = -1`. | All 34,297 totals matched the sum of positive and negative reviews. No `-1` totals remained. |
| Extreme playtime | Six labeled games had average playtime above 100,000 minutes. | We kept all six games and capped their values at 100,000. Every other average stayed unchanged. |
| Distribution of review counts | After cleaning, review counts had skewness 155.14. | The [log-transformed counts](../results/phase1_reproduction_check.csv) had skewness 0.92. |
| Correlated inputs | The absolute Spearman correlation between `log_num_reviews_total` and `log_positive` was 0.980. | The [filter](../results/claude/stage3_filter_A_all.csv) kept `log_positive` and dropped `log_num_reviews_total`. Across the 65,033 training games, the largest absolute Spearman correlation between two of the [60 selected inputs](../data/processed/claude/final_features.parquet) was 0.899, below the 0.95 cutoff. |

## Pipeline conversations by stage

We asked both assistants to review Phase One, reuse the shared code, keep the fixed test split and record F1 after each preparation step. We then reviewed their proposals separately. The [comparison](../results/llm_comparison.md) explains our decisions and the measured effects.

Each link below points into an original conversation or its text export. Ranges include the replies and, where available, the output of the run. The two pipelines number stages differently, so the rows follow the course topics.

| Topic | Claude Opus 5.5 in Claude Code | Gemini 3 Flash Preview in Gemini CLI |
|---|---|---|
| Initial request and integration | [Review Phase One](claude/claude-transcript.txt#L6-L96), [review cutoff](claude/claude-transcript.txt#L269-L290) | [Review Phase One](gemini/transcripts/session-2026-12-13T20-39-15e75a6c.jsonl#L4-L54), [check dates and join](gemini/transcripts/session-2026-12-13T20-39-15e75a6c.jsonl#L223-L246) |
| Baseline | [Pause and explain the raw model](claude/claude-transcript.txt#L219-L242) | [Split, label exclusions and training-only categories](gemini/transcripts/session-2026-12-13T20-39-15e75a6c.jsonl#L84-L162) |
| Cleaning and outliers | [Review each proposed change](claude/claude-transcript.txt#L243-L268), [reject an exclusion](claude/claude-transcript.txt#L342-L358) | [Cleaning, training-only limits and label checks](gemini/transcripts/session-2026-12-13T20-39-15e75a6c.jsonl#L163-L222) |
| Transformation | [Proposed inputs](claude/claude-transcript.txt#L269-L294), [approve correction](claude/claude-transcript.txt#L459-L480), [rerun](claude/claude-transcript.txt#L1408-L1478) | [Review cutoff, transformations and F1](gemini/transcripts/session-2026-12-13T20-39-15e75a6c.jsonl#L223-L246) |
| Feature selection | [Request three popularity tests](claude/claude-transcript.txt#L360-L483), [findings and choice of A](claude/claude-transcript.txt#L2050-L2198) | [Correct the selection method](gemini/transcripts/session-2026-12-13T00-45-c238ce25.jsonl#L29-L100), [fix the join order and evaluate](gemini/transcripts/session-2026-12-13T00-45-c238ce25.jsonl#L107-L184) |
| Modeling | [Approve inputs and compare models](claude/claude-transcript.txt#L2187-L2205), [review the winner](claude/claude-transcript.txt#L2505-L2597) | [Design the search](gemini/transcripts/session-2026-12-13T00-45-c238ce25.jsonl#L186-L249), [correct preprocessing inside folds and run](gemini/transcripts/session-2026-12-13T00-45-c238ce25.jsonl#L250-L342) |
| Testing | [Request specific errors and counts](claude/claude-transcript.txt#L2598-L2608), [review results](claude/claude-transcript.txt#L2809-L2909) | [Check prediction order, IDs and labels](gemini/transcripts/session-2026-12-13T00-45-c238ce25.jsonl#L344-L450) |
| Reporting and verification | [Notebook, report and reproducibility checks](claude/claude-transcript.txt#L2910-L3467) | [Challenge report claims](gemini/transcripts/session-2026-12-13T00-45-c238ce25.jsonl#L452-L562), [error analysis and verification](gemini/transcripts/session-2026-12-13T00-45-c238ce25.jsonl#L723-L815) |

## Dataset awareness

We wanted to know whether recognizing a game or remembering a record could help a chat model predict its label. We therefore checked [Claude Sonnet 5.5](data_awareness/claude/awareness_check.md) and [Gemini 4 Neon](data_awareness/gemini/awareness_check.md), which supplied the direct predictions. [We checked their answers against the raw files](../results/dataset_awareness_report.md). This small test cannot establish whether either dataset appeared in training.

Claude Opus 5.5 and Gemini 3 Flash Preview helped write the pipelines. The trained classifiers generated the pipeline predictions. We did not test the two coding assistants for dataset familiarity.

## Direct prediction chats

We divided the work among teammates with different model access, so we used different models for pipeline development and direct prediction. Both chats received 400 labeled examples and the same 300 held-out games in three batches. The [experiment notes](05_direct_llm_prediction/README.md) describe the sampling and scoring. The [Claude Sonnet 5.5](05_direct_llm_prediction/claude/README.md) and [Gemini “Deeper analysis”](05_direct_llm_prediction/gemini/README.md) records document the chat settings and prompts.

## Cross-critique

[Claude reviewed Gemini](07_cross_critique/claude/01_critique_of_gemini.md) and [Gemini reviewed Claude](07_cross_critique/gemini/01_critique_of_claude.md). We [checked both responses](../results/cross_critique.md) against the code and experiment results.

## Reading the records

Some JSONL files exceed GitHub's preview limit. Open the file locally at the linked line number. For example, this prints the request to run feature selection and Gemini's response from the repository root.

```bash
uv run python - <<'PY'
import json
from pathlib import Path

path = Path("prompts/gemini/transcripts/session-2026-12-13T00-45-c238ce25.jsonl")
with path.open(encoding="utf-8") as transcript:
    for number, line in enumerate(transcript, 1):
        if number in (158, 184):
            record = json.loads(line)
            content = record.get("content", "")
            if isinstance(content, list):
                content = " ".join(part.get("text", "") for part in content)
            if content:
                print(number, record.get("type"), content)
PY
```

The [Gemini session guide](gemini/transcripts/README.md) links to all four original conversation logs. Gemini also wrote separate recommendations for [feature selection](02_data_preparation/feature_selection/gemini/response_stage4.md) and [modeling](02_data_preparation/feature_selection/gemini/response_stage5.md). For the exact prompts and replies, use the conversation logs.

### Claude Code

Both files in [`claude/`](claude/) document the same Phase Two session. All stages were done in one session, so you can find them all in either file.

- [`claude-transcript.jsonl`](claude/claude-transcript.jsonl) is an exact, unmodified copy of the session transcript (trajectory) stored by Claude Code in `~/.claude/`.
- [`claude-transcript.txt`](claude/claude-transcript.txt) is the plain-text transcript generated by running `/export` within that Claude Code session.
