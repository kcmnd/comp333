# Claude: direct LLM prediction record

| | |
|---|---|
| Site | claude.ai (Free plan) |
| Model | Sonnet 5.5 (Opus was not available on Free) |
| Effort | High |
| Other settings | no web search toggle in the UI, so none was used. Memory was on (default). |
| Date | Dec 13, 2026, around 7:40 PM ET |
| Attached files | `train_examples.csv` and `test_batch_N.csv` in a new chat per batch |
| Code | The Dec 13 transcripts omitted the commands. On Dec 18 we retrieved the original commands and asked for explanations in the same chats ([batch 1](batch1_reasoning.md), [batch 2](batch2_reasoning.md), [batch 3](batch3_reasoning.md)). The predictions are unchanged. |
| Chat 1 | https://claude.ai/chat/6677bc93-aec4-4321-9d12-91879939010c |
| Chat 2 | https://claude.ai/chat/3b0091ad-b706-428a-98fe-70aa5dd7ea07 |
| Chat 3 | https://claude.ai/chat/bd12af8c-7891-4630-b9b3-c44ea71944c3 |

## Prompt (same text for both LLMs, pasted as is)

```text
I'm working on a data science project about Steam games. A game is "successful" (success = 1) if SteamSpy estimates it has at least 50,000 owners, and "unsuccessful" (success = 0) otherwise. In the full dataset about 15% of games are successful.

I attached two files:
1. train_examples.csv has 400 games with the target column "success" (0 or 1).
2. test_batch_N.csv has 100 games without the target. (N is the batch number in the file name.)

Both files have the same columns: name, release date, price in USD, required age, DLC count, achievements, platforms (W = Windows, M = Mac, L = Linux), number of supported languages, genres, top user tags, developers, publishers, a short description cut to 150 characters, positive and negative review counts, recommendations, Metacritic score, peak concurrent players (peak_ccu) and average playtime in minutes.

Please study the labelled games in train_examples.csv, then predict "success" (0 or 1) for every game in the test batch. You can use the patterns you find in the training file and anything else you know about these games. The goal is the best F1 score on the successful class, so balance precision and recall.

Reply with ONLY one CSV code block. The header must be exactly:
appid,success_pred
Then one row per appid in the test batch, 100 rows in total, in the same order as the file. success_pred must be 0 or 1. Do not skip any appid, do not add any appid that is not in the file, and do not write any text outside the code block.
```

## Response summary

Each reply was a single CSV block with the `appid,success_pred` header and 100 rows, so no follow-up prompt was needed. Nothing was edited by hand. Each reply came after a collapsed line showing the commands Claude ran ("Ran 4 commands", "Looked for files, ran 3 commands", "Ran 3 commands").

| Batch | Rows | Predicted 1 | TP | FP | FN | F1 | Notes |
|---|---|---|---|---|---|---|---|
| 1 | 100 | 12 | 11 | 1 | 4 | 0.8148 | none |
| 2 | 100 | 14 | 12 | 2 | 3 | 0.8276 | none |
| 3 | 100 | 15 | 12 | 3 | 3 | 0.8000 | none |

Overall on the 300 games: 41 predicted successful, 35 correct (TP 35, FP 6, FN 10), F1 0.8140, precision 0.8537, recall 0.7778. Compared with the trained pipelines on the same games, see [../README.md](../README.md).

## Raw records

- Full chats (settings, prompt and reply, verbatim): [batch1_transcript.md](batch1_transcript.md), [batch2_transcript.md](batch2_transcript.md), [batch3_transcript.md](batch3_transcript.md). The times at the top of the transcript files are rough.
- Cleaned predictions per batch (`appid,success_pred`): [batch1_predictions.csv](batch1_predictions.csv), [batch2_predictions.csv](batch2_predictions.csv), [batch3_predictions.csv](batch3_predictions.csv)
- Merged 300 predictions: `../../../results/llm_direct_predictions_claude.csv`
