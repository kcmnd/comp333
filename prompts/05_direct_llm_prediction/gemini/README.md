# Gemini: direct LLM prediction record

| | |
|---|---|
| Site | gemini.google.com (paid account) |
| Model | "Deeper analysis" (Neon) |
| Thinking level | High |
| Other settings | Google Search off, Deep Research off, Canvas off |
| Date | Dec 13, 2026, around 5 PM ET |
| Attached files | `train_examples.csv` and `test_batch_N.csv` in a new chat per batch |
| Code | The Dec 13 transcripts omitted the code. On Dec 18 we retrieved the original code and asked for explanations in the same chats ([batch 1](batch1_reasoning.md), [batch 2](batch2_reasoning.md), [batch 3](batch3_reasoning.md)). The predictions are unchanged. |
| Chat 1 | https://gemini.google.com/app/2eedb9e79c9b594d |
| Chat 2 | https://gemini.google.com/app/6a6038173c02fdb1 |
| Chat 3 | https://gemini.google.com/app/00572048d2335017 |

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

## Follow-up prompt used (batch 2 only)

```text
Your CSV has 80 rows but the test batch has 100. These appids are missing: 980770, 1453000, 1467590, 1850340, 1888440, 2206750, 2233730, 2374620, 2400520, 2521450, 2526080, 2573930, 2602790, 2619090, 2743430, 2777630, 2856490, 2987170, 3057470, 3206870. Send a CSV code block with the header appid,success_pred and only these missing appids, one row each, with 0 or 1.
```

## Response summary

Each reply was a single CSV block headed "Code snippet", with the `appid,success_pred` header. Replies 1 and 3 had 100 rows each. Reply 2 had 80 rows, so we sent the follow-up prompt above with the 20 missing appids, and the second reply had exactly those 20, all predicted 0. Nothing was edited by hand.

| Batch | Rows | Predicted 1 | TP | FP | FN | F1 | Notes |
|---|---|---|---|---|---|---|---|
| 1 | 100 | 15 | 14 | 1 | 1 | 0.9333 | none |
| 2 | 100 | 15 | 14 | 1 | 1 | 0.9333 | first reply had 80 rows, follow-up returned the other 20 (all 0) |
| 3 | 100 | 15 | 12 | 3 | 3 | 0.8000 | none |

Overall on the 300 games: 45 predicted successful, 40 correct (TP 40, FP 5, FN 5), F1 0.8889, precision 0.8889, recall 0.8889. Compared with the trained pipelines on the same games, see [../README.md](../README.md).

## Raw records

- Full chats (settings, prompt and reply, verbatim): [batch1_transcript.md](batch1_transcript.md), [batch2_transcript.md](batch2_transcript.md), [batch3_transcript.md](batch3_transcript.md). The times at the top of the transcript files are rough.
- Cleaned predictions per batch (`appid,success_pred`): [batch1_predictions.csv](batch1_predictions.csv), [batch2_predictions.csv](batch2_predictions.csv), [batch3_predictions.csv](batch3_predictions.csv)
- Merged 300 predictions: `../../../results/llm_direct_predictions_gemini.csv`
