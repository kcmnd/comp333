# Direct LLM prediction: prompts

Use the same text for Claude (claude.ai) and Gemini (gemini.google.com). Run three batches per LLM. Start a new chat for each batch, attach `train_examples.csv` and that batch's `test_batch_N.csv`, then paste the main prompt below. Turn web search and any extensions off, so the model uses only the attached data and what it already knows. Record the model name and version shown in the chat, and save each full conversation (prompt and reply) under `prompts/05_direct_llm_prediction/`.

## Main prompt (paste this)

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

## Follow-up prompt (only if rows are missing or extra)

```text
Your CSV has [X] rows but the test batch has 100. These appids are missing: [list]. Send a CSV code block with the header appid,success_pred and only these missing appids, one row each, with 0 or 1.
```

(If it added rows that are not in the file, reply: "Remove the appids that are not in test_batch_N.csv and send the full corrected CSV code block with exactly 100 rows.")

## Notes for running it

- Save each reply's CSV block as `llm_predictions_claude_batch1.csv` ... `batch3.csv` (and `llm_predictions_gemini_batch1.csv` ... `batch3.csv`) in this folder. `score.py` merges them. Pasting the raw reply, code fence included, is fine.
- Use the same prompt, same files and same settings for both LLMs. Don't edit any predictions by hand.
- If a reply is still wrong after the follow-up, say so and keep the first answer. Missing rows are counted as wrong by `score.py`.
