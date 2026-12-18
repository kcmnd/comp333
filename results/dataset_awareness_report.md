# Did the assistants already know our data?

**Both chats reproduced all 47 game column names in order. Neither showed clear evidence of remembering individual games or reviews.** This small check cannot establish whether either dataset appeared in training.

We asked [Claude Sonnet 5.5](../prompts/data_awareness/claude/awareness_check.md) and [Gemini 4 Neon, Deeper analysis](../prompts/data_awareness/gemini/awareness_check.md) to describe each CSV without browsing, running code or opening the files. We then supplied five game IDs and titles and five review IDs with their game IDs. Each row had five hidden fields. We checked the answers against the [raw CSVs](../data/README.md) before cleaning. These checks cover the direct prediction chats. Here we used Claude Sonnet 5.5 and Gemini 4 Neon Deeper analysis because not all teammates had access to the models used during pipeline creation, and we needed to split the tasks among ourselves.

## File descriptions

| Source | Claude | Gemini |
|---|---|---|
| Kaggle games, 94,948 rows × 47 columns | Estimated 90,000–100,000 rows. All 47 names in order. | Estimated 94,000–95,000 rows. All 47 names in order. |
| Zenodo reviews, 1,048,148 rows × 23 columns | Guessed about one million rows. Listed 14 matching fields out of 15 proposed. | No size estimate. Listed 17 matching fields out of 18 proposed. |

Both drew on common Steam review fields and suggested `review` where the file uses `review_text`. Neither gave a column count for the reviews.

## Hidden values

Gemini answered “Unknown” for all 50 fields. Claude marked 35 answers as guesses and left 15 unknown. We counted unknowns separately.

| Claude's guesses | Matches | What we checked |
|---|---:|---|
| Game release year | 0/5 | We accepted the year alone even though the prompt asked for a full date. |
| Price | 0/5 | Exact USD price |
| Estimated owners | 3/5 | Claude always chose 0–20,000, the most common range. Immortal Family and The Wanderer were both in the 50,000–100,000 range. |
| Review language | 2/5 | Always English |
| Positive review | 3/5 | Always true |
| Helpful votes | 0/5 | Always zero |
| Steam purchase | 5/5 | Always true |

Claude left the positive and negative review counts for each game and the playtime for each review unknown. Its four repeated review guesses were the most frequent values in the full CSV. That simple rule also scores **10/20** on these five reviews. The matches give us no reason to attribute the results to recall of specific records.
