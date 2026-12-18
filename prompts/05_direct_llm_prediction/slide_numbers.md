# Slide numbers: pipeline vs direct LLM

- Same test sample for everyone: 300 games from the fixed test set, 45 successful (15%), in 3 batches of 100. Each LLM got 400 labelled train games and one batch per fresh chat. Both pipelines were tested on the same 16,259 test appids with the same labels.
- Matched pairs on the sample: the Claude pipeline scores 0.8667 and direct Claude 0.8140. The Gemini pipeline scores 0.8605 and direct Gemini 0.8889.
- All confidence intervals overlap, and each gap is a few games, so neither side is clearly better on 300 games.
- Full test set: Claude pipeline 0.7940 (baseline 0.7655), Gemini pipeline 0.7802 (baseline 0.7642). The sample is easier, so only compare numbers within the same table.
- Both LLMs ran code on the data and saw review and player counts. One review-count rule fit on the 400 train games gets 0.7579 on the sample.
- The pipelines cover all 16,259 games and rerun from the repo. The LLMs would need about 163 manual chats each for the full set.

| Model (same 300 games) | F1 | Precision | Recall | TP / FP / FN | F1 95% CI |
|---|---|---|---|---|---|
| Gemini, direct | 0.8889 | 0.8889 | 0.8889 | 40 / 5 / 5 | 0.815 to 0.952 |
| Gemini pipeline, baseline | 0.8706 | 0.9250 | 0.8222 | 37 / 3 / 8 | 0.786 to 0.939 |
| Claude pipeline, final | 0.8667 | 0.8667 | 0.8667 | 39 / 6 / 6 | 0.785 to 0.932 |
| Gemini pipeline, final | 0.8605 | 0.9024 | 0.8222 | 37 / 4 / 8 | 0.775 to 0.930 |
| Claude pipeline, baseline | 0.8193 | 0.8947 | 0.7556 | 34 / 4 / 11 | 0.722 to 0.900 |
| Claude, direct | 0.8140 | 0.8537 | 0.7778 | 35 / 6 / 10 | 0.716 to 0.895 |
