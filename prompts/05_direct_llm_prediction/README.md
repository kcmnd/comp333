# Direct LLM prediction (stage 05)

We compared the classifier built with **Claude Opus 5.5** against direct predictions from **Claude Sonnet 5.5**, and the classifier built with **Gemini 3 Flash Preview** against direct predictions from **Gemini 4 Neon (Deeper analysis)**. The trained classifiers generated the pipeline predictions. We scored both baselines, both final classifiers and both chats on the same 300 held-out games using binary F1 for the successful class. A game qualified if the lower bound of its estimated ownership range was at least 50,000.

## What we did

A chat can't take all 16,259 test games, so we used a sample, as the team plan suggested. We drew 300 games from the fixed test split (`data/splits/test_appids.csv`), stratified on the label, with random seed 42. That gives 45 successful games (15%), the same share as the whole dataset. We cut the sample into 3 batches of 100 games, each with 15 successful ones.

For the examples we took 400 labelled games from the training part only, also stratified (60 successful). None of them is in the test split. Both files have the same 20 columns: name, release date, price, required age, DLC count, achievements, platforms, number of languages, genres, top tags, developers, publishers, a short description cut to 150 characters, positive and negative review counts, recommendations, Metacritic score, peak concurrent players and average playtime. The owner columns are left out, because they define the label. Review counts are recovered the same way as in stage 1d of the Claude pipeline. [`build_samples.py`](build_samples.py) rebuilds all input files from the raw data, and the files themselves are in [`inputs/`](inputs/).

For each LLM we opened a new chat per batch, attached `train_examples.csv` and that batch's `test_batch_N.csv`, and pasted the same prompt ([`prompt_direct_prediction.md`](prompt_direct_prediction.md)). The prompt asks for one CSV block with `appid,success_pred`. We did not edit any prediction by hand. Rows an LLM failed to return would count as wrong, but after one follow-up for Gemini every game had a prediction.

- Gemini: gemini.google.com, paid account, model "Deeper analysis" (Neon), thinking level High, Google Search, Deep Research and Canvas off. Run on Dec 13, 2026, around 5 PM ET. Record: [`gemini/`](gemini/).
- Claude: claude.ai, Free plan, Sonnet 5.5, effort High. Opus was not offered on Free and there was no web search toggle. Run on Dec 13, 2026, around 7:40 PM ET. Record: [`claude/`](claude/).

We scored both pipelines’ baseline and final predictions on the same 300 game IDs. We used the saved Claude predictions and Gemini’s Stage 6 predictions. The original Gemini run saved only its final predictions, so we reran [Stage 0](../../src/steam_success/gemini/stage0_baseline.py) with the same training split and estimator.

### Reproduce the Gemini baseline

From the repository root with the [raw Kaggle file](../../data/README.md) in place, run `uv run python scripts/score_gemini_baseline.py`. The [script](../../scripts/score_gemini_baseline.py) trains on 65,033 games and checks the full test F1 against 0.7642. It matches the 300 games by Steam ID, verifies their labels and refreshes the Gemini baseline in [sample predictions](../../results/pipeline_sample_predictions.csv) and [comparison scores](../../results/pipeline_vs_direct_llm.csv). It leaves the original stage results unchanged.

Everything is scored with `steam_success.evaluate.scores`. The confidence intervals come from 2,000 bootstrap resamples (seed 42).

### Are the two pipelines comparable?

Yes, on the same test set. The Gemini pipeline's stage 6 predictions cover exactly the 16,259 appids in `data/splits/test_appids.csv`, the same set the Claude pipeline was tested on. The labels match too: both files have 2,444 successful games, and the label is equal for every appid. The Gemini branch doesn't change the split file. Its stage 6 script uses the shared `evaluate.split` and checks the labels against the Phase One label. Scored again from the saved predictions, the Gemini pipeline gets F1 0.7802 on the full test set, which matches the 0.7802 in `results/gemini/stage6_final_evaluation.json`.

## Results

### Matched comparison

All three comparisons use the same 300 games, including 45 successes. Differences use the displayed F1 scores.

| Pair | Pipeline F1 | Direct LLM F1 | Direct minus pipeline |
|---|---|---|---|
| Claude-assisted final classifier (Colab) vs Sonnet 5.5 | 0.8667 | 0.8140 | -0.0527 |
| Claude-assisted final classifier (Colab) vs Gemini 4 Neon | 0.8667 | 0.8889 | +0.0222 |
| Gemini-assisted final classifier vs Gemini 4 Neon | 0.8605 | 0.8889 | +0.0284 |

### Why the F1 scores differed

**The Colab classifier found 39 of 45 successes and Sonnet found 35. Each made six false alarms. Neon beat the Colab classifier by finding one more success with one fewer false alarm.** F1 rewards finding successes and penalizes both misses and false alarms. We matched the [classifier predictions](../../results/pipeline_sample_predictions.csv) and the [Sonnet](../../results/llm_direct_predictions_claude.csv) and [Neon](../../results/llm_direct_predictions_gemini.csv) answers to the [labels](inputs/sample_300_labels.csv) by Steam ID.

**Why Sonnet missed more successes.** The two methods shared four false alarms and each made two others. With the false alarm count tied, the extra successes improved both precision and recall. The Colab classifier caught five successes that Sonnet missed, and Sonnet caught one that the classifier missed (*Creeper World IXE*).

In [batch 1](claude/batch1_reasoning.md?plain=1#L196-L219), Sonnet described using roughly 600 total reviews or hundreds of recommendations as signs of success. It missed *Defold* and *A Game of Changes*, which had 177 and 182 reviews respectively. In [batch 3](claude/batch3_reasoning.md?plain=1#L193-L198) it described a cutoff around 400 and missed *iO* with 231 reviews. The classifier scored all three above its [fixed cutoff of 0.7642](../../results/claude/stage4_final_model.json#L65). These misses fit Sonnet’s stated rules, which allowed exceptions.

The other two successes the classifier caught and Sonnet missed were *Quintet* and *Solarix*. Sonnet’s [batch 2 random forest](claude/batch2_reasoning.md?plain=1#L65-L81) scored them about 0.90 and 0.62, both above 0.5. Sonnet [changed five positive calls to zero](claude/batch2_reasoning.md?plain=1#L172-L184), including those two. The other three changes prevented false alarms. Reversing all five would move Sonnet’s 300-game F1 from **0.8140 to 0.8132**. Those decisions explain two misses, but together they slightly helped F1.

**Why Neon edged ahead of the Colab classifier.** They disagreed on 12 games. Neon was right on seven and the classifier on five. Two [batch 1 decisions](gemini/batch1_reasoning.md?plain=1#L1120-L1123) illustrate how small the lead was.

| Game and actual outcome | Colab classifier | Neon’s initial model score and returned answer |
|---|---|---|
| *Employee Recycling Center* succeeded | 0.7263 fell below the cutoff, so it missed the game. | [0.1057](gemini/batch1_reasoning.md?plain=1#L821) fell below 0.36. Neon returned 1, citing the $3.99 price, 2017 release and 297 minutes of average playtime despite only 140 reviews. |
| *Super Bomberman R* fell short | 0.8873 exceeded the cutoff, producing a false alarm. | [0.5781](gemini/batch1_reasoning.md?plain=1#L812) exceeded 0.36. Neon returned 0, citing the $39.99 price and zero recorded playtime despite 628 reviews. |

If Neon had followed its [0.36 cutoff](gemini/batch1_reasoning.md?plain=1#L705) on just those two games and kept its other 298 answers, it would have found 39 successes with six false alarms. Its F1 would have tied the classifier at **0.8667**. The scores and returned labels are recorded. The reasons come from later follow-ups.

**Why Neon also beat the Gemini-assisted classifier.** Neon found 40 successes against the classifier’s 37, at the cost of one extra false alarm (five against four). Neon caught four successes the Gemini-assisted classifier missed, namely *Lockheart Indigo*, *Creeper World IXE*, *myPOPGOES* and *Broken Pieces*. In the other direction, the classifier caught *A Game of Changes* and Neon missed it.

[Neon promoted both *Broken Pieces* and *Hidden Paws Mystery*](gemini/batch3_reasoning.md?plain=1#L1052-L1054) despite scores below its batch 3 cutoff of 0.28. The Gemini-assisted classifier predicted zero for both. Neon caught a success on the first and made a false alarm on the second.

**Reproduce the comparison** from the repository root with `uv run --offline python notebooks/05_direct_llm_cell.py`. The [script](../../notebooks/05_direct_llm_cell.py) lists all 22 games where at least one of the four methods disagreed with the others. It uses the reported scores to reverse Sonnet’s five batch 2 changes and Neon’s two batch 1 changes separately, then recalculates F1. It runs offline without retraining or altering the original answers.

The comparisons explain this sample of 300 games. We cannot tell whether the same choices would help on another sample.

### Overall table

| Model | F1 | Precision | Recall | TP | FP | FN | F1 95% CI |
|---|---|---|---|---|---|---|---|
| Gemini, direct | 0.8889 | 0.8889 | 0.8889 | 40 | 5 | 5 | 0.8148 to 0.9524 |
| Gemini pipeline, baseline | 0.8706 | 0.9250 | 0.8222 | 37 | 3 | 8 | 0.7857 to 0.9388 |
| Claude pipeline, final | 0.8667 | 0.8667 | 0.8667 | 39 | 6 | 6 | 0.7848 to 0.9321 |
| Gemini pipeline, final | 0.8605 | 0.9024 | 0.8222 | 37 | 4 | 8 | 0.7750 to 0.9302 |
| Claude pipeline, baseline | 0.8193 | 0.8947 | 0.7556 | 34 | 4 | 11 | 0.7222 to 0.9000 |
| Claude, direct | 0.8140 | 0.8537 | 0.7778 | 35 | 6 | 10 | 0.7160 to 0.8947 |
| One review rule (my extra check) | 0.7579 | 0.7200 | 0.8000 | 36 | 14 | 9 | 0.652 to 0.846 |
| Predict all 0 | 0.0000 | 0 | 0 | 0 | 0 | 45 | |
| Predict all 1 | 0.2609 | 0.1500 | 1.0000 | 45 | 255 | 0 | 0.1982 to 0.3193 |

The review rule predicts success when `reviews_positive` is at least 265. That cutoff is the best one on the 400 training examples, so it never saw the test games. I added it to see how far one popularity column goes.

Both Gemini models found 37 of 45 successes on the sample. The baseline made three false alarms and the final model made four, so the baseline scored slightly higher (0.8706 versus 0.8605). On all 16,259 test games, the final model scored higher (0.7802 versus 0.7642). Claude’s baseline and final scores on the full set were 0.7655 and 0.7940. The direct chats only predicted the 300 sampled games.

### F1 by batch

| Batch | Claude, direct | Gemini, direct | Claude pipeline, final | Gemini pipeline, final | Claude pipeline, baseline | Gemini pipeline, baseline |
|---|---|---|---|---|---|---|
| 1 | 0.8148 | 0.9333 | 0.8966 | 0.9032 | 0.8889 | 0.9286 |
| 2 | 0.8276 | 0.9333 | 0.9032 | 0.9333 | 0.8667 | 0.9333 |
| 3 | 0.8000 | 0.8000 | 0.8000 | 0.7200 | 0.6923 | 0.7407 |

Gemini predicted 45 successful games, the Claude final model 45, the Gemini final model 41, Claude in chat 41, the Gemini baseline 40 and the Claude baseline 38. Claude and Gemini gave the same answer on 284 of the 300 games (94.7%), and the two final pipelines agree on 292 of them (97.3%). Of the 45 successful games, 34 were found by both LLMs and 4 by neither.

Among games where two methods disagreed, the correct predictions split as follows.

| First method | Second method | Only first correct | Only second correct |
|---|---|---:|---:|
| Colab classifier | Sonnet | 7 | 3 |
| Colab classifier | Neon | 5 | 7 |
| Gemini-assisted classifier | Neon | 5 | 7 |
| Sonnet | Neon | 5 | 11 |

## Caveats

- The sample is small. With 45 successful games, one game moves F1 by about 0.01 to 0.02, and the confidence intervals of all six model and chat results overlap a lot. Direct Gemini's lead over the Gemini pipeline is a few games, and so is the Claude pipeline's lead over direct Claude. None of the disagreement splits above is clear (sign tests give p between about 0.21 and 0.77). We can say the LLMs are in the same range as both trained pipelines on this sample. We can't say which is better.
- Both chat models ran code. After the presentation we retrieved the [original commands and follow-up explanations](#how-each-model-made-its-predictions-follow-up-reasoning--code). Gemini trained classifiers in all three batches. Claude trained one in batch 2 and used review-count rules in batches 1 and 3.
- The inputs include popularity columns (reviews, recommendations, peak players) that are strongly tied to the owners label, as the pipeline stages found. That makes the task easier for the LLMs too. For scale, the single review rule above gets 0.7579. Both LLMs are above it.
- An LLM may recognise some games by name and remember how popular they were. We can't separate that from pattern finding here. The [dataset awareness check](../../results/dataset_awareness_report.md) looks at what each LLM already knows about the data.
- The two LLMs did not run under equal conditions. Gemini was on a paid account with its deeper analysis model, Claude was on the Free plan with Sonnet 5.5. Claude also had its default memory setting on. Each chat was run once, so another run could give a slightly different answer.
- Gemini's first reply for batch 2 had only 80 rows. We sent the follow-up prompt, and it returned the 20 missing rows, all predicted 0. None of those 20 games is successful, so those predictions were right.
- The LLMs can't cover the full test set at this cost. At 100 games per chat, 16,259 games would take about 163 chats per LLM, each with the 400 examples attached.

## Why the trained pipelines are still the ones to use

Both pipelines score every one of the 16,259 test games, and they can be rerun from the repo with the same numbers. On the full set the Claude final model has F1 0.7940 (95% CI 0.7811 to 0.8065) and the Gemini final model 0.7802 (95% CI 0.7665 to 0.7937), so we know how they do on all the data, not only on 300 games. The LLM results come from three manual chats each, with settings we only partly control. We recorded the code they ran afterwards, in the follow-up section below. On the sample the LLMs are not clearly better than either pipeline, and direct Claude is below the Claude pipeline. The pipelines also train on about 65,000 labelled games, while the LLMs saw 400.

## How Each Model Made Its Predictions (Follow-up Reasoning & Code)

The saved transcripts show that both LLMs ran code, but not what the code did. After the presentation on Dec 18, 2026, the TA asked how the LLMs made their predictions. We went back to the same six original chat threads and asked each one to explain, with this follow-up prompt:

> Explain in detail how you made your predictions for this batch of 100 test games: what patterns, features, thresholds, or heuristics you relied on, whether you ran any code or calculations (and if so, what it did), and why you predicted 1 vs 0 for typical positive and negative examples.

Each file below has that follow-up and the LLM's answer. It also has the code Gemini ran behind its "Show code" link, or the commands Claude ran, from the original prediction turn, copied from the chat. These are later explanations of the Dec 13 runs, not new prediction runs, and the saved predictions did not change.

- Gemini 4 Neon: [batch 1](gemini/batch1_reasoning.md), [batch 2](gemini/batch2_reasoning.md), [batch 3](gemini/batch3_reasoning.md)
- Claude Sonnet 5.5: [batch 1](claude/batch1_reasoning.md), [batch 2](claude/batch2_reasoning.md), [batch 3](claude/batch3_reasoning.md)

**Gemini 4 Neon** trained scikit-learn models on the 400 labelled examples in all three batches, blended several of them, tuned the decision threshold for F1 on cross-validated predictions, and then changed a few borderline calls by hand.

| Batch | What Gemini says it did |
|---|---|
| 1 | Tried six models with 10-fold cross-validation. The validation blend averaged Random Forest, Gradient Boosting, HistGradientBoosting and L2 logistic regression. The [test scoring code](gemini/batch1_reasoning.md?plain=1#L770-L786) used L1 logistic regression in place of L2. Gemini reported two overrides. |
| 2 | Blended five models (logistic regression, Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting) with 5 repeats of 5-fold cross-validation. Reviewed the top candidates by hand and made judgment calls, including two manual overrides (Rhome to 0, Wilmot's Warehouse to 1). |
| 3 | Tried seven models with 10-fold cross-validation and blended five of them. Used the threshold 0.28 as a starting point, then overrode five borderline games by hand to end up with 15 positives. |

**Claude Sonnet 5.5** worked differently from batch to batch.

| Batch | What Claude says it did |
|---|---|
| 1 | Ran two quick pandas checks of review-count and recommendation cutoffs, trained no model, and wrote the 100 predictions by hand. It predicted 1 at roughly 600 or more total reviews, or hundreds of recommendations. |
| 2 | Trained a Random Forest on 15 features with 5-fold cross-validation (out-of-fold F1 about 0.77 at a 0.5 threshold). Its final CSV did not follow that threshold: it changed five model positives to 0 by hand (Quintet, The Last Plague: Blight, Solarix, Blue Rider, Wilmot's Warehouse). |
| 3 | Ran code only on the training file to compare medians and sweep review and peak CCU cutoffs. It read the test rows by eye and predicted 1 at roughly 400 or more total reviews, using recommendations as a cross-check and brands or studios as tie-breakers. |

The overrides described above are differences between a chat model’s intermediate scores and its returned predictions. We scored the predictions as returned.

## Files

- [`prompt_direct_prediction.md`](prompt_direct_prediction.md): the main prompt and the follow-up prompt
- [`inputs/`](inputs/): training examples, the three test batches and the sample labels. [`build_samples.py`](build_samples.py) creates them.
- [`claude/`](claude/) and [`gemini/`](gemini/): run records, the full chat transcripts and the cleaned predictions per batch
- [`slide_numbers.md`](slide_numbers.md): numbers for the "pipeline vs direct LLM" slide
- `../../results/llm_direct_predictions_claude.csv` and `..._gemini.csv`: the 300 predictions (`appid,prediction`)
- `../../results/pipeline_vs_direct_llm.csv`: the table above, plus the full test set rows for the trained pipelines
- `../../results/pipeline_sample_predictions.csv`: saved baseline and final predictions for both pipelines on the 300 games
- [`../../notebooks/05_direct_llm_cell.py`](../../notebooks/05_direct_llm_cell.py) rebuilds the local comparison for both pipelines and both chats. The [final Colab notebook](../../notebooks/02_final_pipeline_colab.ipynb) compares the Claude-assisted pipeline with both chats.
- [`gemini/batch*_reasoning.md`](gemini/) and [`claude/batch*_reasoning.md`](claude/): the follow-up explanations and original code runs for each batch (see the section above)
