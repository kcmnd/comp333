# How Claude and Gemini helped us classify Steam games

We asked **Claude Opus 5.5** in Claude Code and **Gemini 3 Flash Preview** in Gemini CLI to review our Phase One work, build a pipeline in stages and measure each change. The [conversation index](../prompts/README.md) links each stage to the prompts and responses. The scores below belong to the classifiers we trained with their help. The separate chat prediction experiment uses a smaller sample.

**What did we gain from using both?** We learned which decisions mattered in both pipelines. Transformation gave the largest improvement in each. Reducing the number of inputs worked well enough for Claude's pipeline but cost Gemini's model 0.0057 F1. That gave us a reason to compare full and reduced models before settling on a feature count. The Claude-assisted model found 126 more successes and made 115 more false alarms. Its higher F1 makes it our recommendation for Colab.

After the presentation we [tested Claude’s suggestion to tune Gemini’s cutoff](cross_critique.md#threshold-experiment-on-geminis-training-games). Mean validation F1 changed by +0.000064. Both submitted test scores stayed the same. The pipelines differ in several ways, so this one experiment cannot tell us how much using a second assistant helped overall. Both used the same Phase One code. A [Gemini research session](../prompts/gemini/transcripts/README.md) also consulted Claude's work.

## Scores on the same 16,259 test games

A success means the lower end of SteamSpy's estimated ownership range reached 50,000. We measured **binary F1 for successful games**. The [test IDs](../data/splits/test_appids.csv) stayed fixed. Each pipeline retrained histogram-based gradient boosting (HGB) with default settings through feature selection. Each change below is relative to that pipeline's own baseline.

| Stage | Claude F1 | Change | Gemini F1 | Change |
|---|---:|---:|---:|---:|
| Baseline | 0.7655 | 0.0000 | 0.7642 | 0.0000 |
| Cleaning | 0.7645 | −0.0010 | 0.7637 | −0.0005 |
| Outlier treatment | Included in cleaning | — | 0.7651 | +0.0009 |
| Transformation | 0.7897 | +0.0242 | 0.7820 | +0.0178 |
| Feature selection | 0.7915 | +0.0260 | 0.7763 | +0.0121 |
| Final model chosen by cross-validation | **0.7940** | **+0.0285** | **0.7802** | **+0.0160** |

[Claude scores](claude/final_results.csv) · [Gemini scores](gemini/final_results.csv) · [Three required preparation steps for the Claude pipeline](improvement_table.csv)

**Why two baselines?** Both models started with 23 inputs from the raw listings. Claude's first pass counted 13,656 missing estimates as failures, giving 78,689 training rows. Gemini excluded those games immediately. We [checked the source of the missing values](claude/owner_provenance_checks.md) and kept only the 65,033 labeled training games after cleaning. Removing those rows alone in [Claude's step 1a](claude/stage1_cleaning.csv) reproduced Gemini's baseline of 0.7642. We kept the raw baseline to show the effect of this choice.

## 1. Data integration

**Our question.** Could we reuse our Phase One join and still describe games as of March 2025?

Both assistants retained one row per Steam game. They grouped the Zenodo reviews by game ID and left-joined the summaries to the Kaggle listings. We kept games without a matching review so that review coverage would not decide which games we tested. Claude identified reviews dated after the listings update. Gemini checked the latest posting date and found reviews as late as September 2025.

We used March 13, 2025 at 00:00 UTC as the cutoff for review creation. Of 710,388 cleaned reviews matched to labeled games, 419,539 qualified, covering 34,715 of 81,292 games. Both models first used the summaries during transformation. Neither baseline used individual reviews. The cutoff's separate effect on F1 was not measured.

[Shared join](../src/steam_success/prep.py) · [Claude review filter](../src/steam_success/claude/stage1_cleaning.py) · [Gemini review filter](../src/steam_success/gemini/stage3_transformation.py)

## 2. Data preparation

### Cleaning

We asked both assistants to identify problems with the earlier cleaning rules. Claude recovered missing review counts where totals were available, treated missing playtime separately and flagged editions. It also tried removing 147 training games labeled unsuccessful despite having at least 2,000 reviews. Five-fold validation F1 fell from **0.7672 to 0.7631**. We kept those examples because the model would encounter similar games in practice. Claude discovered that its first transformation run still excluded them. We approved a rerun from the corrected data and use those results here.

Gemini reused the shared cleaning functions. We challenged its proposal to combine training and test categories and asked it to learn category lists and outlier limits from training games alone. We checked that the test IDs and labels stayed fixed. Cleaning cost 0.0005 test F1. Outlier treatment then added 0.0014 relative to cleaning. These scores measure the complete steps.

[Claude cleaning trials](claude/stage1_cleaning.csv) · [Gemini implementation](../src/steam_success/gemini/common.py) · [Gemini interventions](gemini/intervention_log.md)

### Transformation

We asked for trainable inputs from dates, review summaries and game characteristics. Claude replaced repeated numeric representations and added measures such as reviews per year. For each training game, it estimated its developer's and publisher's success rates using other folds so the game's own label could not enter those estimates. Gemini retained several scaled versions of each numeric input, then tested removing them later. We asked Gemini to preserve the transformation order. Joining reviews before computing their logarithms resolved a missing review-count column.

We checked which changes accounted for the gain. In Claude's [step-by-step results](claude/stage2_transformation.csv), adding review summaries after dates moved test F1 from 0.7757 to 0.7755. Encoding genres, tags and other categories later moved it from 0.7744 to 0.7865. The **+0.0242** gain over baseline covers all transformations together. Gemini's [combined transformation](gemini/improvement_table.csv) gained **+0.0178** over its baseline.

### Feature selection

Claude proposed filtering redundant inputs and ranking the rest by how much shuffling each one reduced average precision. We used validation F1 to choose how many to keep. We also asked Claude to repeat selection independently on the same five training folds with different information available.

| Inputs allowed | Validation F1 with 60 inputs |
|---|---:|
| A. All eligible inputs | 0.7882 |
| B. Exclude review volume and anything derived from it | 0.7283 |
| C. Also exclude direct popularity signals such as peak players, playtime and tag votes | 0.6567 |

Claude favored C. We chose A because the task allows historical information about released games. We kept B and C to show how much the model relies on popularity. We could verify that several signals share a source with the ownership estimate. We could not verify whether SteamSpy uses review counts in its formula. Reducing 194 candidates to 60 mainly simplified the model. Validation F1 with all inputs was 0.7900.

Gemini suggested a selection method that expected importance scores HGB does not provide. We asked it to shuffle inputs and measure the loss in F1 on a separate validation subset. It kept 65 of 188 inputs. Test F1 fell from **0.7820 to 0.7763**, so we kept the full feature set in the modeling comparison.

[Claude variants](claude/stage3_popularity_comparison.csv) · [Ownership evidence](claude/owner_provenance_checks.md) · [Gemini selection](../src/steam_success/gemini/stage4_feature_selection.py)

## 3. Modeling

We asked both assistants to compare HGB, random forests and logistic regression using five-fold cross-validation on the training games. Each fold holds out a different group of games for validation.

- **Claude** compared 41 individual configurations and two ensembles using the same selected inputs within each fold. We kept feature set A fixed and checked the leaders on a second partition of the same training games. The winner used balanced class weights and a decision cutoff of 0.764. Its mean validation F1 across the two partitions was 0.7939. Tuning added 0.0025 test F1 over selection. The paired 95% interval for the difference ran from −0.0050 to +0.0098, so the benefit is uncertain.
- **Gemini** drafted code that would prepare the entire training set before dividing it into folds. We asked Gemini to fit outlier limits, scaling, category encodings and feature selection within each fold. The [search code](../src/steam_success/gemini/stage5_modeling.py#L75-L118) does this. The original [cleaning step](../src/steam_success/gemini/stage5_modeling.py#L123-L126) still computed the age mode and median positive review percentage before splitting. Our later [cutoff experiment](cross_critique.md#threshold-experiment-on-geminis-training-games) recomputed both within each fit. We checked a short trial before approving the full search. Across 78 runs, HGB with all 188 inputs tied the version without redundant scales at 0.7831 mean validation F1. The best selected version reached 0.7811. Gemini retained the full version without class weighting. Its test F1 was 0.0018 below the default model after transformation. We kept the validation choice.

[Claude candidates](claude/stage4_candidates.csv) · [Claude uncertainty estimates](claude/stage5_bootstrap_deltas.csv) · [Gemini validation scores](gemini/stage5_model_comparison.csv) · [Gemini fold handling](../src/steam_success/gemini/stage5_modeling.py)

## 4. Testing and verification

We requested predictions, precision, recall and examples of errors. We checked the saved predictions against the fixed game IDs and labels and recomputed F1. Of the 16,259 games, 2,444 met the ownership rule.

| Pipeline | Successes found | Missed | False alarms | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Claude | 1,848 | 596 | 363 | 0.8358 | 0.7561 | 0.7940 |
| Gemini | 1,722 | 722 | 248 | 0.8741 | 0.7046 | 0.7802 |

**During development**, we asked Claude to investigate mistakes in both directions. Its model missed 271 of the 297 successful games with fewer than 50 reviews. This helps explain the cost of relying on popularity. When a join reset row indices in Gemini's code, we asked it to trace the order of game IDs before saving predictions. The final run reproduced 0.7802 F1.

**In a later audit**, we counted the inputs Gemini actually passed to HGB. Baseline, cleaning and outlier treatment used **23, 24 and 37** inputs, correcting the early report's 40, 40 and 48. We also checked Gemini's claim that class balancing always hurt. It improved validation F1 in 6 of 12 matched random forest comparisons. These checks changed our interpretation of the results. The saved predictions stayed the same.

**What our results can tell us.** We tested each stage on the same 16,259 games so we could compare scores directly. The models used information available after release to predict whether SteamSpy’s estimate had reached 50,000 owners. We don’t know how well they would predict success before launch.

Even an old review can show hours played after our March 13, 2025 cutoff. For 1,409 test games, at least one reviewer played after that date. We don’t know whether this affected F1.

As a separate check, we randomly shuffled the training labels and retrained the model we built with Claude. As expected, it lost its ability to identify successful games. In all six trials, it ranked successful games above unsuccessful ones less often than we’d expect by chance. We couldn’t explain why.

[Claude error counts](claude/stage5_error_breakdown.csv) · [Claude checks](claude/stage5_sanity_checks.json) · [Gemini test results](gemini/stage6_final_evaluation.json) · [Independent audit and reproduction instructions](gemini_audit.md)

## 5. Cross-critique

Claude Opus 5.5 reviewed Gemini’s report and Gemini 3 Flash Preview reviewed Claude’s. Each worked in a fresh session. Our first review grouped their claims as follows.

| | Valid and new | Already found | Wrong or overstated |
|---|---:|---:|---:|
| Claude on Gemini's pipeline | 8 | 4 | 5 |
| Gemini on Claude's pipeline | 0 | 3 | 5 |

These are initial counts. The [detailed review](cross_critique.md) qualifies several verdicts. For example, the first pass counted Gemini’s separate recommendation files as a new finding. The [prompt index](../prompts/README.md) already distinguished those files from the original conversation logs.

Claude flagged Gemini’s untuned cutoff and redundant scaled features. Gemini mainly revisited limitations already documented in Claude’s report. Both made mistakes about data preparation. The reports differed in how much evidence they included, so these counts cannot establish which model is stronger.

[Full verdicts and evidence](cross_critique.md)
