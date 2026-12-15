# COMP 333: Predicting Steam Video Game Success

An LLM-assisted data science pipeline that predicts whether a Steam game is **successful**,
meaning its estimated owners are **≥ 50,000**. This is binary classification: 12,221 successful (15.03%)
vs. 69,071 unsuccessful games.

| | |
|---|---|
| **Team** | Muhammad-Huzaifa Mirza (40281895) · Amil Rumbolt (40307422) · Omar Morsi (40236376) · Khaled Chawa (40268590) · Harout Ishkhanian (40301136) · Nicolas Sorescu (40312759) |
| **Topic** | Video game success prediction from Steam data |
| **Main metric** | Binary F1 on the *successful* class, on the fixed test set `data/splits/test_appids.csv` |
| **Pipeline assistants** | Claude Opus 5.5 (Claude Code) · Gemini 3 Flash Preview (Gemini CLI) |
| **Direct prediction chats** | Claude Sonnet 5.5 · Gemini “Deeper analysis” (Neon, High) |
| **Colab** | _TODO: link_ |
| **Slides** | `slides.pdf` (_TODO_) |
| **Due** | December 18, 9:00 am |

## Data
- **Steam Games**: Kaggle [artermiloff/steam-games-dataset](https://www.kaggle.com/datasets/artermiloff/steam-games-dataset), `games_march2025_full.csv` (94,948 × 47)
- **Steam Dataset 2025**: Zenodo [record 17266923](https://zenodo.org/records/17266923), `reviews.csv` (1,048,148 × 23)

The two datasets are joined on `appid` (1 game : N reviews; reviews are aggregated per game and LEFT JOINed). See [`data/README.md`](data/README.md).

## Quick start (uses [uv](https://docs.astral.sh/uv/))
```bash
uv sync                      # create .venv and install the project and its dependencies (+ jupyter dev group)
uv run steam-download        # download both raw datasets into data/raw/ (~1.1 GB, no Kaggle login needed)
uv run steam-phase1          # rebuild data/processed/games_prepared.parquet (~15 s)
uv run jupyter lab           # open notebooks/
```
Add a dependency with `uv add <pkg>` (or `uv add --dev <pkg>`). Don't use `pip install`.

## Repository layout
```
README.md
pyproject.toml / uv.lock     uv-managed project + lockfile
src/steam_success/           reusable code (also imported by the notebooks)
  config.py                  paths, label threshold, snapshot date, seed, metric
  download.py                `steam-download`: Kaggle + Zenodo
  prep.py                    Phase One cleaning, outliers, transformation, encoding (one function per step)
  integration.py             key / functional-dependency / inclusion-dependency checks
  evaluate.py                fixed test split + F1 scoring + improvement-table rows (Phase Two)
  pipeline.py                `steam-phase1`: runs all of prep.py end to end
data/                        raw (git-ignored, downloaded), processed parquet, fixed test split
notebooks/
  01_phase1_data_preparation.ipynb   Phase One data integration, analysis, and preparation
  02_final_pipeline_colab.ipynb      skeleton of the final Colab notebook (one section per stage)
prompts/                     original conversations indexed by stage and assistant in prompts/README.md
results/                     figures, validation checks, improvement table, comparisons
scripts/build_notebooks.py   regenerates the notebooks
docs/                        course requirements PDF, Phase One report PDF, ERD
slides.pdf                   (TODO)
```

## Phase One data preparation

The Phase One notebook walks through the methods described in the report. It checks how the two
datasets fit together, cleans missing values, handles outliers, and aggregates reviews by game.
It also generates the exploratory figures and saves the labeled game data for Phase Two.
[Phase One notebook](notebooks/01_phase1_data_preparation.ipynb) · [Phase One report](docs/phase1_report.pdf)

## Phase Two results

On the same 16,259 test games, the Claude-assisted classifier scored **0.7940 F1** and the Gemini-assisted classifier scored **0.7802 F1**. The first found 126 more successful games and made 115 more false alarms. Both gained the most from transformation.

- [Stage-by-stage comparison](results/llm_comparison.md) covers our requests, the assistants' proposals, the changes we made and how we checked them.
- The [conversation index](prompts/README.md) links to the original exchanges for each stage.
- [Improvement table](results/improvement_table.csv) gives the three preparation scores relative to the Claude pipeline's raw baseline. The [results index](results/README.md) links to both experiments.
- [Direct prediction experiment](prompts/05_direct_llm_prediction/README.md) compares the chat responses with the trained models on the same 300 held-out games. Use the [sample scores](results/pipeline_vs_direct_llm.csv) for this comparison. Only the trained models scored all 16,259 games.

### Remaining deliverables
- [ ] Dataset-awareness check (does each LLM already know the dataset?) + verification process
- [ ] Run the agreed pipeline in Colab, score the baseline, final model and saved chat predictions on the same 300 games, and share with the instructor and TAs.
- [ ] Slides (~8 slides, 10 min), exported to `slides.pdf`

**Leakage notes:** never use `estimated_owners` / `owners_*` as features. Fit scalers and encoders on the training split only.
Review counts (`positive`, `negative`, `recommendations`, `num_reviews_total`) correlate with estimated ownership
in this dataset. We could not verify whether SteamSpy uses review counts to estimate ownership.
