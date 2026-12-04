# Data

Raw files are too large for GitHub (~470 MB + ~670 MB) and are git-ignored. Download them with:

```bash
uv run steam-download
```

| File | Source | Size | Shape |
|---|---|---|---|
| `raw/kaggle/games_march2025_full.csv` | Kaggle, [artermiloff/steam-games-dataset](https://www.kaggle.com/datasets/artermiloff/steam-games-dataset) (public, no login needed via `kagglehub`) | 471 MB | 94,948 × 47 |
| `raw/kaggle/games_march2025_cleaned.csv` | same, the dataset author's own cleaned version (used only for comparison) | 469 MB | |
| `raw/zenodo/reviews.csv` | Zenodo, [Steam Dataset 2025, record 17266923](https://zenodo.org/records/17266923), from `steam_dataset_2025_csv_package_v1.zip` | 670 MB | 1,048,148 × 23 |

## Generated (committed)

| File | Produced by | Contents |
|---|---|---|
| `processed/games_prepared.parquet` | `uv run steam-phase1` or notebook 01 | 81,292 games × 197 columns, Phase One prepared table, label `success` |
| `processed/reviews_by_appid.parquet` | same | per-game aggregates of the Zenodo reviews (`rv_*`) |
| `splits/test_appids.csv` | same | **fixed held-out test set** (20%, stratified, seed 42), 16,259 appids. Use it for every comparison. |

Do **not** use `estimated_owners`, `owners_low`, `owners_high`, `owners_mid`, `owners_bin` as features: they are the label.
