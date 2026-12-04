"""Project-wide paths and constants (single source of truth)."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
RAW_KAGGLE_DIR = DATA_DIR / "raw" / "kaggle"
RAW_ZENODO_DIR = DATA_DIR / "raw" / "zenodo"
PROCESSED_DIR = DATA_DIR / "processed"
SPLITS_DIR = DATA_DIR / "splits"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

# Raw inputs
GAMES_CSV = RAW_KAGGLE_DIR / "games_march2025_full.csv"
REVIEWS_CSV = RAW_ZENODO_DIR / "reviews.csv"

# Outputs
GAMES_PREPARED = PROCESSED_DIR / "games_prepared.parquet"
REVIEWS_AGG = PROCESSED_DIR / "reviews_by_appid.parquet"
TEST_APPIDS = SPLITS_DIR / "test_appids.csv"

# Sources
KAGGLE_DATASET = "artermiloff/steam-games-dataset"  # games_march2025_full.csv
ZENODO_RECORD = "17266923"  # Steam Dataset 2025 (reviews.csv)
ZENODO_CSV_PACKAGE = "steam_dataset_2025_csv_package_v1.zip"

# Task definition (Phase One)
SNAPSHOT_DATE = pd.Timestamp("2025-03-13")  # Kaggle "march 2025" scrape date
SUCCESS_THRESHOLD = 50_000  # successful <=> owners_low >= 50,000
RECENT_RELEASE_DAYS = 90
PLAYTIME_CAP_MINUTES = 100_000
PRICE_EXTREME_USD = 200
UINT32_OVERFLOW = 2**32 - 1

# Evaluation (Phase Two) -- the one metric used for every comparison
RANDOM_STATE = 42
TEST_SIZE = 0.20
MAIN_METRIC = "f1"  # binary F1, positive class = successful (1)
