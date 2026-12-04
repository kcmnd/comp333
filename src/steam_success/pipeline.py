"""Run the full Phase One preparation and write data/processed/*.parquet.

    uv run steam-phase1
"""

from steam_success import config, evaluate, prep


def run(verbose: bool = True):
    log = print if verbose else (lambda *a, **k: None)

    games = prep.load_games()
    reviews = prep.load_reviews()
    log(f"raw games   {games.shape}   raw reviews {reviews.shape}")

    games = prep.clean_games(games)
    reviews = prep.clean_reviews(reviews)
    log(f"1. cleaning      games {games.shape}   reviews {reviews.shape}")

    games = prep.treat_outliers(games)
    log(f"2. outliers      games {games.shape}")

    games = prep.add_label(games)
    games = prep.add_date_features(games)
    rv_agg = prep.aggregate_reviews(reviews, games.appid)
    games = prep.join_reviews(games, rv_agg)
    games = prep.add_log_features(games)
    games = prep.add_normalized_features(games)
    games = prep.encode_categoricals(games)
    games = prep.finalize(games)
    log(f"3. transformation games {games.shape}  "
        f"success={int(games.success.sum()):,} ({games.success.mean():.2%})")

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    games.to_parquet(config.GAMES_PREPARED, index=False)
    rv_agg.to_parquet(config.REVIEWS_AGG, index=False)
    evaluate.make_test_split(games)
    log(f"wrote {config.GAMES_PREPARED.relative_to(config.ROOT)} "
        f"({config.GAMES_PREPARED.stat().st_size / 1e6:.1f} MB), "
        f"{config.REVIEWS_AGG.relative_to(config.ROOT)}, {config.TEST_APPIDS.relative_to(config.ROOT)}")
    return games


def main() -> None:
    run()


if __name__ == "__main__":
    main()
