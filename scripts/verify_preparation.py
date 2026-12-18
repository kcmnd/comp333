"""Reproduce the before-and-after checks in prompts/README.md without training models."""

import numpy as np
import pandas as pd

from steam_success import config
from steam_success.claude.stage1_cleaning import recover_review_counts
from steam_success.claude.stage3_feature_selection import CORR_MAX

FEATURES = config.PROCESSED_DIR / "claude/final_features.parquet"
SELECTION = config.RESULTS_DIR / "claude/stage3_selected_A_all.csv"
FILTER = config.RESULTS_DIR / "claude/stage3_filter_A_all.csv"


def check_inputs():
    """List all missing inputs before reading any data. Never download files."""
    instructions = []
    if not config.GAMES_CSV.is_file():
        instructions.extend([
            f"Missing game listings: {config.GAMES_CSV}",
            "To download the Kaggle data, run this from the repository root:",
            '  uv run python -c "from steam_success.download import download_kaggle; download_kaggle()"',
            f"Or download {config.GAMES_CSV.name} from https://www.kaggle.com/datasets/{config.KAGGLE_DATASET}",
            f"and place it in {config.GAMES_CSV.parent}/",
        ])
    saved = (config.GAMES_PREPARED, config.TEST_APPIDS, FEATURES, SELECTION, FILTER)
    missing = [path.relative_to(config.ROOT) for path in saved if not path.is_file()]
    if missing:
        instructions.append("Restore these missing repository files from the project root:")
        instructions.extend(f"  git restore -- {path}" for path in missing)
    if instructions:
        instructions.append("Then rerun: uv run --offline python scripts/verify_preparation.py")
        raise SystemExit("\n".join(instructions))


def check(condition, message):
    if not condition:
        raise ValueError(f"Failed check: {message.split(':', 1)[0]}")
    print(f"PASS  {message}")


def check_phase_one(raw):
    columns = ["appid", "num_reviews_total", "average_playtime_forever", "log_num_reviews_total"]
    prepared = pd.read_parquet(config.GAMES_PREPARED, columns=columns).set_index("appid")
    labeled = raw.loc[raw.estimated_owners.ne("0 - 0")]
    check(raw.index.is_unique and prepared.index.is_unique and not raw.index.hasnans
          and labeled.index.sort_values().equals(prepared.index.sort_values()),
          f"Game IDs: matched all {len(labeled):,} labeled games by appid. "
          f"Excluded {len(raw) - len(labeled):,} unknown ownership estimates.")
    before = labeled.loc[prepared.index]

    missing = before.num_reviews_total.eq(-1)
    expected = before.num_reviews_total.mask(missing, before.positive + before.negative)
    totals = prepared.num_reviews_total
    check(totals.eq(expected).all() and totals.ge(0).all(),
          f"Review totals: {missing.sum():,} missing (-1) before, {totals.eq(-1).sum():,} after. "
          "Rebuilt totals equal positive + negative. Other totals are unchanged.")

    cap = config.PLAYTIME_CAP_MINUTES
    old = before.average_playtime_forever
    new = prepared.average_playtime_forever
    check(new.eq(old.clip(upper=cap)).all(),
          f"Average playtime above {cap:,} minutes: {old.gt(cap).sum():,} before, "
          f"{new.gt(cap).sum():,} after. Only the {new.ne(old).sum():,} capped values changed.")

    logged = prepared.log_num_reviews_total
    check(np.allclose(logged, np.log1p(totals), rtol=1e-10, atol=1e-12),
          f"Log transform: verified log(1 + total) for every game. Skewness {totals.skew():.2f} before, "
          f"{logged.skew():.2f} after.")
    return before.assign(num_reviews_total=totals)


def check_selection(labeled):
    features = pd.read_parquet(FEATURES).set_index("appid")
    test_ids = pd.read_csv(config.TEST_APPIDS).appid
    train = labeled.loc[~labeled.index.isin(test_ids)]
    selected = pd.read_csv(SELECTION)
    names = selected.loc[selected.selected, "feature"]
    check(features.index.is_unique and test_ids.is_unique and names.is_unique
          and set(features.index) == set(labeled.index)
          and set(features.index[features.split.eq("test")]) == set(test_ids)
          and set(features.index[features.split.eq("train")]) == set(train.index)
          and set(features.columns) - {"split", "success"} == set(names),
          f"Feature table: matched the fixed split and {len(names)} selected inputs. "
          f"Using only the {len(train):,} training games for correlations.")

    # Phase One totals are already checked above. Recovery only changes games
    # with a positive total and no breakdown, so a rebuilt zero stays zero.
    recovered, _ = recover_review_counts(train)
    pair = np.log1p(recovered[["num_reviews_total", "positive"]])
    pair = pair.clip(pair.quantile(0.01), pair.quantile(0.99), axis=1)
    # Standardization preserves ranks.
    rho = abs(pair.corr(method="spearman").iloc[0, 1])
    report = pd.read_csv(FILTER).set_index("feature")
    dropped, kept = "log_num_reviews_total", "log_positive"
    check(rho >= CORR_MAX and report.at[dropped, "reason"] == f"|rho|={rho:.3f} with {kept}"
          and report.at[dropped, "kept_instead"] == kept
          and dropped not in features and kept in features,
          f"Before selection: absolute Spearman correlation {rho:.3f}. "
          f"The filter dropped {dropped} and kept {kept}.")

    corr = features.loc[train.index, names].corr(method="spearman").abs()
    pairs = corr.to_numpy()[np.triu_indices(len(names), k=1)]
    check(np.isfinite(pairs).all() and pairs.max() < CORR_MAX,
          f"After selection: largest absolute Spearman correlation across "
          f"{len(pairs):,} input pairs is {pairs.max():.3f} (cutoff {CORR_MAX}).")


def main():
    check_inputs()
    columns = ["appid", "estimated_owners", "positive", "negative", "num_reviews_total",
               "pct_pos_total", "average_playtime_forever"]
    games = pd.read_csv(config.GAMES_CSV, usecols=columns).set_index("appid")
    check_selection(check_phase_one(games))


if __name__ == "__main__":
    main()
