"""Stage 0 -- Baseline: a model trained on the collected data BEFORE any preparation.

What "before any preparation" means here (decision, see results/claude/REPORT.md):

* rows   -- every row of the raw Kaggle file whose label can be computed by the naive
            rule owners_low >= 50,000. The 13,656 ``"0 - 0"`` rows therefore enter the
            training split labelled 0 (a naive analyst would do exactly this; removing
            them is a *cleaning* decision, so its effect is measured in stage 1).
* columns -- the 23 numeric/boolean columns of the raw file, untouched (-1 / 0 placeholders,
            uint32-free, unscaled). Text, list, URL and date columns need transformation
            before any model can use them, so they are not in the baseline.
* reviews.csv is not joined: it is 1 game : N reviews and can only be joined after
            aggregation (a transformation), so it enters in stage 2.
* the same fixed test appids and ``evaluate.scores`` are used; all test appids are in the
  raw file with an identical label (checked below).
"""

from __future__ import annotations

import pandas as pd

from steam_success import evaluate
from steam_success.claude import common as C

RAW_DROP = {"estimated_owners"}


def build(raw: pd.DataFrame | None = None) -> C.StageData:
    raw = C.load_raw_games() if raw is None else raw
    df = raw.copy()
    df["success"] = C.label(df)
    for c in ("windows", "mac", "linux"):
        df[c] = df[c].astype("int8")
    cols = [c for c in raw.columns
            if c not in C.ID_COLS | RAW_DROP and raw[c].dtype.kind in "biuf"
            and c not in ("n_screenshots", "n_movies", "n_package_subs", "len_about", "len_short_desc")]
    train, test = evaluate.split(df)
    data = C.StageData("baseline", train.reset_index(drop=True), test.reset_index(drop=True),
                       lambda: C.ColumnsFeaturizer(cols),
                       notes=f"raw numeric columns ({len(cols)}), '0 - 0' rows kept and labelled 0")
    data.meta["feature_cols"] = cols
    return data


def check_labels(data: C.StageData) -> None:
    """The fixed test labels must equal the Phase One prepared table's labels."""
    from steam_success import config
    prepared = pd.read_parquet(config.GAMES_PREPARED, columns=["appid", "success"])
    m = data.test[["appid", "success"]].merge(prepared, on="appid", suffixes=("", "_p1"))
    assert len(m) == len(data.test) and (m.success == m.success_p1).all(), "test labels differ from Phase One"


if __name__ == "__main__":
    d = build()
    check_labels(d)
    print(d.notes, d.train.shape, d.test.shape)
    for name in C.MODEL_NAMES:
        r = C.fit_test(d, name)
        print(name, {k: round(r[k], 4) for k in ("f1", "precision", "recall")})
