"""Data-integration checks from Phase One: keys, functional and inclusion dependencies."""

from __future__ import annotations

import pandas as pd


def is_key(df: pd.DataFrame, cols: str | list[str]) -> bool:
    cols = [cols] if isinstance(cols, str) else cols
    return not df.duplicated(subset=cols).any() and not df[cols].isna().any().any()


def fd_violations(df: pd.DataFrame, lhs: str | list[str], rhs: str) -> int:
    """Number of LHS values that map to more than one RHS value (0 => FD holds)."""
    lhs = [lhs] if isinstance(lhs, str) else lhs
    sub = df[lhs + [rhs]].dropna(subset=lhs).astype(str)
    return int(sub.groupby(lhs)[rhs].nunique().gt(1).sum())


def fd_report(df: pd.DataFrame, fds: list[tuple]) -> pd.DataFrame:
    rows = [{"fd": f"{lhs} -> {rhs}", "violating_lhs_values": fd_violations(df, lhs, rhs)} for lhs, rhs in fds]
    out = pd.DataFrame(rows)
    out["holds"] = out.violating_lhs_values.eq(0)
    return out


# Steam API language codes (reviews.csv) -> store language names (supported_languages)
STEAM_LANG = {
    "english": "English", "french": "French", "german": "German", "italian": "Italian",
    "spanish": "Spanish - Spain", "latam": "Spanish - Latin America", "brazilian": "Portuguese - Brazil",
    "portuguese": "Portuguese - Portugal", "russian": "Russian", "polish": "Polish", "czech": "Czech",
    "dutch": "Dutch", "danish": "Danish", "finnish": "Finnish", "norwegian": "Norwegian",
    "swedish": "Swedish", "hungarian": "Hungarian", "romanian": "Romanian", "turkish": "Turkish",
    "greek": "Greek", "bulgarian": "Bulgarian", "ukrainian": "Ukrainian", "thai": "Thai",
    "vietnamese": "Vietnamese", "japanese": "Japanese", "koreana": "Korean", "schinese": "Simplified Chinese",
    "tchinese": "Traditional Chinese", "indonesian": "Indonesian", "arabic": "Arabic",
}


def language_inclusion(reviews: pd.DataFrame, games: pd.DataFrame) -> pd.Series:
    """Check review.language ⊆ game.supported_languages (expected to be violated).

    `games.supported_languages` must be parsed lists. Returns counts of reviews
    that are inside / outside the game's supported languages.
    """
    langs = games.set_index("appid").supported_languages.map(set)
    r = reviews[["appid", "language"]].merge(langs.rename("supported"), left_on="appid", right_index=True)
    mapped = r.language.map(STEAM_LANG)
    inside = [m in s for m, s in zip(mapped, r.supported)]
    res = pd.Series(inside).map({True: "in supported_languages", False: "NOT in supported_languages"})
    res[mapped.isna().to_numpy()] = "unmapped language code"
    return res.value_counts()
