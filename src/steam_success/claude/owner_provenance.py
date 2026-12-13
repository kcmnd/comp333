"""Are the ownership estimates in OUR dataset derived from review counts?  (empirical part)

Documentary evidence is in results/claude/stage3_popularity_findings.md. This module only
tests what the data itself can show, on the TRAINING split (labelled rows, cleaned state):

1. Is owners_bin a function of the review count?  If the label were computed as
   reviews x constant (a "Boxleiter" multiplier), games with the same review count would
   all fall in the same bin. We measure how many bins a narrow review-count band spans.
2. Implied owners-per-review ratio: constant under a fixed multiplier; we report its spread.
3. Rank agreement (Spearman) of owners_low with review count, peak CCU, recommendations.
4. Monotonicity: share of game pairs where the game with more reviews has the LOWER bin.
5. What SteamSpy's own failure looks like: the scraper writes positive = negative = 0,
   peak_ccu = 0 and owners "0 - 0" when SteamSpy returns nothing (SteamGamesScraper.py,
   AddSteamSpyData). We check that the "0 - 0" rows match that signature.

    uv run python -m steam_success.claude.owner_provenance
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from steam_success import evaluate, prep
from steam_success.claude import common as C


def run() -> dict:
    raw = C.load_raw_games()
    out: dict = {}

    # 5. "0 - 0" rows vs the scraper's SteamSpy-failure defaults
    z = raw[raw.estimated_owners.eq("0 - 0")]
    steamspy_defaults = z.positive.eq(0) & z.negative.eq(0) & z.peak_ccu.eq(0) & \
        z.average_playtime_forever.eq(0) & z.tags.str.len().eq(0)
    out["zero_owner_rows"] = len(z)
    out["zero_owner_rows_with_all_steamspy_defaults"] = int(steamspy_defaults.sum())
    lab = raw[raw.estimated_owners.ne("0 - 0")]
    out["labelled_rows_with_all_steamspy_defaults"] = int(
        (lab.positive.eq(0) & lab.negative.eq(0) & lab.peak_ccu.eq(0) & lab.tags.str.len().eq(0)).sum())

    # training split only from here on
    g = prep.add_label(prep.clean_games(raw))
    g, _ = evaluate.split(g)
    reviews = (g.positive + g.negative).astype(float)

    # 1. bins spanned by narrow review bands
    bands = [(10, 12), (50, 55), (100, 110), (200, 220), (500, 550), (1000, 1100), (5000, 5500)]
    rows = []
    for lo, hi in bands:
        s = g[(reviews >= lo) & (reviews < hi)]
        vc = s.estimated_owners.value_counts(normalize=True)
        rows.append({"reviews_band": f"[{lo}, {hi})", "games": len(s), "distinct_owner_bins": s.owners_bin.nunique(),
                     "modal_bin": vc.index[0], "modal_bin_share": round(vc.iloc[0], 3),
                     "pct_successful": round(100 * s.success.mean(), 1),
                     "bins_lo_hi": f"{s.owners_bin.min()}-{s.owners_bin.max()}"})
    out["bands"] = pd.DataFrame(rows)

    # 2. implied owners per review (bin midpoint / reviews), games with >= 100 reviews, bins >= 2
    s = g[(reviews >= 100) & (g.owners_bin >= 2)]
    ratio = s.owners_mid / (s.positive + s.negative)
    out["owners_per_review_quantiles"] = ratio.quantile([0.05, 0.25, 0.5, 0.75, 0.95]).round(1).to_dict()
    out["owners_per_review_n"] = len(s)

    # 3. rank correlations with owners_low
    sp = {}
    for c, x in {"positive+negative": reviews, "num_reviews_total": g.num_reviews_total,
                 "recommendations": g.recommendations, "peak_ccu": g.peak_ccu,
                 "average_playtime_forever": g.average_playtime_forever, "price": g.price,
                 "achievements": g.achievements}.items():
        sp[c] = round(spearmanr(x, g.owners_low).statistic, 3)
    out["spearman_with_owners_low"] = sp

    # 4. monotonicity violations among random pairs with clearly different review counts
    rng = np.random.default_rng(C.SEED)
    i, j = rng.integers(0, len(g), 200_000), rng.integers(0, len(g), 200_000)
    r_i, r_j = reviews.to_numpy()[i], reviews.to_numpy()[j]
    b_i, b_j = g.owners_bin.to_numpy()[i], g.owners_bin.to_numpy()[j]
    clear = (r_i >= 2 * r_j) & (r_j >= 10)  # i has at least twice the reviews of j
    out["pairs_i_has_2x_reviews"] = int(clear.sum())
    out["pct_lower_bin_despite_2x_reviews"] = round(100 * (b_i[clear] < b_j[clear]).mean(), 2)
    out["pct_same_bin_despite_2x_reviews"] = round(100 * (b_i[clear] == b_j[clear]).mean(), 2)
    return out


def write(out: dict, path=C.RESULTS_DIR / "owner_provenance_checks.md") -> None:
    lines = ["# Empirical checks: owner estimates vs review counts (training split)", ""]
    lines.append(f"- `\"0 - 0\"` rows: {out['zero_owner_rows']:,}; of these, "
                 f"{out['zero_owner_rows_with_all_steamspy_defaults']:,} have *every* SteamSpy field at the "
                 f"scraper's failure default (positive = negative = peak_ccu = playtime = 0, no tags).")
    lines.append(f"- Labelled rows with that same all-default signature: {out['labelled_rows_with_all_steamspy_defaults']:,}.")
    lines += ["", "## 1. Owner bins spanned by narrow review-count bands", "",
              "```", out["bands"].to_string(index=False), "```", "",
              "## 2. Implied owners per review (bin midpoint / reviews; >= 100 reviews, owners >= 50k)", "",
              f"n = {out['owners_per_review_n']:,}; quantiles: {out['owners_per_review_quantiles']}", "",
              "## 3. Spearman rank correlation with owners_low", "",
              "```", pd.Series(out["spearman_with_owners_low"]).to_frame("rho").to_string(), "```", "",
              "## 4. Monotonicity", "",
              f"Of {out['pairs_i_has_2x_reviews']:,} random game pairs where one game has at least twice the reviews "
              f"of the other (and >= 10), the game with more reviews is in a LOWER owner bin in "
              f"{out['pct_lower_bin_despite_2x_reviews']}% of pairs and the SAME bin in "
              f"{out['pct_same_bin_despite_2x_reviews']}%."]
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    o = run()
    write(o)
    print((C.RESULTS_DIR / "owner_provenance_checks.md").read_text())
