# Empirical checks: owner estimates vs review counts (training split)

- `"0 - 0"` rows: 13,656; of these, 13,656 have *every* SteamSpy field at the scraper's failure default (positive = negative = peak_ccu = playtime = 0, no tags).
- Labelled rows with that same all-default signature: 7,247.

## 1. Owner bins spanned by narrow review-count bands

```
reviews_band  games  distinct_owner_bins       modal_bin  modal_bin_share  pct_successful bins_lo_hi
    [10, 12)   2054                    6       0 - 20000            0.889             3.4        0-5
    [50, 55)    890                    6       0 - 20000            0.776             5.3        0-5
  [100, 110)    643                    6       0 - 20000            0.644             8.9        0-5
  [200, 220)    513                    7       0 - 20000            0.456            20.9        0-6
  [500, 550)    386                    6   20000 - 50000            0.321            53.4        0-5
[1000, 1100)    259                    7  50000 - 100000            0.320            75.7        0-6
[5000, 5500)     98                    5 200000 - 500000            0.531           100.0        2-6
```

## 2. Implied owners per review (bin midpoint / reviews; >= 100 reviews, owners >= 50k)

n = 8,283; quantiles: {0.05: 32.0, 0.25: 68.2, 0.5: 131.3, 0.75: 271.7, 0.95: 721.2}

## 3. Spearman rank correlation with owners_low

```
                            rho
positive+negative         0.588
num_reviews_total         0.558
recommendations           0.577
peak_ccu                  0.447
average_playtime_forever  0.462
price                     0.059
achievements              0.209
```

## 4. Monotonicity

Of 28,202 random game pairs where one game has at least twice the reviews of the other (and >= 10), the game with more reviews is in a LOWER owner bin in 6.56% of pairs and the SAME bin in 33.2%.
