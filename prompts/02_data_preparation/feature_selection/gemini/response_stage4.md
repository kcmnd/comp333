# Simulated Gemini Response Summary (Generated)

## 1. Redundancy Reduction
Tree-based models like `HistGradientBoostingClassifier` are invariant to monotonic transformations. The redundant scalings (`mm_*`, `z_*`, `dec_*`) should be dropped. I recommend keeping the winsorized versions (`*_w`) or the log-transformed versions for skewed count data.

## 2. High-Importance Features
Based on domain knowledge:
- `log_num_reviews_total` and `num_reviews_total_w` (Primary proxy for owners).
- `log_peak_ccu` (Indicator of player engagement).
- `age_days` (Time on market).
- `genre_indie`, `genre_action` (Baseline success rates vary significantly by genre).
- `rv_pct_up` (Steam rating).

## 3. Recommended Automated Method
Use **Permutation Importance** with `scoring="f1"`. This method is model-agnostic and directly measures the impact of each feature on our target metric by shuffling its values and observing the drop in F1.

## 4. Implementation Snippet
```python
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance
from sklearn.ensemble import HistGradientBoostingClassifier

def select_features_gemini(X_train, y_train):
    # Drop known redundant scalings
    to_drop = [c for c in X_train.columns if any(c.startswith(p) for p in ['mm_', 'z_', 'dec_'])]
    X_reduced = X_train.drop(columns=to_drop)
    
    # Internal split for leak-free selection
    X_sub_tr, X_sub_val, y_sub_tr, y_sub_val = train_test_split(
        X_reduced, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    # Fit proxy model on internal training subset
    clf = HistGradientBoostingClassifier(categorical_features="from_dtype", random_state=42)
    clf.fit(X_sub_tr, y_sub_tr)
    
    # Calculate permutation importance on internal validation subset
    perm_importance = permutation_importance(
        clf, X_sub_val, y_sub_val, n_repeats=5, random_state=42, scoring='f1', n_jobs=-1
    )
    
    # Keep features with positive mean importance
    selected = X_reduced.columns[perm_importance.importances_mean > 0].tolist()
    
    # Fallback to avoid empty feature set
    if not selected:
        selected = X_reduced.columns.tolist()
        
    return selected
```

## 5. Safe-to-Keep List
If automated selection is too aggressive, ensure these are kept: `log_num_reviews_total`, `peak_ccu_w`, `price_w`, `age_days`, `genre_indie`, `rv_pct_up`.
