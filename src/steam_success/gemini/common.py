"""Common utilities for Gemini Phase Two pipeline.

Provides a consistent experiment harness, categorical feature handling,
and leakage prevention.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from steam_success import config, evaluate, prep

def get_base_model(random_state: int = config.RANDOM_STATE) -> HistGradientBoostingClassifier:
    """Return a HistGradientBoostingClassifier configured for categorical support."""
    # We use 'categorical_features="from_dtype"' so it automatically picks up pandas 'category' columns.
    return HistGradientBoostingClassifier(
        random_state=random_state,
        categorical_features="from_dtype"
    )

def prepare_datasets(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """Prepare training and testing datasets for modelling.
    
    - Learn categories and cardinality from training data only.
    - Drop high-cardinality categoricals (>255) to satisfy HistGradientBoosting requirements.
    - Exclude target-derived and non-feature columns to prevent leakage.
    - Handle object, string, and categorical dtypes.
    """
    train_df = train_df.copy()
    test_df = test_df.copy()
    
    target = "success"
    # 1. Drop leakage and non-feature columns
    to_drop = [c for c in prep.LABEL_DERIVED if c in train_df and c != target]
    to_drop += [c for c in ["name", "release_date", "appid"] if c in train_df]
    to_drop += [c for c in prep.NON_FEATURE_COLS if c in train_df]
    
    # Also drop list/dict columns if they exist (HGB cannot handle them)
    complex_cols = [c for c in (prep.LIST_COLS + prep.DICT_COLS) if c in train_df]
    to_drop += complex_cols
    
    y_train = train_df[target]
    y_test = test_df[target]
    
    X_train = train_df.drop(columns=to_drop + [target])
    X_test = test_df.drop(columns=to_drop + [target])
    
    # 2. Handle categoricals
    # Identify categorical candidates: object, string, category
    cat_cols = X_train.select_dtypes(include=["object", "string", "category"]).columns
    
    dropped_high_cardinality = []
    
    for col in cat_cols:
        # Learn from non-null training values
        train_vals = X_train[col].dropna()
        cardinality = train_vals.nunique()
        
        if cardinality > 255:
            dropped_high_cardinality.append(f"{col} ({cardinality})")
            X_train = X_train.drop(columns=[col])
            X_test = X_test.drop(columns=[col])
            continue
            
        # Learn categories from training only
        categories = train_vals.unique()
        # Apply to both (test unseen values will become NaN/missing)
        X_train[col] = pd.Categorical(X_train[col], categories=categories)
        X_test[col] = pd.Categorical(X_test[col], categories=categories)
        
    if dropped_high_cardinality:
        print(f"Dropped high-cardinality categorical columns: {', '.join(dropped_high_cardinality)}")
        
    return X_train, y_train, X_test, y_test

def treat_outliers_leak_free(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply outlier treatment using training-derived thresholds to avoid leakage.
    
    - Clips average_playtime_forever at 100,000 minutes (constant).
    - Flags free games and extreme prices (constant).
    - Applies winsorization (1st/99th percentiles) learned from training data.
    """
    train_df = train_df.copy()
    test_df = test_df.copy()
    
    # 1. Constant-based capping (No leakage)
    for df in [train_df, test_df]:
        df["average_playtime_forever"] = df.average_playtime_forever.clip(upper=config.PLAYTIME_CAP_MINUTES)
        df["is_free"] = df.price.eq(0).astype("int8")
        df["price_extreme"] = df.price.ge(config.PRICE_EXTREME_USD).astype("int8")
        
    # 2. Data-dependent Winsorization (Learn from train, apply to test)
    for c in prep.WINSORIZE_COLS:
        if c in train_df:
            lo, hi = train_df[c].quantile([0.01, 0.99])
            train_df[f"{c}_w"] = train_df[c].clip(lo, hi)
            test_df[f"{c}_w"] = test_df[c].clip(lo, hi)
            
    return train_df, test_df

def add_normalized_features_leak_free(train_df: pd.DataFrame, test_df: pd.DataFrame, cols=prep.NORMALIZE_COLS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Min-max, z-score and decimal scaling learned from training split only."""
    train_df = train_df.copy()
    test_df = test_df.copy()
    for c in cols:
        if c not in train_df: continue
        s_train = train_df[c].astype(float)
        s_test = test_df[c].astype(float)
        base = c.removesuffix("_w")
        
        # Min-max
        min_val = s_train.min()
        max_val = s_train.max()
        if max_val > min_val:
            train_df[f"mm_{base}"] = (s_train - min_val) / (max_val - min_val)
            test_df[f"mm_{base}"] = (s_test - min_val) / (max_val - min_val)
        else:
            train_df[f"mm_{base}"] = 0.0
            test_df[f"mm_{base}"] = 0.0
            
        # Z-score
        mean_val = s_train.mean()
        std_val = s_train.std()
        if std_val > 0:
            train_df[f"z_{base}"] = (s_train - mean_val) / std_val
            test_df[f"z_{base}"] = (s_test - mean_val) / std_val
        else:
            train_df[f"z_{base}"] = 0.0
            test_df[f"z_{base}"] = 0.0
            
        # Decimal scaling
        max_abs = s_train.abs().max()
        j = int(np.ceil(np.log10(max_abs + 1e-12))) if max_abs > 0 else 0
        if max_abs / 10**j >= 1:
            j += 1
        train_df[f"dec_{base}"] = s_train / 10**j
        test_df[f"dec_{base}"] = s_test / 10**j
        
    return train_df, test_df

def encode_categoricals_leak_free(train_df: pd.DataFrame, test_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One-hot and frequency encoding learned from training split only."""
    train_df = train_df.copy()
    test_df = test_df.copy()
    
    # One-hot like encoding for lists
    configs = [
        ("genres", "genre", None),
        ("categories", "cat", 20),
        ("tags", "tag", 30),
    ]
    
    for col, prefix, top in configs:
        if col not in train_df: continue
        counts = train_df[col].explode().value_counts()
        keep = counts.index if top is None else counts.index[:top]
        
        for k in keep:
            col_name = f"{prefix}_{prep._slug(k)}"
            train_df[col_name] = train_df[col].map(lambda s, k=k: k in s).astype("int8")
            test_df[col_name] = test_df[col].map(lambda s, k=k: k in s).astype("int8")
            
    # Developer / Publisher
    for col in ("developers", "publishers"):
        if col not in train_df: continue
        primary_train = train_df[col].str[0]
        primary_test = test_df[col].str[0]
        stem = col.removesuffix("s")
        
        # Label Encoding (unseen = -1)
        codes, uniques = pd.factorize(primary_train)
        train_df[f"{stem}_le"] = codes.astype("int32")
        mapper = {val: i for i, val in enumerate(uniques)}
        test_df[f"{stem}_le"] = primary_test.map(mapper).fillna(-1).astype("int32")
        
        # Frequency Encoding
        freq_map = primary_train.value_counts()
        train_df[f"{stem}_freq"] = primary_train.map(freq_map).fillna(0).astype("int32")
        test_df[f"{stem}_freq"] = primary_test.map(freq_map).fillna(0).astype("int32")
        
    for c in ("windows", "mac", "linux"):
        if c in train_df:
            train_df[c] = train_df[c].astype("int8")
            test_df[c] = test_df[c].astype("int8")
            
    return train_df, test_df

def run_experiment(X_train: pd.DataFrame, y_train: pd.Series, 
                   X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, Any]:
    """Train the base model and evaluate on the provided test set."""
    model = get_base_model()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return evaluate.scores(y_test, y_pred)

def log_improvement(step: str, new_f1: float):
    """Record F1 improvement in the shared Gemini table."""
    path = config.RESULTS_DIR / "gemini" / "improvement_table.csv"
    
    # Load baseline or previous results
    if path.exists():
        df = pd.read_csv(path)
        baseline_f1 = df.iloc[0]["new_f1"] # The very first entry is the baseline
    else:
        # If this is the first entry (baseline), baseline_f1 = new_f1
        df = pd.DataFrame(columns=["step", "baseline_f1", "new_f1", "delta"])
        baseline_f1 = new_f1
        
    row = evaluate.improvement_row(step, baseline_f1, new_f1)
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(path, index=False)
    print(f"Recorded {step}: F1={new_f1:.4f} (Delta={row['delta']:.4f})")
