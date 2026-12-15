"""Stage 3: Data Transformation.

Applies Step 3 from Phase One (leak-free):
- Date features
- Review aggregation (filtered by snapshot date)
- Log features
- Normalized features (leak-free)
- Categorical encoding (leak-free)
"""

import pandas as pd
from steam_success import config, evaluate, prep
from steam_success.gemini import common

def run():
    print("Running Stage 3: Transformation...")
    
    # 1. Load raw data
    raw_games = prep.load_games(parse_lists=True)
    reviews = prep.load_reviews()
    
    # 2. Apply cleaning and outliers (Steps 1 & 2)
    games = prep.clean_games(raw_games)
    games = prep.add_label(games)
    
    train_df, test_df = evaluate.split(games)
    train_df, test_df = common.treat_outliers_leak_free(train_df, test_df)
    
    # 3. Transformation (Step 3)
    # 3a. Date features (No leakage)
    train_df = prep.add_date_features(train_df)
    test_df = prep.add_date_features(test_df)
    
    # 3b. Review aggregation (Improvement: filter by snapshot date)
    reviews = prep.clean_reviews(reviews)
    # Filter reviews created AFTER the snapshot date to prevent future-knowledge leakage
    reviews = reviews[reviews.timestamp_created_dt <= config.SNAPSHOT_DATE].copy()
    
    rv_agg = prep.aggregate_reviews(reviews)
    train_df = prep.join_reviews(train_df, rv_agg)
    test_df = prep.join_reviews(test_df, rv_agg)
    
    # 3c. Log features (No leakage)
    train_df = prep.add_log_features(train_df)
    test_df = prep.add_log_features(test_df)
    
    # 3d. Normalized features (Leak-free)
    train_df, test_df = common.add_normalized_features_leak_free(train_df, test_df)
    
    # 3e. Categorical encoding (Leak-free)
    train_df, test_df = common.encode_categoricals_leak_free(train_df, test_df)
    
    # 4. Prepare datasets
    X_train, y_train, X_test, y_test = common.prepare_datasets(train_df, test_df)
    
    # 5. Train and Evaluate
    scores = common.run_experiment(X_train, y_train, X_test, y_test)
    
    # 6. Log results
    common.log_improvement("Transformation", scores["f1"])
    return scores["f1"]

if __name__ == "__main__":
    run()
