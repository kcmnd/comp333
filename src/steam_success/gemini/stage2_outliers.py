"""Stage 2: Outlier Treatment.

Applies Phase One outlier treatment (leak-free) on top of cleaned data
and measures the F1 score.
"""

from steam_success import config, evaluate, prep
from steam_success.gemini import common

def run():
    print("Running Stage 2: Outliers...")
    
    # 1. Load raw games
    raw_games = prep.load_games(parse_lists=True)
    
    # 2. Apply cleaning (Step 1)
    games = prep.clean_games(raw_games)
    
    # 3. Add label
    games = prep.add_label(games)
    
    # 4. Split using the fixed test appids
    train_df, test_df = evaluate.split(games)
    
    # 5. Apply leak-free outlier treatment (Step 2)
    train_df, test_df = common.treat_outliers_leak_free(train_df, test_df)
    
    # 6. Prepare datasets
    X_train, y_train, X_test, y_test = common.prepare_datasets(train_df, test_df)
    
    # 7. Train and Evaluate
    scores = common.run_experiment(X_train, y_train, X_test, y_test)
    
    # 8. Log results
    common.log_improvement("Outliers", scores["f1"])
    return scores["f1"]

if __name__ == "__main__":
    run()
