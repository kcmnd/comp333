"""Stage 1: Data Cleaning.

Applies Phase One cleaning (handling nulls, disguised nulls, and presence flags)
and measures the F1 score.
"""

from steam_success import config, evaluate, prep
from steam_success.gemini import common

def run():
    print("Running Stage 1: Cleaning...")
    
    # 1. Load raw games
    raw_games = prep.load_games(parse_lists=True)
    
    # 2. Apply cleaning (Step 1 from Phase One)
    # This handles nulls, presence flags (metacritic, website, etc.),
    # and filters out games with missing class labels ("0 - 0" owners).
    games = prep.clean_games(raw_games)
    
    # 3. Add label
    games = prep.add_label(games)
    
    # 4. Split using the fixed test appids
    train_df, test_df = evaluate.split(games)
    
    # 5. Prepare datasets
    X_train, y_train, X_test, y_test = common.prepare_datasets(train_df, test_df)
    
    # 6. Train and Evaluate
    scores = common.run_experiment(X_train, y_train, X_test, y_test)
    
    # 7. Log results
    common.log_improvement("Cleaning", scores["f1"])
    return scores["f1"]

if __name__ == "__main__":
    run()
