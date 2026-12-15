"""Stage 0: Baseline Model.

Establishes the starting F1 score using minimally prepared data.
"""

import pandas as pd
from steam_success import config, evaluate, prep
from steam_success.gemini import common

def run():
    print("Running Stage 0: Baseline...")
    
    # 1. Load raw games
    # We use parse_lists=True to easily identify list/dict columns for exclusion
    raw_games = prep.load_games(parse_lists=True)
    
    # 2. Minimal filtering for labelling
    # Dropping "0 - 0" is strictly necessary to define the 'success' label.
    games = raw_games[raw_games.estimated_owners.ne("0 - 0")].copy()
    
    # 3. Add label
    games = prep.add_label(games)
    
    # 4. Split using the fixed test appids
    train_df, test_df = evaluate.split(games)
    
    # 5. Prepare datasets (learns categoricals/cardinality from train_df)
    X_train, y_train, X_test, y_test = common.prepare_datasets(train_df, test_df)
    
    # 6. Train and Evaluate
    scores = common.run_experiment(X_train, y_train, X_test, y_test)
    
    # 7. Log results
    common.log_improvement("Baseline", scores["f1"])
    return scores["f1"]

if __name__ == "__main__":
    run()
