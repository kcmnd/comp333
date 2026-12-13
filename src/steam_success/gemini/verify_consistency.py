import pandas as pd
from steam_success import config, evaluate, prep
from steam_success.gemini import common

def check():
    raw_games = prep.load_games(parse_lists=True)
    games_baseline = raw_games[raw_games.estimated_owners.ne("0 - 0")].copy()
    games_baseline = prep.add_label(games_baseline)
    train_b, test_b = evaluate.split(games_baseline)
    
    games_cleaned = prep.clean_games(raw_games)
    games_cleaned = prep.add_label(games_cleaned)
    train_c, test_c = evaluate.split(games_cleaned)
    
    print(f"Baseline: Train={len(train_b)}, Test={len(test_b)}")
    print(f"Cleaning: Train={len(train_c)}, Test={len(test_c)}")
    
    # Check if appids match
    b_test_ids = set(test_b.appid)
    c_test_ids = set(test_c.appid)
    print(f"Test AppID sets match: {b_test_ids == c_test_ids}")
    
    # Check if labels match
    merged = test_b[["appid", "success"]].merge(test_c[["appid", "success"]], on="appid", suffixes=("_b", "_c"))
    print(f"Labels match: {merged.success_b.equals(merged.success_c)}")

if __name__ == "__main__":
    check()
