from pathlib import Path

import pandas as pd


RULES_PATH = Path("data/membership/price_quality_rules.csv")


def filter_price_quality(df):
    rules = pd.read_csv(RULES_PATH)
    result = df.copy()
    result["date"] = pd.to_datetime(result["date"])

    if rules["ticker"].duplicated().any():
        raise ValueError("Duplicate price quality rules")

    original_count = len(result)

    for _, rule in rules.iterrows():
        ticker = rule["ticker"]
        action = rule["action"]
        before = len(result)

        if action == "exclude":
            result = result[result["ticker"] != ticker]

        elif action == "truncate":
            valid_from = pd.to_datetime(rule["valid_from"])

            if pd.isna(valid_from):
                raise ValueError(f"Missing cutoff date for {ticker}")

            result = result[
                (result["ticker"] != ticker)
                | (result["date"] >= valid_from)
            ]

        else:
            raise ValueError(f"Unknown quality action: {action}")

        print(f"{ticker}: {action}, removed {before - len(result)} rows")

    zero_volume = (result["volume"] == 0).sum()
    result = result[result["volume"] > 0].copy()

    print("Zero volume rows removed:", zero_volume)
    print("Total quality exclusions:", original_count - len(result))
    print("Observations after quality filtering:", len(result))

    return result.reset_index(drop=True)
