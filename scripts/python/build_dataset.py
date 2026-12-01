from pathlib import Path
import argparse

import pandas as pd

from build_targets import build_targets
from build_features import build_features
from filter_membership import filter_membership
from recover_tickers import recover_tickers
from filter_price_quality import filter_price_quality


PROCESSED_DIR = Path("data/processed")
MEMBERSHIP_PATH = Path("data/membership/sp500_membership.csv")
OUTPUT_DIR = Path("data/interim")

FEATURE_COLUMNS = [
    "return_1d",
    "return_5d",
    "return_10d",
    "return_20d",
    "relative_volume_20",
    "volatility_20",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--recover-tickers", action="store_true")
    args = parser.parse_args()

    paths = sorted(PROCESSED_DIR.glob("*.csv"))

    if not paths:
        raise ValueError("No processed price files found")

    prices = pd.concat(
        [pd.read_csv(path) for path in paths],
        ignore_index=True,
    )

    membership = pd.read_csv(MEMBERSHIP_PATH)

    quality_prices = filter_price_quality(prices)
    labeled = build_targets(quality_prices)
    featured = build_features(labeled)

    if args.recover_tickers:
        filtered = recover_tickers(featured, membership)
        output_path = OUTPUT_DIR / "modeling_dataset_recovered.csv"
    else:
        filtered = filter_membership(featured, membership)
        filtered["source_ticker"] = filtered["ticker"]
        filtered["ticker_recovered"] = False
        output_path = OUTPUT_DIR / "modeling_dataset.csv"

    modeling = filtered.dropna(
        subset=FEATURE_COLUMNS + ["target"]
    ).copy()

    modeling = modeling.sort_values(
        ["date", "ticker"]
    ).reset_index(drop=True)

    if modeling.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate modeling observations")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    modeling.to_csv(output_path, index=False)

    print("Ticker recovery enabled:", args.recover_tickers)
    print("Original rows:", len(prices))
    print("After membership filtering:", len(filtered))
    print("Modeling rows:", len(modeling))
    print("Modeling tickers:", modeling["ticker"].nunique())
    print("Recovered modeling rows:", modeling["ticker_recovered"].sum())
    print("Positive labels:", (modeling["target"] == 1).sum())
    print("Negative labels:", (modeling["target"] == 0).sum())
    print("Positive label rate:", modeling["target"].mean())
    print("Duplicate ticker-date rows:",
          modeling.duplicated(["ticker", "date"]).sum())
    print("Saved:", output_path)


if __name__ == "__main__":
    main()
