from pathlib import Path

import numpy as np
import pandas as pd

from build_targets import build_targets
from build_features import build_features
from filter_membership import filter_membership
from filter_price_quality import filter_price_quality
from build_expanded_features import (
    STOCK_FEATURES,
    MARKET_FEATURES,
    build_expanded_stock_features,
    build_market_features,
)


BASE_FEATURES = [
    "return_1d",
    "return_5d",
    "return_10d",
    "return_20d",
    "relative_volume_20",
    "volatility_20",
]

FEATURES = BASE_FEATURES + STOCK_FEATURES + MARKET_FEATURES

PROCESSED_DIR = Path("data/processed")
OUTPUT_DIR = Path("data/interim")
MEMBERSHIP_PATH = Path("data/membership/sp500_membership.csv")
CUTOFF = pd.Timestamp("2024-01-01")


def main():
    paths = sorted(PROCESSED_DIR.glob("*.csv"))

    prices = pd.concat(
        [pd.read_csv(path) for path in paths],
        ignore_index=True,
    )

    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices.loc[prices["date"] < CUTOFF].copy()

    print("Development price observations:", len(prices))

    membership = pd.read_csv(MEMBERSHIP_PATH)

    quality_prices = filter_price_quality(prices)
    labeled = build_targets(quality_prices)
    featured = build_features(labeled)
    featured = build_expanded_stock_features(featured)

    filtered = filter_membership(featured, membership)
    filtered = build_market_features(filtered)

    filtered["source_ticker"] = filtered["ticker"]
    filtered["ticker_recovered"] = False

    print("Membership observations:", len(filtered))

    missing = filtered[FEATURES].isna().sum()

    print("\nMissing observations by feature:")
    print(missing.to_string())

    filtered[FEATURES] = filtered[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    dataset = filtered.dropna(
        subset=FEATURES + ["target"]
    ).copy()

    dataset = dataset.sort_values(
        ["date", "ticker"]
    ).reset_index(drop=True)

    if dataset.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate ticker-date observations")

    if not np.isfinite(dataset[FEATURES].to_numpy()).all():
        raise ValueError("Nonfinite feature values")

    if not dataset["target"].isin([0, 1]).all():
        raise ValueError("Invalid target values")

    if dataset["date"].ge(CUTOFF).any():
        raise ValueError("Development cutoff violated")

    if len(FEATURES) != 30 or len(set(FEATURES)) != 30:
        raise ValueError("Incorrect feature count")

    dataset["target"] = dataset["target"].astype(int)

    columns = [
        "date",
        "ticker",
        "source_ticker",
        "ticker_recovered",
    ] + FEATURES + ["target"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output = OUTPUT_DIR / "modeling_dataset_expanded.csv"
    dataset[columns].to_csv(output, index=False)

    print("\nExpanded dataset summary:")
    print("Features:", len(FEATURES))
    print("Observations:", len(dataset))
    print("Unique tickers:", dataset["ticker"].nunique())
    print("Positive labels:", dataset["target"].sum())
    print("Positive rate:", dataset["target"].mean())
    print("First date:", dataset["date"].min())
    print("Last date:", dataset["date"].max())
    print("Duplicate observations:", 0)
    print("Saved:", output)


if __name__ == "__main__":
    main()
