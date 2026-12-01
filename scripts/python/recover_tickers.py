from pathlib import Path

import pandas as pd


MAPPING_PATH = Path("data/membership/ticker_mappings.csv")


def recover_tickers(df, membership):
    mappings = pd.read_csv(MAPPING_PATH)

    if mappings["historical_ticker"].duplicated().any():
        raise ValueError("Duplicate historical ticker mappings")

    lookup = mappings.set_index(
        "historical_ticker"
    )["source_ticker"]

    intervals = membership.copy()
    intervals["date_added"] = pd.to_datetime(
        intervals["date_added"]
    )
    intervals["date_ended"] = pd.to_datetime(
        intervals["date_ended"]
    )

    intervals["source_ticker"] = (
        intervals["ticker"].map(lookup)
        .fillna(intervals["ticker"])
    )

    prices = df.copy()
    prices["date"] = pd.to_datetime(prices["date"])
    prices = prices.rename(columns={"ticker": "source_ticker"})

    merged = prices.merge(
        intervals[
            ["ticker", "source_ticker", "date_added", "date_ended"]
        ],
        on="source_ticker",
        how="inner",
    )

    active = (
        (merged["date"] >= merged["date_added"])
        & (
            merged["date_ended"].isna()
            | (merged["date"] < merged["date_ended"])
        )
    )

    result = merged.loc[active].copy()

    if result.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate historical ticker-date records")

    if result.duplicated(["source_ticker", "date"]).any():
        raise ValueError("Overlapping source ticker assignments")

    result["ticker_recovered"] = (
        result["ticker"] != result["source_ticker"]
    )

    return result.drop(
        columns=["date_added", "date_ended"]
    ).reset_index(drop=True)
