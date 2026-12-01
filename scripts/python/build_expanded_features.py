import numpy as np
import pandas as pd
import exchange_calendars as xcals


STOCK_FEATURES = [
    "intraday_return",
    "overnight_gap",
    "intraday_range",
    "close_location",
    "rsi_14",
    "sma_deviation_5",
    "sma_deviation_10",
    "sma_deviation_20",
    "momentum_acceleration",
    "volatility_5",
    "volatility_10",
    "volatility_ratio",
    "downside_volatility_20",
    "average_range_20",
    "relative_volume_5",
    "volume_change_1d",
    "gain_frequency_5",
    "gain_frequency_20",
]

MARKET_FEATURES = [
    "market_return_1d",
    "market_volatility_20",
    "relative_strength_1d",
    "return_rank_1d",
    "volatility_rank_20",
    "volume_rank_20",
]


def add_session_index(df):
    calendar = xcals.get_calendar("XNYS")
    sessions = calendar.sessions_in_range(
        df["date"].min(), df["date"].max()
    ).tz_localize(None)

    sessions = sessions.drop(
        pd.Timestamp("2025-01-09"), errors="ignore"
    )

    df["_session"] = df["date"].map(
        pd.Series(np.arange(len(sessions)), index=sessions)
    )

    if df["_session"].isna().any():
        raise ValueError("Invalid trading session detected")

    return df


def build_expanded_stock_features(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)
    df = add_session_index(df)

    group = df.groupby("ticker", sort=False)

    def consecutive(days):
        return (
            df["_session"] - group["_session"].shift(days)
        ).eq(days)

    def rolling(column, window, operation="mean"):
        return group[column].transform(
            lambda x: getattr(
                x.rolling(window, min_periods=window),
                operation
            )()
        )

    previous_close = group["close"].shift(1)
    previous_volume = group["volume"].shift(1)

    valid_ohlc = (
        df["open"].between(df["low"] - 1e-6, df["high"] + 1e-6)
        & df["close"].between(df["low"] - 1e-6, df["high"] + 1e-6)
        & df["high"].ge(df["low"])
        & df["open"].gt(0)
        & df["low"].gt(0)
    )

    price_range = df["high"] - df["low"]

    df["intraday_return"] = (
        df["close"] / df["open"] - 1
    ).where(valid_ohlc)

    df["overnight_gap"] = (
        df["open"] / previous_close - 1
    ).where(valid_ohlc & consecutive(1))

    df["intraday_range"] = (
        price_range / df["open"]
    ).where(valid_ohlc)

    df["close_location"] = (
        (df["close"] - df["low"])
        / price_range.replace(0, np.nan)
    )

    df.loc[price_range.eq(0), "close_location"] = 0.5
    df["close_location"] = df["close_location"].where(valid_ohlc)

    change = (df["close"] - previous_close).where(consecutive(1))
    df["_gain"] = change.clip(lower=0)
    df["_loss"] = -change.clip(upper=0)

    avg_gain = rolling("_gain", 14)
    avg_loss = rolling("_loss", 14)

    df["rsi_14"] = 100 - 100 / (
        1 + avg_gain / avg_loss.replace(0, np.nan)
    )

    df.loc[
        avg_loss.eq(0) & avg_gain.gt(0), "rsi_14"
    ] = 100

    df.loc[
        avg_loss.eq(0) & avg_gain.eq(0), "rsi_14"
    ] = 50

    df["rsi_14"] = df["rsi_14"].where(consecutive(14))

    for window in [5, 10, 20]:
        df[f"sma_deviation_{window}"] = (
            df["close"] / rolling("close", window) - 1
        ).where(consecutive(window - 1))

    df["momentum_acceleration"] = (
        df["return_5d"] - group["return_5d"].shift(5)
    ).where(consecutive(10))

    for window in [5, 10]:
        df[f"volatility_{window}"] = rolling(
            "return_1d", window, "std"
        ).where(consecutive(window))

    df["volatility_ratio"] = (
        df["volatility_5"]
        / df["volatility_20"].replace(0, np.nan)
    )

    df.loc[
        df["volatility_20"].eq(0)
        & df["volatility_5"].eq(0),
        "volatility_ratio"
    ] = 0

    df["_downside_squared"] = (
        df["return_1d"].clip(upper=0) ** 2
    )

    df["downside_volatility_20"] = np.sqrt(
        rolling("_downside_squared", 20)
    ).where(consecutive(20))

    df["average_range_20"] = rolling(
        "intraday_range", 20
    ).where(consecutive(19))

    prior_volume_5 = group["volume"].transform(
        lambda x: x.shift(1).rolling(
            5, min_periods=5
        ).mean()
    )

    df["relative_volume_5"] = (
        df["volume"] / prior_volume_5.replace(0, np.nan)
    ).where(consecutive(5))

    df["volume_change_1d"] = (
        df["volume"] / previous_volume.replace(0, np.nan) - 1
    ).where(consecutive(1))

    df["_gain_event"] = (
        df["return_1d"].ge(0.01).astype(float)
        .where(df["return_1d"].notna())
    )

    for window in [5, 20]:
        df[f"gain_frequency_{window}"] = rolling(
            "_gain_event", window
        ).where(consecutive(window))

    print("Invalid OHLC observations:", (~valid_ohlc).sum())
    print("Zero intraday range observations:", price_range.eq(0).sum())
    print("Stock features added:", len(STOCK_FEATURES))

    return df.drop(columns=[
        "_session",
        "_gain",
        "_loss",
        "_downside_squared",
        "_gain_event",
    ])


def build_market_features(df):
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])

    market = (
        df.groupby("date", as_index=False)["return_1d"]
        .mean()
        .rename(columns={"return_1d": "market_return_1d"})
        .sort_values("date")
    )

    market = add_session_index(market)

    market["market_volatility_20"] = (
        market["market_return_1d"]
        .rolling(20, min_periods=20)
        .std()
        .where(
            market["_session"]
            - market["_session"].shift(19) == 19
        )
    )

    df = df.merge(
        market.drop(columns="_session"),
        on="date",
        how="left",
        validate="many_to_one",
    )

    df["relative_strength_1d"] = (
        df["return_1d"] - df["market_return_1d"]
    )

    rank_columns = {
        "return_1d": "return_rank_1d",
        "volatility_20": "volatility_rank_20",
        "relative_volume_20": "volume_rank_20",
    }

    for source, destination in rank_columns.items():
        df[destination] = df.groupby("date")[source].rank(
            method="average", pct=True
        )

    print("Market features added:", len(MARKET_FEATURES))

    return df
