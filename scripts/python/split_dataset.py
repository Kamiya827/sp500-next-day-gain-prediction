from pathlib import Path
import argparse

import pandas as pd
import exchange_calendars as xcals


DATA_DIR = Path("data/interim")

PARTITIONS = {
    "train": ("2016-01-01", "2023-01-01"),
    "validation": ("2023-01-01", "2024-01-01"),
    "test": ("2024-01-01", "2026-01-01"),
}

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

    suffix = "_recovered" if args.recover_tickers else ""

    df = pd.read_csv(
        DATA_DIR / f"modeling_dataset{suffix}.csv",
        parse_dates=["date"]
    )

    calendar = xcals.get_calendar("XNYS")
    sessions = calendar.sessions_in_range(
        "2016-01-04", "2025-12-31"
    ).tz_localize(None)

    sessions = sessions.drop(
        pd.Timestamp("2025-01-09"), errors="ignore"
    )

    next_sessions = pd.Series(
        sessions[1:], index=sessions[:-1]
    )

    df["target_date"] = df["date"].map(next_sessions)

    if df["target_date"].isna().any():
        raise ValueError("Missing target dates")

    total = 0

    for name, (start, end) in PARTITIONS.items():
        subset = df[
            (df["date"] >= start)
            & (df["date"] < end)
            & (df["target_date"] < end)
        ].copy()

        columns = [
            "date",
            "target_date",
            "ticker",
            "source_ticker",
            "ticker_recovered",
        ] + FEATURE_COLUMNS + ["target"]

        subset = subset[columns]

        output = DATA_DIR / f"{name}{suffix}.csv"
        subset.to_csv(output, index=False)

        total += len(subset)

        print(f"\n{name.upper()}")
        print("Observations:", len(subset))
        print("Positive rate:", subset["target"].mean())
        print("Saved:", output)

    print("\nTotal partitioned observations:", total)
    print("Boundary observations excluded:", len(df) - total)


if __name__ == "__main__":
    main()
