from pathlib import Path

import pandas as pd
import exchange_calendars as xcals


DATA_DIR = Path("data/interim")


def main():
    df = pd.read_csv(
        DATA_DIR / "modeling_dataset_expanded.csv",
        parse_dates=["date"],
    )

    calendar = xcals.get_calendar("XNYS")

    sessions = calendar.sessions_in_range(
        "2016-01-01", "2023-12-31"
    ).tz_localize(None)

    next_session = pd.Series(
        sessions[1:], index=sessions[:-1]
    )

    df["target_date"] = df["date"].map(next_session)

    assert df["target_date"].notna().all()

    partitions = {
        "train": ("2016-01-01", "2023-01-01"),
        "validation": ("2023-01-01", "2024-01-01"),
    }

    total = 0

    for name, (start, end) in partitions.items():
        partition = df.loc[
            df["date"].ge(start)
            & df["date"].lt(end)
            & df["target_date"].lt(end)
        ].copy()

        columns = [
            "date", "target_date", "ticker",
            "source_ticker", "ticker_recovered",
        ]

        columns += [
            c for c in partition.columns
            if c not in columns + ["target"]
        ]

        columns.append("target")

        partition = partition[columns]

        assert partition["target_date"].gt(
            partition["date"]
        ).all()

        assert not partition.duplicated(
            ["ticker", "date"]
        ).any()

        output = DATA_DIR / f"{name}_expanded.csv"
        partition.to_csv(output, index=False)

        total += len(partition)

        print(f"\n{name.upper()}")
        print("Observations:", len(partition))
        print("Features:", len(columns) - 6)
        print("First date:", partition["date"].min())
        print("Last date:", partition["date"].max())
        print("Latest target date:", partition["target_date"].max())
        print("Unique tickers:", partition["ticker"].nunique())
        print("Positive labels:", partition["target"].sum())
        print("Positive rate:", partition["target"].mean())
        print("Saved:", output)

    print("\nTotal partitioned observations:", total)
    print("Boundary observations excluded:", len(df) - total)


if __name__ == "__main__":
    main()
