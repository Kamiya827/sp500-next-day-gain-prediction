from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


# Define project paths and create report output directories.
ROOT = Path(__file__).resolve().parents[2]

DATA = ROOT / "data/interim/train.csv"
OUT = ROOT / "outputs/report"
FIG = ROOT / "outputs/figures/report"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)


# Define the original predictors and their display labels.
FEATURES = [
    "return_1d",
    "return_5d",
    "return_10d",
    "return_20d",
    "relative_volume_20",
    "volatility_20",
]

LABELS = {
    "return_1d": "One-day return",
    "return_5d": "Five-day return",
    "return_10d": "Ten-day return",
    "return_20d": "Twenty-day return",
    "relative_volume_20": "Relative volume",
    "volatility_20": "Twenty-day volatility",
}

COLS = [
    "date",
    "target_date",
    "ticker",
    "target",
] + FEATURES


def save(fig, name):
    """Save a report figure and release memory."""
    fig.tight_layout()
    fig.savefig(
        FIG / f"{name}.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)


# Restrict exploratory analysis to the training partition
# to preserve the independence of the validation and test sets.
print("Loading training dataset...")

df = pd.read_csv(
    DATA,
    usecols=COLS,
    parse_dates=["date", "target_date"],
)

print(f"Loaded {len(df):,} observations.")


# Validate training observations and temporal boundaries.
print("\nPerforming integrity checks...")

assert df[COLS].notna().all().all(), \
    "Missing training values"

assert np.isfinite(df[FEATURES].to_numpy()).all(), \
    "Nonfinite predictors"

assert df["target"].isin([0, 1]).all(), \
    "Unexpected target values"

assert not df.duplicated(["date", "ticker"]).any(), \
    "Duplicate stock-day observations"

assert (df["target_date"] > df["date"]).all(), \
    "Invalid target dates"

assert df["target_date"].max() < pd.Timestamp("2023-01-01"), \
    "Training boundary violated"

print("All integrity checks passed.")


# Summarize the training dataset and target distribution.
baseline = df["target"].mean()

summary = pd.Series({
    "observations": len(df),
    "tickers": df["ticker"].nunique(),
    "first_date": df["date"].min(),
    "last_date": df["date"].max(),
    "last_target_date": df["target_date"].max(),
    "positive_count": df["target"].sum(),
    "negative_count": (df["target"] == 0).sum(),
    "positive_rate": baseline,
})

summary.to_csv(
    OUT / "training_summary.csv",
    header=["value"],
)

print("\nTRAINING DATASET SUMMARY")
print(summary.to_string())


# Examine historical coverage and event rates by year.
df["year"] = df["date"].dt.year

annual = df.groupby("year").agg(
    observations=("target", "size"),
    tickers=("ticker", "nunique"),
    positive_count=("target", "sum"),
    positive_rate=("target", "mean"),
)

annual.to_csv(OUT / "annual_summary.csv")

print("\nANNUAL SUMMARY")
print(annual.to_string())


# Visualize changes in annual observation counts.
fig, ax = plt.subplots(figsize=(8, 4))

ax.bar(
    annual.index,
    annual["observations"],
)

ax.set(
    xlabel="Year",
    ylabel="Stock-day observations",
    title="Training observations by year",
)

ax.set_xticks(annual.index)

save(fig, "annual_observations")


# Compare annual event rates against the overall training baseline.
fig, ax = plt.subplots(figsize=(8, 4))

ax.plot(
    annual.index,
    annual["positive_rate"] * 100,
    marker="o",
)

ax.axhline(
    baseline * 100,
    linestyle="--",
    color="gray",
    label="Overall training event rate",
)

ax.set(
    xlabel="Year",
    ylabel="Positive event rate (%)",
    title="Next-session gain events by year",
)

ax.set_xticks(annual.index)
ax.legend()

save(fig, "annual_event_rate")


# Calculate descriptive statistics to examine predictor
# distributions, dispersion, skewness, and extreme values.
stats = df[FEATURES].describe(
    percentiles=[
        0.01,
        0.05,
        0.25,
        0.50,
        0.75,
        0.95,
        0.99,
    ]
).T

stats["skewness"] = df[FEATURES].skew()

stats.to_csv(OUT / "feature_statistics.csv")

print("\nFEATURE DESCRIPTIVE STATISTICS")
print(stats.round(6).to_string())


# Examine the distribution of historical daily returns.
returns = df["return_1d"]

lower, upper = returns.quantile([0.01, 0.99])


# Display the central 98% of returns for readability.
# Retain all observations when calculating summary statistics.
display_returns = returns[
    returns.between(lower, upper)
]

fig, ax = plt.subplots(figsize=(8, 4))

ax.hist(
    display_returns * 100,
    bins=70,
    edgecolor="white",
    linewidth=0.3,
)

ax.axvline(
    0,
    color="gray",
    linestyle="--",
)

ax.set(
    xlabel="One-day historical return (%)",
    ylabel="Observations",
    title="Distribution of historical daily returns",
)

save(fig, "return_distribution")

print("\nRETURN DISTRIBUTION")
print(f"Mean: {returns.mean():.6f}")
print(f"Median: {returns.median():.6f}")
print(f"Standard deviation: {returns.std():.6f}")
print(f"Skewness: {returns.skew():.6f}")
print(f"1st percentile: {lower:.6f}")
print(f"99th percentile: {upper:.6f}")


# Examine the relationship between each predictor
# and the probability of a positive target event.
for feature in FEATURES:

    print(f"\nAnalyzing {feature}...")

    # Use quantile-based groups to compare event rates across
    # the predictor distribution without arbitrary thresholds.
    # Remove duplicate quantile boundaries when necessary.
    bins = pd.qcut(
        df[feature],
        q=10,
        duplicates="drop",
    )

    # Calculate observed event rates and predictor ranges
    # within each quantile group.
    table = (
        df.groupby(bins, observed=True)
        .agg(
            observations=("target", "size"),
            positive_count=("target", "sum"),
            positive_rate=("target", "mean"),
            feature_min=(feature, "min"),
            feature_max=(feature, "max"),
            feature_median=(feature, "median"),
        )
        .reset_index(drop=True)
    )

    table.index = np.arange(1, len(table) + 1)
    table.index.name = "quantile_bin"

    # Express each conditional event rate relative
    # to the overall training event rate.
    table["relative_event_rate"] = (
        table["positive_rate"] / baseline
    )

    table.to_csv(
        OUT / f"{feature}_event_rates.csv"
    )

    print(table.round(6).to_string())

    # Visualize conditional event rates against the baseline.
    fig, ax = plt.subplots(figsize=(8, 4))

    ax.bar(
        table.index,
        table["positive_rate"] * 100,
    )

    ax.axhline(
        baseline * 100,
        linestyle="--",
        color="gray",
        label="Overall training event rate",
    )

    ax.set(
        xlabel="Quantile bin (lowest to highest)",
        ylabel="Positive event rate (%)",
        title=f"Next-session gain events by {LABELS[feature]}",
    )

    ax.set_xticks(table.index)
    ax.legend()

    save(fig, f"{feature}_event_rates")


# Calculate Pearson correlations to identify linear
# relationships and potential redundancy among predictors.
corr = df[FEATURES].corr(method="pearson")

corr.to_csv(OUT / "feature_correlations.csv")

print("\nFEATURE CORRELATIONS")
print(corr.round(4).to_string())


# Visualize the predictor correlation matrix.
fig, ax = plt.subplots(figsize=(8, 6))

image = ax.imshow(
    corr,
    vmin=-1,
    vmax=1,
    cmap="coolwarm",
)

labels = [LABELS[f] for f in FEATURES]

ax.set_xticks(
    range(len(FEATURES)),
    labels,
    rotation=40,
    ha="right",
)

ax.set_yticks(
    range(len(FEATURES)),
    labels,
)

# Annotate each cell with its correlation coefficient.
for i in range(len(FEATURES)):
    for j in range(len(FEATURES)):

        value = corr.iloc[i, j]

        ax.text(
            j,
            i,
            f"{value:.2f}",
            ha="center",
            va="center",
            color="white" if abs(value) > 0.65 else "black",
        )

fig.colorbar(
    image,
    ax=ax,
    label="Pearson correlation",
)

ax.set_title("Correlation among original predictors")

save(fig, "feature_correlations")


# Examine differences in historical coverage
# and observed event rates across individual securities.
tickers = df.groupby("ticker").agg(
    observations=("target", "size"),
    positive_count=("target", "sum"),
    positive_rate=("target", "mean"),
)

tickers.to_csv(OUT / "ticker_summary.csv")

print("\nTICKER COVERAGE STATISTICS")
print(tickers["observations"].describe().to_string())


# Visualize the distribution of available observations per ticker.
fig, ax = plt.subplots(figsize=(8, 4))

ax.hist(
    tickers["observations"],
    bins=30,
    edgecolor="white",
    linewidth=0.3,
)

ax.set(
    xlabel="Training observations per ticker",
    ylabel="Number of tickers",
    title="Distribution of historical security coverage",
)

save(fig, "ticker_coverage")


# Compare conditional event rates across historical return windows.
return_features = [
    "return_1d",
    "return_5d",
    "return_10d",
    "return_20d",
]

fig, ax = plt.subplots(figsize=(8, 4.5))

for feature in return_features:

    table = pd.read_csv(
        OUT / f"{feature}_event_rates.csv"
    )

    ax.plot(
        table["quantile_bin"],
        table["positive_rate"] * 100,
        marker="o",
        linewidth=1.8,
        label=LABELS[feature],
    )


# Compare historical return relationships against the training baseline.
ax.axhline(
    baseline * 100,
    linestyle="--",
    color="gray",
    label="Overall training event rate",
)

ax.set(
    xlabel="Return decile (lowest to highest)",
    ylabel="Positive event rate (%)",
    title="Next-session gain events by historical returns",
)

ax.set_xticks(range(1, 11))
ax.set_ylim(0, 40)
ax.legend(ncol=2)

save(fig, "historical_return_event_rates")


# Report the completed analysis and generated output locations.
print("\n" + "=" * 60)
print("REPORT EXPLORATORY DATA ANALYSIS COMPLETE")
print("=" * 60)

print(f"Training observations: {len(df):,}")
print(f"Unique tickers: {df['ticker'].nunique():,}")
print(f"Baseline event rate: {baseline:.4%}")

print(f"\nNumerical summaries saved to:\n{OUT}")
print(f"\nFigures saved to:\n{FIG}")

print("\nExpected CSV summaries: 11")
print("Expected PNG figures: 12")

print("\nNo original datasets were modified.")
print("No models were retrained.")
print("No validation or test data were accessed.")