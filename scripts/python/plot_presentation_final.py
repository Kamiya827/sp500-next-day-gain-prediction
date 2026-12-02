from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

SOURCE = Path("outputs/gpu/expanded")
OUTPUT = Path("outputs/figures/presentationfigs")
OUTPUT.mkdir(parents=True, exist_ok=True)

NAVY = "#142B45"
BLUE = "#0072B2"
ORANGE = "#D55E00"
GRAY = "#707070"
TEAL = "#007A59"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 17,
    "axes.titlesize": 24,
    "axes.titleweight": "bold",
    "axes.titlecolor": NAVY,
    "axes.labelsize": 18,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "axes.labelcolor": "#222222",
    "axes.edgecolor": "#222222",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.axisbelow": True,
    "grid.alpha": 0.28,
    "legend.frameon": False,
})

def save(fig, filename, footer):
    fig.text(
        0.5, 0.035, footer,
        ha="center", va="bottom", fontsize=13
    )
    if filename.startswith("18"):
        bottom = 0.20
    elif filename[:2] in {"16", "17", "20"}:
        bottom = 0.14
    else:
        bottom = 0.10

    if filename.startswith("18"):
        fig.axes[0].set_position([0.09, 0.23, 0.48, 0.70])
        fig.axes[1].set_position([0.59, 0.23, 0.38, 0.70])
    else:
        fig.tight_layout(rect=[0.01, bottom, 0.99, 0.98])
    fig.savefig(OUTPUT / filename, dpi=300)
    plt.close(fig)
    print(f"Generated {filename}")


# FIGURE 16: FEATURE ABLATION

ablation = pd.read_csv(SOURCE / "expanded_ablation.csv")

groups = [
    "Without market",
    "Without momentum",
    "Without intraday",
    "Without volume",
    "Without volatility",
]

data = ablation.set_index("experiment").loc[groups]
values = data["relative_ap_change_pct"].to_numpy()

labels = [
    "Market context",
    "Momentum",
    "Intraday behavior",
    "Trading volume",
    "Volatility",
]

fig, ax = plt.subplots(figsize=(7.2, 6))

bars = ax.barh(
    labels,
    values,
    color=[BLUE, GRAY, GRAY, GRAY, ORANGE],
    height=0.62
)

ax.invert_yaxis()
ax.tick_params(axis="y", labelsize=14)
ax.tick_params(axis="x", labelsize=14)
ax.xaxis.label.set_size(13)
ax.axvline(0, color=NAVY, linewidth=1.5)
ax.set_xlim(-9, 2.5)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=100))
ax.set_xlabel("Relative change in AP")
ax.grid(axis="x")

for bar, value in zip(bars, values):
    ax.text(
        value + (0.12 if value >= 0 else -0.12),
        bar.get_y() + bar.get_height() / 2,
        f"{value:+.2f}%",
        ha="left" if value >= 0 else "right",
        va="center",
        fontweight="bold",
        fontsize=14
    )

save(
    fig,
    "16_feature_ablation.png",
    "2023 validation | Groups removed separately\nFull model AP: 0.30916"
)


# FIGURE 17: FEATURE IMPORTANCE

importance = pd.read_csv(SOURCE / "expanded_importance.csv")
data = importance.nlargest(10, "normalized_gain").copy()

names = {
    "average_range_20": "Average range (20 days)",
    "volatility_10": "Volatility (10 days)",
    "downside_volatility_20": "Downside vol. (20 days)",
    "volatility_20": "Volatility (20 days)",
    "intraday_range": "Intraday price range",
    "volatility_5": "Volatility (5 days)",
    "market_volatility_20": "Market vol. (20 days)",
    "sma_deviation_10": "MA deviation (10 days)",
    "sma_deviation_20": "MA deviation (20 days)",
    "rsi_14": "RSI (14 days)",
}

data["label"] = data["feature"].map(names)
data["percentage"] = data["normalized_gain"] * 100

fig, ax = plt.subplots(figsize=(12, 6))

bars = ax.barh(
    data["label"],
    data["percentage"],
    color=[BLUE] * 7 + [GRAY] * 3,
    height=0.65
)

ax.invert_yaxis()
ax.tick_params(axis="y", labelsize=14)
ax.tick_params(axis="x", labelsize=14)
ax.xaxis.label.set_size(13)
ax.set_xlim(0, 27)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=100))
ax.set_xlabel("Normalized average split gain")
ax.grid(axis="x")

for bar, value in zip(bars, data["percentage"]):
    ax.text(
        value + 0.3,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.1f}%",
        va="center",
        fontweight="bold",
        fontsize=16
    )

save(
    fig,
    "17_feature_importance.png",
    "Full 30 predictor model | Top 10 predictors\nImportance does not establish causation"
)


# FIGURE 18: PROBABILITY CALIBRATION

reliability = pd.read_csv(SOURCE / "calibration_reliability.csv")
comparison = pd.read_csv(
    SOURCE / "calibration_comparison.csv"
).set_index("method")

before = comparison.loc["Uncalibrated", "ece"]
after = comparison.loc["Platt scaling", "ece"]
reduction = (1 - after / before) * 100

fig, (ax, side) = plt.subplots(
    1, 2,
    figsize=(12, 6),
    gridspec_kw={"width_ratios": [1.35, 1], "wspace": 0.08}
)


ax.plot(
    [0, 0.5], [0, 0.5],
    linestyle=":",
    color=NAVY,
    linewidth=2.5,
    label="Perfect calibration"
)

for method, color, marker, style in [
    ("Uncalibrated", GRAY, "o", "--"),
    ("Platt scaling", BLUE, "s", "-"),
]:
    data = reliability[
        reliability["method"] == method
    ].sort_values("mean_probability")

    regular = data[data["observations"] >= 100]
    sparse = data[data["observations"] < 100]

    ax.plot(
        regular["mean_probability"],
        regular["actual_positive_rate"],
        color=color,
        marker=marker,
        linestyle=style,
        linewidth=2.5,
        markersize=8,
        label=method
    )

    if not sparse.empty:
        ax.scatter(
            sparse["mean_probability"],
            sparse["actual_positive_rate"],
            marker=marker,
            facecolors="none",
            edgecolors=color,
            s=100,
            linewidths=2
        )

        for _, row in sparse.iterrows():
            ax.annotate(
                f'n = {int(row["observations"])}',
                (row["mean_probability"], row["actual_positive_rate"]),
                xytext=(0, -24),
                textcoords="offset points",
                ha="center",
                fontsize=12
            )

ax.set_xlim(0, 0.5)
ax.set_ylim(0, 0.5)
ax.set_aspect("equal")
ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=1))
ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1))
ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed gain rate")
ax.grid()
ax.legend(loc="upper left", fontsize=12)

side.axis("off")

side.text(
    0.5, 0.77,
    f"{reduction:.1f}%",
    fontsize=40,
    color=BLUE,
    fontweight="bold",
    ha="center",
    transform=side.transAxes
)

side.text(
    0.5, 0.64,
    "Reduction in expected\ncalibration error",
    fontsize=13,
    ha="center",
    transform=side.transAxes
)

side.text(
    0.5, 0.40,
    f"{before * 100:.2f}%  \u2192  {after * 100:.2f}%",
    fontsize=20,
    fontweight="bold",
    color=NAVY,
    ha="center",
    transform=side.transAxes
)

side.text(
    0.5, 0.20,
    "Better probability estimates\nUnchanged ranking performance",
    fontsize=13,
    ha="center",
    transform=side.transAxes
)

save(
    fig,
    "18_probability_calibration.png",
    "Calibrated January to June 2023 | Evaluated July to December 2023 | 59,279 observations"
)


# FIGURE 19: SELECTIVE PREDICTION

daily = pd.read_csv(SOURCE / "confidence_daily_selection.csv")
global_data = pd.read_csv(SOURCE / "confidence_coverage.csv")

baseline = global_data.loc[
    global_data["top_fraction"] == 1.0,
    "precision"
].iloc[0]

daily = daily.sort_values(
    "daily_top_fraction",
    ascending=False
)

labels = ["All observations", "Top 10% daily", "Top 5% daily", "Top 1% daily"]
values = [baseline] + daily["precision"].tolist()
counts = [59279] + daily["observations"].astype(int).tolist()
lift = daily.loc[
    daily["daily_top_fraction"] == 0.01,
    "lift"
].iloc[0]

fig, ax = plt.subplots(figsize=(12, 5))

bars = ax.bar(
    labels,
    np.array(values) * 100,
    color=[GRAY, BLUE, BLUE, BLUE],
    width=0.58
)

ax.axhline(
    baseline * 100,
    color=ORANGE,
    linestyle="--",
    linewidth=2
)

ax.set_ylim(0, 47)
ax.set_ylabel("Observed gain rate")
ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=100))
ax.grid(axis="y")

for bar, value, count in zip(bars, values, counts):
    x = bar.get_x() + bar.get_width() / 2

    ax.text(
        x, value * 100 + 0.8,
        f"{value * 100:.2f}%",
        ha="center",
        fontweight="bold",
        fontsize=21
    )

    ax.text(
        x, 3,
        f"n = {count:,}",
        ha="center",
        color="white",
        fontweight="bold",
        fontsize=14
    )

ax.text(
    3, 43,
    f"{lift:.2f}x baseline",
    ha="center",
    fontsize=21,
    fontweight="bold",
    color=NAVY
)

save(
    fig,
    "19_selective_prediction.png",
    "July to December 2023 validation | Approximate daily selection fractions | Gain event: at least 1%"
)

# FIGURE 20: TOP FIVE FEATURE IMPORTANCE

importance = pd.read_csv(SOURCE / "expanded_importance.csv")
data = importance.nlargest(5, "normalized_gain").copy()

names = {
    "average_range_20": "Average range (20 days)",
    "volatility_10": "Volatility (10 days)",
    "downside_volatility_20": "Downside vol. (20 days)",
    "volatility_20": "Volatility (20 days)",
    "intraday_range": "Intraday price range",
    "volatility_5": "Volatility (5 days)",
    "market_volatility_20": "Market vol. (20 days)",
    "sma_deviation_10": "MA deviation (10 days)",
    "sma_deviation_20": "MA deviation (20 days)",
    "rsi_14": "RSI (14 days)",
}

data["label"] = data["feature"].map(names)
data["percentage"] = data["normalized_gain"] * 100

fig, ax = plt.subplots(figsize=(7.2, 6))

bars = ax.barh(
    data["label"],
    data["percentage"],
    color=BLUE,
    height=0.65
)

ax.invert_yaxis()
ax.tick_params(axis="y", labelsize=12)
ax.tick_params(axis="x", labelsize=12)
ax.xaxis.label.set_size(13)
ax.set_xlim(0, 27)
ax.xaxis.set_major_formatter(mtick.PercentFormatter(xmax=100))
ax.set_xlabel("Normalized average split gain")
ax.grid(axis="x")

for bar, value in zip(bars, data["percentage"]):
    ax.text(
        value + 0.3,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.1f}%",
        va="center",
        fontweight="bold",
        fontsize=14
    )

save(
    fig,
    "20_top_five_importance.png",
    "Full 30 predictor model | Top 5 predictors\nImportance does not establish causation"
)


print("Five final presentation figures generated.")
