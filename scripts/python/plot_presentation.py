from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd


OUTPUT = Path("outputs/figures/presentationfigs")
DATA = Path("presentation/figure_data")

OUTPUT.mkdir(parents=True, exist_ok=True)

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
GRAY = "#999999"
BLACK = "#222222"
NAVY = "#142B45"
RED = "#D55E00"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 16,
    "axes.titlesize": 22,
    "axes.labelsize": 17,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
    "text.color": BLACK,
})


def save(fig, filename):
    path = OUTPUT / filename
    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.15,
    )
    plt.close(fig)
    print(f"Saved: {path}")


# 01: Prediction target

fig, ax = plt.subplots(figsize=(12, 5))

ax.set_xlim(0, 12)
ax.set_ylim(0, 5)
ax.axis("off")

ax.plot(
    [0.8, 1.5, 2.2, 2.9, 3.6, 4.3, 5.0],
    [1.7, 2.1, 1.9, 2.6, 2.3, 2.8, 3.0],
    color=BLUE,
    linewidth=3,
    marker="o",
    markersize=6,
)

ax.scatter(
    5, 3,
    color=BLUE,
    s=150,
    zorder=5,
)

ax.axvline(
    5.6,
    ymin=0.14,
    color=GRAY,
    linestyle="--",
    linewidth=2,
)

ax.text(
    2.8, 4.4,
    "Illustrative price history",
    ha="center",
    fontsize=20,
    fontweight="bold",
    color=NAVY,
)

ax.text(
    2.8, 0.9,
    "Prices, volume and historical features",
    ha="center",
    fontsize=14,
)

ax.text(
    5, 3.4,
    "$100",
    ha="center",
    fontweight="bold",
)

ax.text(
    5.6, 0.3,
    "Current market close",
    ha="center",
    fontsize=13,
)

ax.text(
    9.1, 4.4,
    "Next trading session",
    ha="center",
    fontsize=20,
    fontweight="bold",
    color=NAVY,
)

for y, title, detail, color in [
    (3.0, "Gain of at least 1%", "$101 or higher", BLUE),
    (1.1, "All other outcomes", "Below $101", GRAY),
]:
    patch = FancyBboxPatch(
        (7.2, y), 3.8, 1.1,
        boxstyle="round,pad=0.05",
        facecolor=color,
        edgecolor=color,
        alpha=0.12,
    )
    ax.add_patch(patch)

    ax.text(
        9.1, y + 0.72,
        title,
        ha="center",
        fontweight="bold",
        fontsize=16,
        color=BLACK,
    )

    ax.text(
        9.1, y + 0.28,
        detail,
        ha="center",
        fontsize=15,
    )

    ax.annotate(
        "",
        xy=(7.1, y + 0.55),
        xytext=(5.8, 2.6),
        arrowprops={
            "arrowstyle": "->",
            "linewidth": 2,
            "color": color,
        },
    )

ax.text(
    9.1, 0.3,
    "Binary classification target",
    ha="center",
    fontsize=13,
)

save(fig, "01_prediction_target.png")


# 02: Target distribution

dataset = pd.read_csv(
    "data/interim/modeling_dataset.csv",
    usecols=["target"],
)

counts = dataset["target"].value_counts()

positive = int(counts.loc[1])
negative = int(counts.loc[0])
total = positive + negative

assert total == 1100462
assert positive == 268831
assert negative == 831631

fig, ax = plt.subplots(figsize=(11, 5.5))

ax.pie(
    [positive, negative],
    colors=[BLUE, GRAY],
    startangle=90,
    counterclock=False,
    wedgeprops={
        "width": 0.25,
        "edgecolor": "white",
        "linewidth": 3,
    },
)

ax.text(
    0, 0.08,
    f"{positive / total:.2%}",
    ha="center",
    va="center",
    fontsize=30,
    fontweight="bold",
    color=BLUE,
)

ax.text(
    0, -0.17,
    "Positive events",
    ha="center",
    fontsize=15,
)

ax.text(
    1.4, 0.55,
    "Gain of at least 1%",
    fontsize=20,
    fontweight="bold",
    color=BLUE,
)

ax.text(
    1.4, 0.27,
    f"{positive:,} observations",
    fontsize=17,
)

ax.text(
    1.4, -0.20,
    "All other outcomes",
    fontsize=20,
    fontweight="bold",
    color="#555555",
)

ax.text(
    1.4, -0.48,
    f"{negative:,} observations ({negative / total:.2%})",
    fontsize=17,
)

ax.set_xlim(-1.2, 4.5)
ax.set_ylim(-1.15, 1.15)
ax.axis("off")

save(fig, "02_target_distribution.png")


# 03: Data attrition

attrition = pd.read_csv(DATA / "data_attrition.csv")

assert attrition["observations"].iloc[0] == 1405684
assert attrition["observations"].iloc[-1] == total
assert attrition["removed"].sum() == (
    attrition["observations"].iloc[0] - total
)

fig, ax = plt.subplots(figsize=(14, 5.5))

ax.set_xlim(0, 14)
ax.set_ylim(0, 5.5)
ax.axis("off")

labels = [
    "Processed\nprices",
    "Quality\nfiltered",
    "Historical\nmembership",
    "Final modeling\ndataset",
]

positions = [0.15, 3.7, 7.25, 10.8]

for i, row in attrition.iterrows():
    x = positions[i]
    color = BLUE if i in [0, 3] else GRAY

    patch = FancyBboxPatch(
        (x, 2.0), 3.05, 2.0,
        boxstyle="round,pad=0.04",
        facecolor=color,
        edgecolor=color,
        alpha=0.12,
    )

    ax.add_patch(patch)

    ax.text(
        x + 1.525, 3.35,
        f"{row['observations']:,}",
        ha="center",
        fontsize=23,
        fontweight="bold",
        color=NAVY,
    )

    ax.text(
        x + 1.525, 2.65,
        labels[i],
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
    )

    if i > 0:
        previous_x = positions[i - 1]

        ax.annotate(
            "",
            xy=(x - 0.05, 3.0),
            xytext=(previous_x + 3.10, 3.0),
            arrowprops={
                "arrowstyle": "->",
                "color": BLACK,
                "linewidth": 2,
            },
        )

        ax.text(
            x + 1.525, 1.55,
            f"-{row['removed']:,}",
            ha="center",
            fontsize=20,
            fontweight="bold",
            color=RED,
        )

        ax.text(
            x + 1.525, 1.08,
            "observations excluded",
            ha="center",
            fontsize=12,
        )

retention = total / attrition["observations"].iloc[0]

ax.text(
    7, 4.9,
    f"{retention:.2%} of processed observations retained",
    ha="center",
    fontsize=23,
    fontweight="bold",
    color=NAVY,
)

ax.text(
    7, 0.25,
    "Reconstructed observation keys and target labels matched the saved dataset.",
    ha="center",
    fontsize=14,
)

save(fig, "03_data_attrition.png")

print("\nInitial presentation figures generated.")



# 04: Exceptional market closure

fig, ax = plt.subplots(figsize=(12, 4.5))

ax.set_xlim(0, 12)
ax.set_ylim(0, 4.5)
ax.axis("off")

days = [
    (2, "January 8", "Market open", BLUE),
    (6, "January 9", "Market closed", RED),
    (10, "January 10", "Market open", BLUE),
]

ax.plot(
    [2, 10], [2.2, 2.2],
    color=GRAY,
    linewidth=2,
    linestyle="--",
)

for x, date, status, color in days:
    ax.scatter(
        x, 2.2,
        s=400,
        color=color,
        marker="X" if status == "Market closed" else "o",
        zorder=5,
    )

    ax.text(
        x, 3.0, date,
        ha="center",
        fontsize=23,
        fontweight="bold",
        color=NAVY,
    )

    ax.text(
        x, 1.45, status,
        ha="center",
        fontsize=17,
        fontweight="bold",
        color=color,
    )

ax.annotate(
    "",
    xy=(9.8, 3.65),
    xytext=(2.2, 3.65),
    arrowprops={
        "arrowstyle": "->",
        "color": BLUE,
        "linewidth": 2.5,
        "connectionstyle": "arc3,rad=-0.12",
    },
)

ax.text(
    6, 4.15,
    "Consecutive trading sessions",
    ha="center",
    fontsize=20,
    fontweight="bold",
    color=BLUE,
)

ax.text(
    6, 0.95,
    "National day of mourning for Jimmy Carter",
    ha="center",
    fontsize=15,
)

ax.text(
    6, 0.25,
    "2025 | Exchange closure, not a missing price observation",
    ha="center",
    fontsize=15,
    color=NAVY,
)

save(fig, "04_market_closure.png")


# 05: Missing trading session

fig, ax = plt.subplots(figsize=(12, 4.5))

ax.set_xlim(0, 12)
ax.set_ylim(0, 4.5)
ax.axis("off")

days = [
    (2, "Monday", "$100", BLUE),
    (6, "Tuesday", "Missing", RED),
    (10, "Wednesday", "$103", BLUE),
]

ax.plot(
    [2, 10], [2.2, 2.2],
    color=GRAY,
    linewidth=2,
    linestyle="--",
)

for x, date, price, color in days:
    ax.scatter(
        x, 2.2,
        s=400,
        color=color,
        marker="X" if price == "Missing" else "o",
        zorder=5,
    )

    ax.text(
        x, 3.0, date,
        ha="center",
        fontsize=23,
        fontweight="bold",
        color=NAVY,
    )

    ax.text(
        x, 1.45, price,
        ha="center",
        fontsize=21,
        fontweight="bold",
        color=color,
    )

ax.annotate(
    "",
    xy=(9.8, 3.65),
    xytext=(2.2, 3.65),
    arrowprops={
        "arrowstyle": "->",
        "color": RED,
        "linewidth": 2.5,
        "connectionstyle": "arc3,rad=-0.12",
    },
)

ax.text(
    6, 4.15,
    "3% change across two trading sessions",
    ha="center",
    fontsize=20,
    fontweight="bold",
    color=RED,
)

ax.text(
    6, 0.85,
    "Monday's next session target is unavailable.",
    ha="center",
    fontsize=19,
    fontweight="bold",
    color=NAVY,
)

ax.text(
    6, 0.25,
    "Illustrative example | Missing prices are not imputed",
    ha="center",
    fontsize=14,
)

save(fig, "05_missing_session.png")


# 06: Price quality exclusions

quality = pd.read_csv(DATA / "quality_exclusions.csv")
quality = quality.sort_values("observations")

assert quality["observations"].sum() == 4545

fig, ax = plt.subplots(figsize=(11, 5.5))

bars = ax.barh(
    quality["reason"],
    quality["observations"],
    color=BLUE,
    height=0.6,
)

ax.bar_label(
    bars,
    labels=[f"{v:,}" for v in quality["observations"]],
    padding=8,
    fontsize=18,
    fontweight="bold",
)

ax.set_xlim(0, 2600)
ax.set_xlabel("Observations excluded")

ax.set_title(
    "4,545 price quality exclusions",
    fontweight="bold",
    color=NAVY,
    pad=18,
)

ax.grid(axis="x", alpha=0.15)
ax.set_axisbelow(True)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)

fig.tight_layout()

save(fig, "06_quality_exclusions.png")


# 07: Missing predictor observations

missing = pd.read_csv(DATA / "missing_values.csv")

labels = {
    "return_1d": "1 session return",
    "return_5d": "5 session return",
    "return_10d": "10 session return",
    "return_20d": "20 session return",
    "relative_volume_20": "20 session relative volume",
    "volatility_20": "20 session volatility",
    "target": "Prediction target",
}

missing["label"] = missing["feature"].map(labels)

fig, ax = plt.subplots(figsize=(12, 6.5))

bars = ax.barh(
    missing["label"],
    missing["missing"],
    color=[
        RED if feature == "target" else BLUE
        for feature in missing["feature"]
    ],
    height=0.6,
)

ax.invert_yaxis()

ax.bar_label(
    bars,
    labels=[f"{v:,}" for v in missing["missing"]],
    padding=8,
    fontsize=17,
    fontweight="bold",
)

ax.set_xlim(0, 9600)
ax.set_xlabel("Observations with missing values")

ax.set_title(
    "Longer historical windows require more complete data",
    fontweight="bold",
    color=NAVY,
    pad=18,
)

ax.grid(axis="x", alpha=0.15)
ax.set_axisbelow(True)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)

fig.text(
    0.5, 0.01,
    "Counts overlap across predictors. "
    "8,473 unique observations were excluded.",
    ha="center",
    fontsize=14,
)

fig.tight_layout(rect=[0, 0.06, 1, 1])

save(fig, "07_missing_values.png")

print("\nSeven presentation figures generated.")




# 08: Historical membership and survivorship bias

fig, ax = plt.subplots(figsize=(12, 5.5))

ax.set_xlim(2015.5, 2026.2)
ax.set_ylim(-0.8, 4.2)

ax.axvspan(2016, 2025.9, color=BLUE, alpha=0.035)

examples = [
    (3, 2016, 2025.9, "Continuous member"),
    (2, 2016, 2020, "Former member"),
    (1, 2020, 2025.9, "Later addition"),
    (0, 2018, 2023, "Temporary member"),
]

for y, start, end, label in examples:
    ax.plot(
        [start, end], [y, y],
        color=BLUE,
        linewidth=12,
        solid_capstyle="butt",
    )

    ax.scatter(
        start, y,
        color=NAVY,
        s=60,
        zorder=5,
    )

    if end < 2025.9:
        ax.scatter(
            end, y,
            color=RED,
            marker="X",
            s=100,
            zorder=5,
        )

ax.set_yticks(
    [3, 2, 1, 0],
    [example[3] for example in examples],
)

ax.set_xticks(range(2016, 2026))

ax.set_title(
    "Index membership changes over time",
    fontweight="bold",
    color=NAVY,
    pad=20,
)

ax.set_xlabel("Calendar year")

ax.grid(axis="x", alpha=0.15)
ax.set_axisbelow(True)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)

fig.text(
    0.5, 0.015,
    "Illustrative membership intervals | "
    "Only observations during active membership are eligible.",
    ha="center",
    fontsize=14,
)

fig.tight_layout(rect=[0, 0.07, 1, 1])

save(fig, "08_historical_membership.png")


# 09: Historical data coverage

coverage = pd.read_csv(
    "outputs/gpu/expanded/historical_coverage.csv"
)

fig, ax = plt.subplots(figsize=(12, 5.5))

ax.plot(
    coverage["year"],
    coverage["baseline_pct"],
    color=BLUE,
    marker="o",
    linewidth=3,
    markersize=8,
    label="Modeling dataset",
)

ax.plot(
    coverage["year"],
    coverage["recovered_pct"],
    color=RED,
    marker="s",
    linestyle="--",
    linewidth=2,
    markersize=6,
    label="Ticker recovery sensitivity",
)

ax.axhline(
    100,
    color=GRAY,
    linestyle=":",
    linewidth=2,
)

ax.fill_between(
    coverage["year"],
    coverage["baseline_pct"],
    100,
    color=GRAY,
    alpha=0.10,
)

for _, row in coverage.iloc[[0, -1]].iterrows():
    ax.annotate(
        f'{row["baseline_pct"]:.1f}%',
        (row["year"], row["baseline_pct"]),
        xytext=(0, -23),
        textcoords="offset points",
        ha="center",
        fontsize=18,
        fontweight="bold",
        color=BLUE,
    )

ax.set_ylim(60, 104)
ax.set_xticks(coverage["year"])
ax.set_yticks(range(60, 101, 10))
ax.set_yticklabels(
    [f"{v}%" for v in range(60, 101, 10)]
)

ax.set_ylabel("Historical observation coverage")

ax.set_title(
    "Historical coverage improves over time",
    fontweight="bold",
    color=NAVY,
    pad=18,
)

ax.legend(
    loc="lower right",
    frameon=False,
    fontsize=13,
)

ax.grid(axis="y", alpha=0.15)
ax.set_axisbelow(True)

fig.text(
    0.5, 0.01,
    "Ticker recovery is a separate sensitivity analysis "
    "and is not included in reported model results.",
    ha="center",
    fontsize=13,
)

fig.tight_layout(rect=[0, 0.06, 1, 1])

save(fig, "09_historical_coverage.png")


# 10: Feature engineering expansion

fig, ax = plt.subplots(figsize=(12, 5.5))

ax.set_xlim(0, 12)
ax.set_ylim(0, 6)
ax.axis("off")

ax.text(
    2, 4.6, "6",
    ha="center",
    fontsize=70,
    fontweight="bold",
    color=NAVY,
)

ax.text(
    2, 3.5, "Original predictors",
    ha="center",
    fontsize=20,
    fontweight="bold",
)

ax.text(
    2, 2.3,
    "Historical returns\nRelative volume\nVolatility",
    ha="center",
    va="center",
    fontsize=17,
    linespacing=1.6,
)

ax.annotate(
    "",
    xy=(5.3, 3.8),
    xytext=(4, 3.8),
    arrowprops={
        "arrowstyle": "->",
        "linewidth": 3,
        "color": GRAY,
    },
)

ax.text(
    8.6, 4.6, "30",
    ha="center",
    fontsize=70,
    fontweight="bold",
    color=BLUE,
)

ax.text(
    8.6, 3.5, "Expanded predictors",
    ha="center",
    fontsize=20,
    fontweight="bold",
)

ax.text(
    8.6, 2.1,
    "Momentum and trend\n"
    "Volatility and downside risk\n"
    "Intraday price behavior\n"
    "Trading volume\n"
    "Market context",
    ha="center",
    va="center",
    fontsize=17,
    linespacing=1.4,
)

ax.text(
    6, 0.25,
    "All predictors use information available "
    "by the current market close.",
    ha="center",
    fontsize=16,
    color=NAVY,
)

save(fig, "10_feature_expansion.png")


# 11: Chronological experimental design

fig, ax = plt.subplots(figsize=(12, 5.5))

ax.set_xlim(2013.5, 2026.5)
ax.set_ylim(0, 5)
ax.axis("off")

partitions = [
    (2016, 7, BLUE, "Training", "2016-2022"),
    (2023, 1, RED, "Validation", "2023"),
    (2024, 2, GRAY, "Test", "2024-2025"),
]

for start, width, color, label, years in partitions:
    ax.barh(
        3.1,
        width,
        left=start,
        height=0.8,
        color=color,
        edgecolor="white",
        linewidth=2,
    )

    ax.text(
        start + width / 2,
        3.1,
        years,
        ha="center",
        va="center",
        fontsize=16,
        fontweight="bold",
        color="white" if color != GRAY else NAVY,
    )

    ax.text(
        start + width / 2,
        3.85,
        label,
        ha="center",
        fontsize=16,
        fontweight="bold",
        color=NAVY,
    )

ax.text(
    2013.7, 2.2,
    "Phase 1",
    fontsize=17,
    fontweight="bold",
    color=NAVY,
)

ax.plot(
    [2016, 2026], [2.25, 2.25],
    color=NAVY,
    linewidth=3,
)

ax.text(
    2021, 1.85,
    "Model development and independent testing",
    ha="center",
    fontsize=14,
)

ax.text(
    2013.7, 1.2,
    "Phase 2",
    fontsize=17,
    fontweight="bold",
    color=BLUE,
)

ax.plot(
    [2016, 2024], [1.25, 1.25],
    color=BLUE,
    linewidth=3,
)

ax.text(
    2020, 0.85,
    "Expanded features and optimization",
    ha="center",
    fontsize=14,
)

ax.plot(
    [2024, 2026], [1.25, 1.25],
    color=GRAY,
    linewidth=2,
    linestyle=":",
)

ax.text(
    2025, 0.85,
    "Not evaluated",
    ha="center",
    fontsize=13,
    color=NAVY,
)

ax.text(
    2021, 0.15,
    "Chronological partitions | "
    "Targets crossing partition boundaries excluded",
    ha="center",
    fontsize=14,
    color=NAVY,
)

save(fig, "11_experimental_design.png")

print("\nEleven presentation figures generated.")



# 12: Why accuracy is misleading

test = pd.read_csv("outputs/metrics/test_comparison.csv")
validation = pd.read_csv("outputs/metrics/validation_comparison.csv")
selected = pd.read_csv("outputs/metrics/selected_model.csv")

benchmark = test.loc[
    test["model"] == "All Negative"
].iloc[0]

selected_name = selected["model"].iloc[0]

forest = test.loc[
    (test["model"] == selected_name)
    & (test["configuration"] == "Optimized")
].iloc[0]

fig, ax = plt.subplots(figsize=(12, 5.5))

metrics = ["accuracy", "recall", "f1"]

labels = [
    "Accuracy",
    "Positive event recall",
    "F1 score",
]

positions = list(range(len(metrics)))

left = ax.bar(
    [x - 0.19 for x in positions],
    [benchmark[m] * 100 for m in metrics],
    width=0.36,
    color=GRAY,
    label="Always predict negative",
)

right = ax.bar(
    [x + 0.19 for x in positions],
    [forest[m] * 100 for m in metrics],
    width=0.36,
    color=BLUE,
    label="Selected Random Forest",
)

for bars in [left, right]:
    ax.bar_label(
        bars,
        fmt="%.1f%%",
        padding=5,
        fontsize=17,
        fontweight="bold",
    )

ax.set_xticks(positions, labels)
ax.set_ylim(0, 100)
ax.set_ylabel("Metric value (%)")

ax.set_title(
    "High accuracy can conceal poor predictive performance",
    color=NAVY,
    fontweight="bold",
    pad=20,
)

ax.legend(
    loc="upper center",
    ncol=2,
    frameon=False,
    fontsize=14,
)

ax.grid(axis="y", alpha=0.15)
ax.set_axisbelow(True)

fig.text(
    0.5, 0.015,
    "Independent test period: 2024-2025 | "
    "Random Forest threshold selected on 2023 validation data.",
    ha="center",
    fontsize=13,
)

fig.tight_layout(rect=[0, 0.07, 1, 1])

save(fig, "12_accuracy_trap.png")


# 13: Independent test performance

models = test.loc[
    test["configuration"] == "Optimized"
].copy()

models = models.sort_values("average_precision")

baseline_ap = benchmark["average_precision"]

fig, ax = plt.subplots(figsize=(12, 5.5))

bars = ax.barh(
    models["model"],
    models["average_precision"],
    color=[
        BLUE if name == selected_name else GRAY
        for name in models["model"]
    ],
    height=0.58,
)

ax.axvline(
    baseline_ap,
    color=RED,
    linestyle="--",
    linewidth=2.5,
    label=f"Random benchmark: {baseline_ap:.4f}",
)

ax.bar_label(
    bars,
    labels=[
        f"{value:.4f}"
        for value in models["average_precision"]
    ],
    padding=8,
    fontsize=19,
    fontweight="bold",
)

lift = (
    forest["average_precision"] / baseline_ap - 1
) * 100

ax.set_xlim(0, 0.36)
ax.set_xlabel("Average precision (higher is better)")

ax.set_title(
    f"Random Forest exceeds random benchmark AP by {lift:.1f}%",
    fontweight="bold",
    color=NAVY,
    pad=20,
)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.19),
    frameon=False,
    fontsize=14,
)

ax.grid(axis="x", alpha=0.15)
ax.set_axisbelow(True)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)

fig.text(
    0.5, 0.015,
    "Independent test: 2024-2025 | "
    f"{int(forest[['tp', 'tn', 'fp', 'fn']].sum()):,} observations",
    ha="center",
    fontsize=14,
)

fig.tight_layout(rect=[0, 0.13, 1, 1])

save(fig, "13_independent_test.png")


# 14: Validation model comparison

expanded_dir = Path("outputs/gpu/expanded")

gpu = pd.read_csv(
    "outputs/gpu/gpu_validation.csv"
)

expanded = pd.read_csv(
    expanded_dir / "expanded_validation.csv"
)

ablation = pd.read_csv(
    expanded_dir / "expanded_ablation.csv"
)

ensemble = pd.read_csv(
    expanded_dir / "ensemble_comparison.csv"
)

original = validation.loc[
    validation["configuration"] == "Optimized"
].set_index("model")

validation_baseline = validation.loc[
    validation["model"] == "All Negative",
    "average_precision",
].iloc[0]

comparison = pd.DataFrame([
    (
        "Decision Tree",
        original.loc["Decision Tree", "average_precision"],
        GRAY,
    ),
    (
        "Logistic Regression",
        original.loc["Logistic Regression", "average_precision"],
        GRAY,
    ),
    (
        "Random Forest",
        original.loc["Random Forest", "average_precision"],
        GRAY,
    ),
    (
        "GPU XGBoost (6 predictors)",
        gpu["average_precision"].iloc[0],
        GRAY,
    ),
    (
        "GPU XGBoost (30 predictors)",
        expanded["average_precision"].iloc[0],
        BLUE,
    ),
    (
        "Volatility only (8 predictors)",
        ablation.loc[
            ablation["experiment"] == "Volatility only",
            "average_precision",
        ].iloc[0],
        BLUE,
    ),
    (
        "Without market (25 predictors)",
        ablation.loc[
            ablation["experiment"] == "Without market",
            "average_precision",
        ].iloc[0],
        BLUE,
    ),
    (
        "Best ensemble",
        ensemble["average_precision"].max(),
        GREEN,
    ),
], columns=["model", "ap", "color"])

comparison = comparison.sort_values("ap")

fig, ax = plt.subplots(figsize=(13, 7))

bars = ax.barh(
    comparison["model"],
    comparison["ap"],
    color=comparison["color"],
    height=0.65,
)

ax.axvline(
    validation_baseline,
    color=RED,
    linestyle="--",
    linewidth=2.5,
    label=f"Random benchmark: {validation_baseline:.4f}",
)

ax.bar_label(
    bars,
    labels=[f"{v:.5f}" for v in comparison["ap"]],
    padding=7,
    fontsize=16,
    fontweight="bold",
)

ax.set_xlim(0, 0.36)
ax.set_xlabel("Average precision")

ax.set_title(
    "Expanded models achieve higher validation performance",
    fontweight="bold",
    color=NAVY,
    pad=18,
)

ax.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, -0.19),
    frameon=False,
    fontsize=13,
)

ax.grid(axis="x", alpha=0.15)
ax.set_axisbelow(True)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0)

fig.text(
    0.5, 0.015,
    "2023 validation results | "
    "Expanded models have not undergone independent testing.",
    ha="center",
    fontsize=14,
)

fig.tight_layout(rect=[0, 0.13, 1, 1])

save(fig, "14_validation_comparison.png")


# 15: GPU hyperparameter optimization

trials = pd.read_csv(
    expanded_dir / "optuna_trials.csv"
)

trials = trials.loc[
    trials["state"] == "COMPLETE"
].sort_values("number").copy()

trials["trial"] = trials["number"] + 1
trials["best_so_far"] = trials["value"].cummax()

best = trials.loc[trials["value"].idxmax()]

fig, ax = plt.subplots(figsize=(12, 6))

ax.scatter(
    trials["trial"],
    trials["value"],
    color=GRAY,
    alpha=0.35,
    s=18,
    label="Individual trials",
)

ax.step(
    trials["trial"],
    trials["best_so_far"],
    where="post",
    color=BLUE,
    linewidth=3,
    label="Best result so far",
)

ax.scatter(
    best["trial"],
    best["value"],
    color=RED,
    marker="*",
    s=280,
    zorder=5,
)

ax.annotate(
    f"Best trial: {int(best['trial'])}\n"
    f"Average precision: {best['value']:.4f}",
    xy=(best["trial"], best["value"]),
    xytext=(0.56, 0.70),
    textcoords="axes fraction",
    fontsize=16,
    fontweight="bold",
    color=NAVY,
    arrowprops={
        "arrowstyle": "->",
        "color": RED,
        "linewidth": 2,
    },
    bbox={
        "facecolor": "white",
        "edgecolor": "none",
        "alpha": 0.9,
    },
)

ax.set_xlabel("Hyperparameter trial")
ax.set_ylabel("Mean walk forward average precision")

ax.set_title(
    f"{len(trials):,} trials across three chronological folds",
    fontweight="bold",
    color=NAVY,
    pad=18,
)

ax.legend(
    loc="lower right",
    frameon=False,
    fontsize=13,
)

ax.grid(alpha=0.15)
ax.set_axisbelow(True)

fig.text(
    0.5, 0.015,
    f"{len(trials) * 3:,} model fits | NVIDIA RTX 5070 | "
    "Evaluation folds: 2020, 2021 and 2022",
    ha="center",
    fontsize=14,
)

fig.tight_layout(rect=[0, 0.07, 1, 1])

save(fig, "15_gpu_optimization.png")

print("\nFifteen presentation figures generated.")
