from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd
import numpy as np

OUTPUT = Path("outputs/figures/phase2")
OUTPUT.mkdir(parents=True, exist_ok=True)

BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
GRAY = "#999999"
BLACK = "#222222"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})


# Research workflow

fig, ax = plt.subplots(figsize=(12, 10))

ax.set_xlim(0, 12)
ax.set_ylim(0, 11)
ax.axis("off")


def box(x, y, w, h, title, detail, color=BLUE):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor=color,
        edgecolor=color,
        alpha=0.10,
    )

    ax.add_patch(patch)

    outline = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="none",
        edgecolor=color,
        linewidth=1.8,
    )

    ax.add_patch(outline)

    ax.text(
        x + w / 2, y + h * 0.70,
        title,
        ha="center", va="center",
        fontsize=13, fontweight="bold",
        color=BLACK,
    )

    ax.text(
        x + w / 2, y + h * 0.30,
        detail,
        ha="center", va="center",
        fontsize=10.5,
        color=BLACK,
    )


def arrow(x1, y1, x2, y2):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={
            "arrowstyle": "->",
            "color": BLACK,
            "linewidth": 1.5,
        },
    )


ax.text(
    6, 10.65,
    "Research Plan and Analytical Workflow",
    ha="center",
    fontsize=20,
    fontweight="bold",
)

box(
    2, 9.0, 8, 1.15,
    "Historical Data Acquisition",
    "S&P 500 membership records and daily OHLCV prices",
)

arrow(6, 9.0, 6, 8.65)

box(
    2, 7.5, 8, 1.15,
    "Data Cleaning and Validation",
    "Missing prices, ticker identities, trading sessions and quality checks",
)

arrow(6, 7.5, 6, 7.15)

box(
    2, 6.0, 8, 1.15,
    "Feature and Target Construction",
    "Historical price and volume features; next day gain of at least 1%",
)

arrow(6, 6.0, 6, 5.65)

box(
    0.35, 4.5, 3.55, 1.15,
    "Training",
    "2016 to 2022",
    BLUE,
)

box(
    4.225, 4.5, 3.55, 1.15,
    "Validation",
    "2023",
    ORANGE,
)

box(
    8.1, 4.5, 3.55, 1.15,
    "Original Test",
    "2024 to 2025",
    GREEN,
)

arrow(6, 6.0, 2.125, 5.65)
arrow(6, 6.0, 9.875, 5.65)

box(
    0.35, 2.45, 5.45, 1.45,
    "Phase 1: Original Models",
    "Six features and statistical models\n"
    "Frozen evaluation on 2024 to 2025",
    GREEN,
)

box(
    6.2, 2.45, 5.45, 1.45,
    "Phase 2: Model Development",
    "Expanded features and GPU optimization\n"
    "Ablation and exploratory 2023 validation",
    BLUE,
)

arrow(2.125, 4.5, 2.125, 3.9)
arrow(2.125, 4.5, 7.0, 3.9)
arrow(6, 4.5, 4.5, 3.9)
arrow(6, 4.5, 8.925, 3.9)
arrow(9.875, 4.5, 5.4, 3.9)

box(
    2, 0.65, 8, 1.2,
    "Interpretation and Limitations",
    "Predictive performance, probability reliability and data coverage",
    GRAY,
)

arrow(3.075, 2.45, 4.5, 1.85)
arrow(8.925, 2.45, 7.5, 1.85)

fig.savefig(
    OUTPUT / "07_research_workflow.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

print("Saved: 07_research_workflow.png")


# Historical dataset coverage

coverage = pd.DataFrame({
    "year": list(range(2016, 2026)),
    "expected": [
        127002, 126744, 126741, 127260, 127767,
        127260, 126437, 125750, 126757, 125752,
    ],
    "baseline": [
        89633, 100621, 102883, 106876, 111310,
        113367, 115759, 118117, 120745, 121151,
    ],
    "recovered": [
        91718, 103016, 105527, 109280, 113261,
        115131, 116835, 118803, 121054, 121366,
    ],
})

coverage["baseline_pct"] = (
    coverage["baseline"] / coverage["expected"] * 100
)

coverage["recovered_pct"] = (
    coverage["recovered"] / coverage["expected"] * 100
)

assert coverage["baseline"].sum() == 1100462
assert coverage["recovered"].sum() == 1115991
assert coverage["expected"].sum() == 1267470

coverage.to_csv(
    "outputs/gpu/expanded/historical_coverage.csv",
    index=False,
)

fig, ax = plt.subplots(figsize=(11, 6))

ax.fill_between(
    coverage["year"],
    coverage["baseline_pct"],
    100,
    color=GRAY,
    alpha=0.12,
    label="Observations not retained",
)

ax.plot(
    coverage["year"],
    coverage["baseline_pct"],
    color=BLUE,
    linewidth=3,
    marker="o",
    markersize=7,
    label="Baseline modeling dataset",
)

ax.plot(
    coverage["year"],
    coverage["recovered_pct"],
    color=ORANGE,
    linewidth=2,
    linestyle="--",
    marker="s",
    markersize=5,
    label="Ticker recovery sensitivity dataset",
)

ax.axhline(
    100,
    color=BLACK,
    linewidth=1,
    linestyle=":",
    label="Complete expected coverage",
)

for index in [0, 9]:
    row = coverage.iloc[index]

    ax.annotate(
        f"{row['baseline_pct']:.1f}%",
        (row["year"], row["baseline_pct"]),
        xytext=(0, -22),
        textcoords="offset points",
        ha="center",
        color=BLUE,
        fontweight="bold",
    )

ax.set_title(
    "Historical Data Coverage Improves Over Time",
    fontsize=18,
    fontweight="bold",
    pad=15,
)

ax.set_xlabel("Year")
ax.set_ylabel("Expected observations retained (%)")
ax.set_xticks(coverage["year"])
ax.set_ylim(0, 105)

ax.grid(axis="y", alpha=0.2)
ax.legend(loc="lower right", frameon=False)

fig.text(
    0.5, 0.01,
    "Coverage reflects missing price histories, quality exclusions, "
    "feature requirements and target availability.",
    ha="center",
    fontsize=10,
    color=BLACK,
)

fig.tight_layout(rect=[0, 0.05, 1, 1])

fig.savefig(
    OUTPUT / "08_historical_coverage.png",
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)

print("Saved: 08_historical_coverage.png")

print("\nHistorical coverage:")
print(coverage.to_string(index=False))

print("\nBoth additional figures generated.")
