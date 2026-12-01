from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

GPU = Path("outputs/gpu")
SOURCE = GPU / "expanded"
OUTPUT = Path("outputs/figures/phase2")

OUTPUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 16,
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

BLUE = "#0072B2"
NAVY = "#E69F00"
GRAY = "#999999"
GREEN = "#009E73"
RED = "#D55E00"


def save(fig, filename):
    path = OUTPUT / filename
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# Model performance comparison

benchmark = pd.read_csv(
    GPU / "expanded_feature_benchmark.csv"
)

ablation = pd.read_csv(
    SOURCE / "expanded_ablation.csv"
).set_index("experiment")

ensemble = pd.read_csv(
    SOURCE / "ensemble_comparison.csv"
).set_index("model")

validation = pd.read_csv(
    SOURCE / "expanded_validation.csv"
)

models = [
    ("Random ranking", 28198 / 117641),
    ("Logistic regression", 0.297186),
    ("Random forest", 0.298900),
    ("XGBoost, 6 features", 0.299104),
    ("GPU tuned, 6 features", 0.298588),
    ("Expanded, untuned", 0.308611),
    ("Expanded, tuned", validation["average_precision"].iloc[0]),
    ("Selected 25 features", ablation.loc[
        "Without market", "average_precision"
    ]),
    ("Best ensemble", ensemble["average_precision"].max()),
]

names = [m[0] for m in models]
values = [m[1] for m in models]

fig, ax = plt.subplots(figsize=(11, 7))

bars = ax.barh(
    names,
    values,
    color=[GRAY] * 5 + [BLUE] * 2 + [GREEN, GRAY],
)

ax.invert_yaxis()
ax.set_xlim(0, 0.35)
ax.set_xlabel("Average precision")
ax.set_title("Expanded Features Improve Predictive Performance\n2023 Validation Dataset")
ax.bar_label(bars, fmt="%.5f", padding=5)
ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)

save(fig, "01_model_performance.png")


# Hyperparameter optimization

trials = pd.read_csv(
    SOURCE / "optuna_trials.csv"
)

trials = trials.sort_values("number")

if "state" in trials.columns:
    trials = trials[
        trials["state"].astype(str).str.contains("COMPLETE")
    ]

x = trials["number"].to_numpy() + 1
y = trials["value"].to_numpy()

best_so_far = np.maximum.accumulate(y)

fig, ax = plt.subplots(figsize=(11, 6))

ax.scatter(
    x, y,
    s=13,
    alpha=0.30,
    color=GRAY,
    label="Individual trial",
)

ax.plot(
    x,
    best_so_far,
    color=BLUE,
    linewidth=2.5,
    label="Best observed AP",
)

best = np.argmax(y)

ax.scatter(
    x[best],
    y[best],
    color=GREEN,
    s=90,
    zorder=5,
)

ax.annotate(
    f"Trial {x[best]} (ID {x[best]-1})\nAP = {y[best]:.6f}",
    (x[best], y[best]),
    xytext=(-100, -45),
    textcoords="offset points",
    arrowprops={"arrowstyle": "->"},
)

ax.set_title(
    "GPU Hyperparameter Optimization\n"
    "500 Trials Across Three Chronological Folds"
)

ax.set_xlabel("Optimization trial")
ax.set_ylabel("Mean walk-forward average precision")
ax.legend(frameon=False)
ax.grid(alpha=0.2)

save(fig, "02_gpu_optimization.png")


# Feature group ablation

groups = ablation.loc[
    [
        "Without volatility",
        "Without volume",
        "Without intraday",
        "Without momentum",
        "Without market",
    ]
].copy()

labels = [
    name.replace("Without ", "").capitalize()
    for name in groups.index
]

changes = groups["relative_ap_change_pct"]

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.barh(
    labels,
    changes,
    color=[RED if label == "Volatility" else GRAY for label in labels],
)

ax.axvline(0, color="black", linewidth=1)
ax.set_xlim(-8, 1.5)

ax.bar_label(
    bars,
    labels=[f"{v:+.2f}%" for v in changes],
    padding=5,
)

ax.set_xlabel("Relative change in average precision (%)")

ax.set_title(
    "Volatility Is the Dominant Predictive Signal\n"
    "Impact of Removing Each Feature Group"
)

ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)

save(fig, "03_feature_ablation.png")


# Feature importance

importance = pd.read_csv(
    SOURCE / "expanded_importance.csv"
).head(10)

labels = [
    name.replace("_", " ").capitalize()
        .replace("Sma", "SMA")
        .replace("Rsi", "RSI")
        .replace(" 20", " (20d)")
        .replace(" 10", " (10d)")
        .replace(" 14", " (14d)")
        .replace(" 5", " (5d)")
    for name in importance["feature"]
]

values = importance["normalized_gain"] * 100

fig, ax = plt.subplots(figsize=(11, 7))

bars = ax.barh(
    labels,
    values,
    color=[BLUE] * 7 + [GRAY] * 3,
)

ax.invert_yaxis()
ax.set_xlim(0, 24)

ax.bar_label(
    bars,
    labels=[f"{v:.2f}%" for v in values],
    padding=5,
)

ax.set_xlabel("Normalized average split gain (%)")

ax.set_title(
    "Volatility Related Features Dominate Model Importance\n"
    "Full 30 Feature XGBoost Model"
)

ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)

save(fig, "04_feature_importance.png")


# Probability calibration

reliability = pd.read_csv(
    SOURCE / "calibration_reliability.csv"
)

fig, ax = plt.subplots(figsize=(8, 7))

ax.plot(
    [0, 0.5],
    [0, 0.5],
    linestyle="--",
    color="black",
    alpha=0.6,
    label="Perfect calibration",
)

for method, color in [
    ("Uncalibrated", GRAY),
    ("Platt scaling", BLUE),
]:
    subset = reliability[
        reliability["method"] == method
    ].sort_values("mean_probability")

    ax.plot(
        subset["mean_probability"],
        subset["actual_positive_rate"],
        color=color,
        linewidth=2,
        alpha=0.8,
        label=method,
    )

    ax.scatter(
        subset["mean_probability"],
        subset["actual_positive_rate"],
        s=25 + 180 * subset["weight"],
        color=color,
        zorder=4,
    )

ax.annotate(
    "Only 5 observations",
    xy=(0.405264, 0.2),
    xytext=(0.28, 0.12),
    fontsize=10,
    arrowprops={"arrowstyle": "->", "color": GRAY},
)

ax.set_xlim(0, 0.5)
ax.set_ylim(0, 0.5)
ax.set_aspect("equal", adjustable="box")

ax.set_xlabel("Mean predicted probability")
ax.set_ylabel("Observed event frequency")

ax.set_title(
    "Calibration Improves Probability Reliability\n"
    "July to December 2023"
)

ax.legend(frameon=False)
ax.grid(alpha=0.2)

save(fig, "05_calibration_reliability.png")


# Precision versus coverage

coverage = pd.read_csv(
    SOURCE / "confidence_coverage.csv"
).sort_values("top_fraction")

daily = pd.read_csv(
    SOURCE / "confidence_daily_selection.csv"
).sort_values("coverage")

baseline = coverage.loc[
    coverage["top_fraction"] == 1,
    "precision",
].iloc[0]

fig, ax = plt.subplots(figsize=(11, 6))

ax.plot(
    coverage["top_fraction"] * 100,
    coverage["precision"] * 100,
    marker="o",
    linewidth=2.5,
    color=GRAY,
    label="Global retrospective ranking",
)

ax.plot(
    daily["coverage"] * 100,
    daily["precision"] * 100,
    marker="s",
    linewidth=2.5,
    color=BLUE,
    label="Daily stock selection", linestyle="-",
)

ax.axhline(
    baseline * 100,
    linestyle="--",
    color=GRAY,
    label=f"Baseline: {baseline:.2%}",
)

ax.set_xscale("log")
ax.set_xticks([0.5, 1, 5, 10, 25, 50, 100])
ax.set_xticklabels(["0.5", "1", "5", "10", "25", "50", "100"])

ax.set_ylim(18, 45)

ax.annotate(
    "Top 1% daily: 36.16%",
    xy=(1.0543, 36.16),
    xytext=(1.5, 29),
    fontsize=11,
    fontweight="bold",
    color=BLUE,
    arrowprops={"arrowstyle": "->", "color": BLUE},
)

ax.set_xlabel("Selected observations (%)")
ax.set_ylabel("Observed event frequency (%)")

ax.set_title(
    "Selective Predictions Increase Event Frequency\n"
    "July to December 2023"
)

ax.legend(frameon=False)
ax.grid(alpha=0.2)

save(fig, "06_precision_coverage.png")

print("\nAll six Phase 2 figures generated.")
