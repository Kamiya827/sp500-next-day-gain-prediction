
from pathlib import Path
import math

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
METRICS = ROOT / "outputs/metrics/test_comparison.csv"
OUTPUT = ROOT / "outputs/figures/presentationfigs/21_confusion_matrix.png"

# Load independent test results
results = pd.read_csv(METRICS)

selected = results.loc[
    (results["model"] == "Random Forest")
    & (results["configuration"] == "Optimized")
]

assert len(selected) == 1

row = selected.iloc[0]

tn = int(row["tn"])
fp = int(row["fp"])
fn = int(row["fn"])
tp = int(row["tp"])

total = tn + fp + fn + tp

# Validate reported metrics
assert math.isclose(tp / (tp + fp), row["precision"])
assert math.isclose(tp / (tp + fn), row["recall"])
assert math.isclose((tp + tn) / total, row["accuracy"])

counts = np.array([[tn, fp], [fn, tp]])

labels = [
    ["True negatives", "False positives"],
    ["False negatives", "True positives"],
]

# Presentation styling
NAVY = "#142B45"
GRAY = "#555555"
BLUE = "#DCEBF3"
ORANGE = "#F5E4D5"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "text.color": NAVY,
    "axes.labelcolor": NAVY,
    "xtick.color": NAVY,
    "ytick.color": NAVY,
})

fig, ax = plt.subplots(figsize=(8, 6), facecolor="white")

# Color cells by classification correctness
colors = np.array([[0, 1], [1, 0]])
cmap = ListedColormap([BLUE, ORANGE])

ax.imshow(colors, cmap=cmap, vmin=0, vmax=1)

# Add counts and classification labels
for i in range(2):
    for j in range(2):
        ax.text(
            j, i - 0.08,
            f"{counts[i, j]:,}",
            ha="center",
            va="center",
            fontsize=27,
            fontweight="bold",
            color=NAVY,
        )

        ax.text(
            j, i + 0.17,
            labels[i][j],
            ha="center",
            va="center",
            fontsize=12,
            color=GRAY,
        )

ax.set_xticks([0, 1], ["Negative", "Positive"])
ax.set_yticks([0, 1], ["Negative", "Positive"])

ax.xaxis.tick_top()
ax.xaxis.set_label_position("top")

ax.set_xlabel("Predicted class", labelpad=12)
ax.set_ylabel("Actual class", labelpad=12)

ax.tick_params(length=0, pad=8)

# White separators between cells
ax.axhline(0.5, color="white", linewidth=4)
ax.axvline(0.5, color="white", linewidth=4)

for spine in ax.spines.values():
    spine.set_visible(False)

fig.suptitle(
    "Random Forest confusion matrix",
    fontsize=20,
    fontweight="bold",
    color=NAVY,
    y=0.97,
)

fig.text(
    0.5, 0.91,
    f"Independent test (2024–2025) | "
    f"Threshold = {row['threshold']:.2f}",
    ha="center",
    fontsize=12,
    color=GRAY,
)

fig.text(
    0.5, 0.045,
    f"Total observations: {total:,}",
    ha="center",
    fontsize=12,
    color=GRAY,
)

fig.subplots_adjust(
    left=0.20,
    right=0.95,
    top=0.76,
    bottom=0.12,
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(
    OUTPUT,
    dpi=300,
    bbox_inches="tight",
    facecolor="white",
)

plt.close(fig)

print(f"Saved: {OUTPUT}")
print(f"TN: {tn:,}")
print(f"FP: {fp:,}")
print(f"FN: {fn:,}")
print(f"TP: {tp:,}")
print(f"Total: {total:,}")
print("Metric validation passed.")
