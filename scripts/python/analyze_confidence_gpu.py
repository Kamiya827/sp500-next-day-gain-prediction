import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

OUTPUT = Path("outputs/gpu/expanded")

data = pd.read_csv(
    OUTPUT / "calibration_evaluation_predictions.csv"
)

p = data["Platt scaling"].to_numpy()
y = data["target"].to_numpy()

assert len(data) == 59279
assert np.isfinite(p).all()
assert ((p >= 0) & (p <= 1)).all()

positive_rate = y.mean()

results = []

for threshold in [
    0.15, 0.20, 0.22, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50,
]:
    selected = p >= threshold
    count = int(selected.sum())

    precision = (
        float(y[selected].mean())
        if count > 0 else np.nan
    )

    results.append({
        "threshold": threshold,
        "selected_observations": count,
        "coverage": count / len(y),
        "mean_probability": (
            float(p[selected].mean())
            if count > 0 else np.nan
        ),
        "precision": precision,
        "recall": recall_score(y, selected),
        "f1": f1_score(y, selected),
        "lift": precision / positive_rate,
    })

threshold_results = pd.DataFrame(results)

print("PROBABILITY THRESHOLD ANALYSIS")
print(threshold_results.to_string(index=False))

ranked = data.sort_values(
    ["Platt scaling", "date", "ticker"],
    ascending=[False, True, True],
)

results = []

for fraction in [
    1.00, 0.50, 0.25, 0.10,
    0.05, 0.01, 0.005,
]:
    count = int(np.ceil(len(ranked) * fraction))
    selected = ranked.head(count)

    precision = selected["target"].mean()

    results.append({
        "top_fraction": fraction,
        "observations": count,
        "minimum_probability": (
            selected["Platt scaling"].min()
        ),
        "mean_probability": (
            selected["Platt scaling"].mean()
        ),
        "precision": precision,
        "lift": precision / positive_rate,
    })

coverage_results = pd.DataFrame(results)

print("\nPRECISION BY TOP RANKED FRACTION")
print(coverage_results.to_string(index=False))

daily_results = []

for fraction in [0.10, 0.05, 0.01]:
    selected = (
        data.sort_values(
            ["date", "Platt scaling", "ticker"],
            ascending=[True, False, True],
        )
        .groupby("date", group_keys=False)
        .apply(
            lambda g: g.head(
                int(np.ceil(len(g) * fraction))
            ),
            include_groups=False,
        )
    )

    precision = selected["target"].mean()

    daily_results.append({
        "daily_top_fraction": fraction,
        "observations": len(selected),
        "coverage": len(selected) / len(data),
        "mean_probability": (
            selected["Platt scaling"].mean()
        ),
        "precision": precision,
        "lift": precision / positive_rate,
    })

daily_results = pd.DataFrame(daily_results)

print("\nDAILY CROSS SECTIONAL SELECTION")
print(daily_results.to_string(index=False))

data["event_probability"] = p
data["non_event_probability"] = 1 - p

data["relative_event_likelihood"] = (
    p / positive_rate
)

data["probability_band"] = pd.cut(
    p,
    bins=[0, 0.15, 0.20, 0.25, 0.30, 0.40, 1],
    labels=[
        "Below 15%",
        "15% to 20%",
        "20% to 25%",
        "25% to 30%",
        "30% to 40%",
        "Above 40%",
    ],
    include_lowest=True,
)

bands = data.groupby(
    "probability_band", observed=True
).agg(
    observations=("target", "size"),
    mean_probability=("event_probability", "mean"),
    observed_positive_rate=("target", "mean"),
).reset_index()

bands["lift"] = (
    bands["observed_positive_rate"] / positive_rate
)

print("\nEMPIRICAL PROBABILITY BANDS")
print(bands.to_string(index=False))

threshold_results.to_csv(
    OUTPUT / "confidence_thresholds.csv",
    index=False,
)

coverage_results.to_csv(
    OUTPUT / "confidence_coverage.csv",
    index=False,
)

daily_results.to_csv(
    OUTPUT / "confidence_daily_selection.csv",
    index=False,
)

bands.to_csv(
    OUTPUT / "confidence_bands.csv",
    index=False,
)

data.to_csv(
    OUTPUT / "confidence_predictions.csv",
    index=False,
)

print("\nAll confidence analysis artifacts saved.")
