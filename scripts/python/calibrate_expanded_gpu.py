import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
)

OUTPUT = Path("outputs/gpu/expanded")

data = pd.read_csv(
    OUTPUT / "ensemble_validation_predictions.csv",
    parse_dates=["date", "target_date"],
)

boundary = pd.Timestamp("2023-07-01")

calibration = data.loc[
    (data["date"] < boundary)
    & (data["target_date"] < boundary)
].copy()

evaluation = data.loc[
    data["date"] >= boundary
].copy()

assert calibration["target_date"].max() < evaluation["date"].min()

p_cal = calibration["Without market"].to_numpy()
y_cal = calibration["target"].to_numpy()

p_eval = evaluation["Without market"].to_numpy()
y_eval = evaluation["target"].to_numpy()


def logit(p):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)).reshape(-1, 1)


platt = LogisticRegression(
    C=1e6,
    max_iter=1000,
)

platt.fit(logit(p_cal), y_cal)

isotonic = IsotonicRegression(
    out_of_bounds="clip",
    y_min=0,
    y_max=1,
)

isotonic.fit(p_cal, y_cal)

predictions = {
    "Uncalibrated": p_eval,
    "Platt scaling": platt.predict_proba(
        logit(p_eval)
    )[:, 1],
    "Isotonic regression": isotonic.predict(p_eval),
}


def calibration_bins(labels, probabilities, bins=10):
    frame = pd.DataFrame({
        "target": labels,
        "probability": probabilities,
    })

    frame["bin"] = pd.cut(
        frame["probability"],
        bins=np.linspace(0, 1, bins + 1),
        include_lowest=True,
    )

    result = frame.groupby(
        "bin", observed=True
    ).agg(
        observations=("target", "size"),
        mean_probability=("probability", "mean"),
        actual_positive_rate=("target", "mean"),
    ).reset_index()

    result["absolute_error"] = (
        result["mean_probability"]
        - result["actual_positive_rate"]
    ).abs()

    result["weight"] = (
        result["observations"] / len(frame)
    )

    return result


results = []
reliability = []

for name, probabilities in predictions.items():
    bins = calibration_bins(
        y_eval, probabilities
    )

    ece = (
        bins["absolute_error"] * bins["weight"]
    ).sum()

    results.append({
        "method": name,
        "average_precision": average_precision_score(
            y_eval, probabilities
        ),
        "roc_auc": roc_auc_score(
            y_eval, probabilities
        ),
        "brier_score": brier_score_loss(
            y_eval, probabilities
        ),
        "log_loss": log_loss(
            y_eval,
            np.clip(probabilities, 1e-7, 1 - 1e-7),
        ),
        "ece": ece,
        "mean_probability": probabilities.mean(),
        "actual_positive_rate": y_eval.mean(),
        "minimum_probability": probabilities.min(),
        "maximum_probability": probabilities.max(),
    })

    bins.insert(0, "method", name)
    reliability.append(bins)

    evaluation[name] = probabilities

comparison = pd.DataFrame(results).sort_values(
    "brier_score"
)

print("CALIBRATION PARTITION")
print("Observations:", len(calibration))
print("First date:", calibration["date"].min())
print("Last date:", calibration["date"].max())
print("Positive rate:", y_cal.mean())

print("\nEVALUATION PARTITION")
print("Observations:", len(evaluation))
print("First date:", evaluation["date"].min())
print("Last date:", evaluation["date"].max())
print("Positive rate:", y_eval.mean())

print("\nCALIBRATION COMPARISON")
print(comparison.T.to_string())

print("\nRELIABILITY BINS")
print(
    pd.concat(reliability).to_string(index=False)
)

comparison.to_csv(
    OUTPUT / "calibration_comparison.csv",
    index=False,
)

pd.concat(reliability).to_csv(
    OUTPUT / "calibration_reliability.csv",
    index=False,
)

evaluation.to_csv(
    OUTPUT / "calibration_evaluation_predictions.csv",
    index=False,
)

parameters = {
    "base_model": "Without market",
    "calibration_boundary": str(boundary.date()),
    "platt": {
        "coefficient": float(platt.coef_[0, 0]),
        "intercept": float(platt.intercept_[0]),
    },
    "isotonic": {
        "x_thresholds": isotonic.X_thresholds_.tolist(),
        "y_thresholds": isotonic.y_thresholds_.tolist(),
    },
}

with open(
    OUTPUT / "calibration_parameters.json", "w"
) as file:
    json.dump(parameters, file, indent=2)

print("\nAll calibration artifacts saved.")
