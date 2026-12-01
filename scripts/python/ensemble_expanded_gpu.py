import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

from sklearn.metrics import (
    average_precision_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
    f1_score,
)

from build_expanded_dataset import FEATURES


OUTPUT = Path("outputs/gpu/expanded")

with open(OUTPUT / "expanded_model_metadata.json") as file:
    metadata = json.load(file)

with open(OUTPUT / "ablation_feature_groups.json") as file:
    groups = json.load(file)

train = pd.read_csv("data/interim/train_expanded.csv")
validation = pd.read_csv("data/interim/validation_expanded.csv")

labels = validation["target"].to_numpy()

ablation = pd.read_csv(
    OUTPUT / "expanded_ablation.csv"
).set_index("experiment")

configurations = {
    "Full": ("All 30 features", FEATURES),
    "Volatility": ("Volatility only", groups["volatility"]),
    "Without market": (
        "Without market",
        [f for f in FEATURES if f not in groups["market"]],
    ),
}

predictions = {}

for name, (experiment, features) in configurations.items():
    rounds = int(ablation.loc[experiment, "best_round"])

    dtrain = xgb.DMatrix(
        train[features], label=train["target"]
    )

    dvalidation = xgb.DMatrix(validation[features])

    model = xgb.train(
        metadata["params"],
        dtrain,
        num_boost_round=rounds,
        verbose_eval=False,
    )

    probabilities = model.predict(dvalidation)
    predictions[name] = probabilities

    expected_ap = ablation.loc[
        experiment, "average_precision"
    ]

    actual_ap = average_precision_score(
        labels, probabilities
    )

    assert np.isclose(
        actual_ap, expected_ap,
        rtol=1e-5, atol=1e-7
    ), (name, actual_ap, expected_ap)

    filename = name.lower().replace(" ", "_")

    model.save_model(
        OUTPUT / f"ensemble_component_{filename}.ubj"
    )

    print(
        f"{name}: reproduced AP={actual_ap:.6f}",
        flush=True,
    )

full = predictions["Full"]
volatility = predictions["Volatility"]
without_market = predictions["Without market"]

predictions.update({
    "Equal weight ensemble": (
        full + volatility + without_market
    ) / 3,
    "Full + Volatility": (
        full + volatility
    ) / 2,
    "Full + Without market": (
        full + without_market
    ) / 2,
    "Volatility + Without market": (
        volatility + without_market
    ) / 2,
    "Weighted ensemble": (
        0.25 * full
        + 0.25 * volatility
        + 0.50 * without_market
    ),
})

results = []

for name, probabilities in predictions.items():
    thresholds = np.arange(5, 96) / 100

    scores = [
        f1_score(labels, probabilities >= t)
        for t in thresholds
    ]

    best = int(np.argmax(scores))

    results.append({
        "model": name,
        "average_precision": average_precision_score(
            labels, probabilities
        ),
        "roc_auc": roc_auc_score(labels, probabilities),
        "brier_score": brier_score_loss(
            labels, probabilities
        ),
        "log_loss": log_loss(labels, probabilities),
        "threshold": thresholds[best],
        "f1": scores[best],
    })

comparison = pd.DataFrame(results).sort_values(
    "average_precision", ascending=False
)

print("\nENSEMBLE COMPARISON")
print(comparison.to_string(index=False))

correlation = pd.DataFrame({
    "Full": full,
    "Volatility": volatility,
    "Without market": without_market,
}).corr()

print("\nCOMPONENT PREDICTION CORRELATION")
print(correlation.to_string())

comparison.to_csv(
    OUTPUT / "ensemble_comparison.csv",
    index=False,
)

correlation.to_csv(
    OUTPUT / "ensemble_correlation.csv"
)

saved = validation[
    ["date", "target_date", "ticker", "target"]
].copy()

for name, probabilities in predictions.items():
    saved[name] = probabilities

saved.to_csv(
    OUTPUT / "ensemble_validation_predictions.csv",
    index=False,
)

print("\nAll ensemble results saved.")
