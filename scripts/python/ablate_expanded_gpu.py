import json
import time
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

from build_expanded_dataset import FEATURES, BASE_FEATURES


OUTPUT = Path("outputs/gpu/expanded")

with open(OUTPUT / "expanded_model_metadata.json") as file:
    metadata = json.load(file)

params = metadata["params"]

train = pd.read_csv("data/interim/train_expanded.csv")
validation = pd.read_csv("data/interim/validation_expanded.csv")

labels = validation["target"].to_numpy()

groups = {
    "volatility": [
        "volatility_5",
        "volatility_10",
        "volatility_20",
        "volatility_ratio",
        "downside_volatility_20",
        "average_range_20",
        "intraday_range",
        "market_volatility_20",
    ],
    "momentum": [
        "return_1d",
        "return_5d",
        "return_10d",
        "return_20d",
        "rsi_14",
        "sma_deviation_5",
        "sma_deviation_10",
        "sma_deviation_20",
        "momentum_acceleration",
        "gain_frequency_5",
        "gain_frequency_20",
    ],
    "volume": [
        "relative_volume_5",
        "relative_volume_20",
        "volume_change_1d",
    ],
    "intraday": [
        "intraday_return",
        "overnight_gap",
        "close_location",
    ],
    "market": [
        "market_return_1d",
        "relative_strength_1d",
        "return_rank_1d",
        "volatility_rank_20",
        "volume_rank_20",
    ],
}

assigned = [
    feature
    for group in groups.values()
    for feature in group
]

assert len(assigned) == 30
assert len(set(assigned)) == 30
assert set(assigned) == set(FEATURES)

importance = pd.read_csv(
    OUTPUT / "expanded_importance.csv"
)

used_features = importance.loc[
    importance["gain"] > 0, "feature"
].tolist()

experiments = {
    "All 30 features": FEATURES,
    "Original 6 features": BASE_FEATURES,
    "Used 21 features": [
        f for f in FEATURES if f in used_features
    ],
    "Volatility only": groups["volatility"],
    "Momentum only": groups["momentum"],
}

for name, group in groups.items():
    experiments[f"Without {name}"] = [
        f for f in FEATURES if f not in group
    ]

results = []

for name, features in experiments.items():
    start = time.perf_counter()

    dtrain = xgb.DMatrix(
        train[features], label=train["target"]
    )

    dvalidation = xgb.DMatrix(
        validation[features], label=labels
    )

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=10000,
        evals=[(dvalidation, "validation")],
        early_stopping_rounds=300,
        verbose_eval=False,
    )

    rounds = model.best_iteration + 1

    probabilities = model.predict(
        dvalidation,
        iteration_range=(0, rounds),
    )

    thresholds = np.arange(5, 96) / 100

    scores = [
        f1_score(labels, probabilities >= t)
        for t in thresholds
    ]

    best = int(np.argmax(scores))

    result = {
        "experiment": name,
        "features": len(features),
        "best_round": rounds,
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
        "seconds": time.perf_counter() - start,
    }

    results.append(result)

    print(
        f"{name}: "
        f"AP={result['average_precision']:.6f} | "
        f"ROC={result['roc_auc']:.6f} | "
        f"Features={len(features)}",
        flush=True,
    )

comparison = pd.DataFrame(results)

baseline = comparison.loc[
    comparison["experiment"] == "All 30 features",
    "average_precision",
].iloc[0]

comparison["ap_change"] = (
    comparison["average_precision"] - baseline
)

comparison["relative_ap_change_pct"] = (
    comparison["ap_change"] / baseline * 100
)

comparison = comparison.sort_values(
    "average_precision", ascending=False
)

print("\nABLATION RESULTS")
print(comparison.to_string(index=False))

comparison.to_csv(
    OUTPUT / "expanded_ablation.csv",
    index=False,
)

with open(OUTPUT / "ablation_feature_groups.json", "w") as file:
    json.dump(groups, file, indent=2)

print("\nAll ablation results saved.")
