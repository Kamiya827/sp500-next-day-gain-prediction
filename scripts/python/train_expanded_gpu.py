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
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
)

from build_expanded_dataset import FEATURES


OUTPUT = Path("outputs/gpu/expanded")

with open(OUTPUT / "best_configuration.json") as file:
    config = json.load(file)

assert config["trial"] == 464
assert config["features"] == FEATURES

train = pd.read_csv("data/interim/train_expanded.csv")
validation = pd.read_csv("data/interim/validation_expanded.csv")

assert len(train) == 739960
assert len(validation) == 117641
assert train["target_date"].max() < validation["date"].min()

params = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "tree_method": "hist",
    "device": "cuda",
    "seed": 133,
    "nthread": 4,
    **config["params"],
}

dtrain = xgb.DMatrix(
    train[FEATURES], label=train["target"]
)

dvalidation = xgb.DMatrix(
    validation[FEATURES], label=validation["target"]
)

history = {}

start = time.perf_counter()

model = xgb.train(
    params,
    dtrain,
    num_boost_round=10000,
    evals=[(dvalidation, "validation")],
    early_stopping_rounds=300,
    evals_result=history,
    verbose_eval=100,
)

elapsed = time.perf_counter() - start

best_round = model.best_iteration + 1
total_rounds = model.num_boosted_rounds()

model = model[:best_round]

probabilities = model.predict(dvalidation)
labels = validation["target"].to_numpy()

thresholds = np.arange(5, 96) / 100

scores = [
    f1_score(labels, probabilities >= t)
    for t in thresholds
]

threshold = float(thresholds[np.argmax(scores)])


def evaluate(t):
    predictions = (probabilities >= t).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()

    return {
        "threshold": t,
        "accuracy": accuracy_score(labels, predictions),
        "precision": precision_score(
            labels, predictions, zero_division=0
        ),
        "recall": recall_score(labels, predictions),
        "specificity": tn / (tn + fp),
        "balanced_accuracy": balanced_accuracy_score(
            labels, predictions
        ),
        "f1": f1_score(labels, predictions),
        "roc_auc": roc_auc_score(labels, probabilities),
        "average_precision": average_precision_score(
            labels, probabilities
        ),
        "brier_score": brier_score_loss(
            labels, probabilities
        ),
        "log_loss": log_loss(labels, probabilities),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


metrics = pd.DataFrame([
    evaluate(0.5),
    evaluate(threshold),
])

print("\nOPTIMIZED EXPANDED MODEL")
print("Best boosting rounds:", best_round)
print("Total boosting rounds:", total_rounds)
print("Training seconds:", elapsed)
print("Optimized threshold:", threshold)

print("\nValidation performance:")
print(metrics.T.to_string())

gain = model.get_score(importance_type="gain")

importance = pd.DataFrame({
    "feature": FEATURES,
    "gain": [gain.get(f, 0) for f in FEATURES],
})

importance["normalized_gain"] = (
    importance["gain"] / importance["gain"].sum()
)

importance = importance.sort_values(
    "normalized_gain", ascending=False
)

print("\nFeature importance:")
print(importance.to_string(index=False))

model.save_model(OUTPUT / "xgboost_expanded.ubj")

metrics.to_csv(
    OUTPUT / "expanded_validation.csv", index=False
)

importance.to_csv(
    OUTPUT / "expanded_importance.csv", index=False
)

pd.DataFrame({
    "round": np.arange(
        1, len(history["validation"]["aucpr"]) + 1
    ),
    "validation_aucpr": history["validation"]["aucpr"],
}).to_csv(
    OUTPUT / "expanded_learning_curve.csv", index=False
)

predictions = validation[
    ["date", "target_date", "ticker", "target"]
].copy()

predictions["probability"] = probabilities

predictions.to_csv(
    OUTPUT / "expanded_validation_predictions.csv",
    index=False,
)

metadata = {
    "optimization_trial": config["trial"],
    "features": FEATURES,
    "params": params,
    "best_round": best_round,
    "total_rounds": total_rounds,
    "threshold": threshold,
    "training_seconds": elapsed,
    "training_observations": len(train),
    "validation_observations": len(validation),
}

with open(
    OUTPUT / "expanded_model_metadata.json", "w"
) as file:
    json.dump(metadata, file, indent=2)

print("\nAll expanded model artifacts saved.")
