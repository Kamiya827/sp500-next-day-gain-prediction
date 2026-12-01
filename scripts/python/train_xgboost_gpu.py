import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score
)

FEATURES = [
    "return_1d",
    "return_5d",
    "return_10d",
    "return_20d",
    "relative_volume_20",
    "volatility_20"
]

OUTPUT = Path("outputs/gpu")

with open(OUTPUT / "best_configuration.json") as file:
    configuration = json.load(file)

assert configuration["trial"] == 149

train = pd.read_csv("data/interim/train.csv")
validation = pd.read_csv("data/interim/validation.csv")

assert len(train) == 739980
assert len(validation) == 117641
assert train["target_date"].max() < validation["date"].min()

for data in [train, validation]:
    assert np.isfinite(data[FEATURES].to_numpy()).all()
    assert data["target"].isin([0, 1]).all()

dtrain = xgb.DMatrix(
    train[FEATURES], label=train["target"]
)

dvalidation = xgb.DMatrix(
    validation[FEATURES], label=validation["target"]
)

params = {
    "objective": "binary:logistic",
    "eval_metric": "aucpr",
    "device": "cuda",
    "tree_method": "hist",
    "seed": 133,
    "nthread": 4,
    **configuration["params"]
}

history = {}
start = time.perf_counter()

model = xgb.train(
    params,
    dtrain,
    num_boost_round=10000,
    evals=[
        (dtrain, "train"),
        (dvalidation, "validation")
    ],
    evals_result=history,
    early_stopping_rounds=300,
    maximize=True,
    verbose_eval=25
)

elapsed = time.perf_counter() - start

device = json.loads(model.save_config())[
    "learner"
]["generic_param"]["device"]

assert device.startswith("cuda")

best_round = model.best_iteration + 1

model = model[:best_round]

probability = model.predict(dvalidation)
actual = validation["target"].to_numpy()

thresholds = np.arange(5, 96) / 100

scores = [
    f1_score(
        actual,
        probability >= threshold,
        zero_division=0
    )
    for threshold in thresholds
]

best_threshold = float(thresholds[np.argmax(scores)])


def evaluate(threshold, name):
    predicted = (probability >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        actual, predicted, labels=[0, 1]
    ).ravel()

    return {
        "model": "GPU Optimized XGBoost",
        "configuration": name,
        "threshold": threshold,
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "recall": recall_score(actual, predicted),
        "specificity": tn / (tn + fp),
        "balanced_accuracy": balanced_accuracy_score(
            actual, predicted
        ),
        "f1": f1_score(actual, predicted),
        "roc_auc": roc_auc_score(actual, probability),
        "average_precision": average_precision_score(
            actual, probability
        ),
        "brier_score": brier_score_loss(actual, probability),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn
    }


results = pd.DataFrame([
    evaluate(0.5, "Default"),
    evaluate(best_threshold, "Optimized")
])

results.to_csv(
    OUTPUT / "gpu_validation.csv", index=False
)

learning_curve = pd.DataFrame({
    "round": np.arange(
        1, len(history["train"]["aucpr"]) + 1
    ),
    "train_aucpr": history["train"]["aucpr"],
    "validation_aucpr": history["validation"]["aucpr"]
})

learning_curve.to_csv(
    OUTPUT / "gpu_learning_curve.csv", index=False
)

importance = model.get_score(importance_type="gain")

importance = pd.DataFrame({
    "feature": FEATURES,
    "gain": [
        importance.get(feature, 0.0)
        for feature in FEATURES
    ]
})

importance["normalized_gain"] = (
    importance["gain"] / importance["gain"].sum()
)

importance = importance.sort_values(
    "normalized_gain", ascending=False
)

importance.to_csv(
    OUTPUT / "gpu_importance.csv", index=False
)

model.save_model(OUTPUT / "xgboost_gpu.ubj")

metadata = {
    "trial": configuration["trial"],
    "params": params,
    "best_round": best_round,
    "threshold": best_threshold,
    "training_seconds": elapsed,
    "device": device,
    "xgboost_version": xgb.__version__
}

with open(OUTPUT / "gpu_model_metadata.json", "w") as file:
    json.dump(metadata, file, indent=2)

print("\nTraining summary")
print("Selected trial:", configuration["trial"])
print("Device:", device)
print("Training seconds:", elapsed)
print("Best round:", best_round)
print("Optimized threshold:", best_threshold)
print("Validation prevalence:", actual.mean())

print("\nValidation metrics")
print(results.to_string(index=False))

print("\nFeature importance")
print(importance.to_string(index=False))
