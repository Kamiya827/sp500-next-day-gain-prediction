import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import optuna
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

FEATURES = [
    "return_1d",
    "return_5d",
    "return_10d",
    "return_20d",
    "relative_volume_20",
    "volatility_20"
]

OUTPUT = Path("outputs/gpu")
OUTPUT.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()
parser.add_argument("--trials", type=int, default=20)
args = parser.parse_args()

data = pd.read_csv("data/interim/train.csv")
folds = []

for year in [2020, 2021, 2022]:
    start = f"{year}-01-01"
    end = f"{year + 1}-01-01"

    train = data[
        (data["date"] < start) &
        (data["target_date"] < start)
    ]

    validation = data[
        (data["date"] >= start) &
        (data["date"] < end) &
        (data["target_date"] < end)
    ]

    assert len(train) > 0
    assert len(validation) > 0
    assert train["target_date"].max() < validation["date"].min()

    dtrain = xgb.DMatrix(
        train[FEATURES], label=train["target"]
    )

    dvalidation = xgb.DMatrix(
        validation[FEATURES], label=validation["target"]
    )

    folds.append((
        year,
        dtrain,
        dvalidation,
        validation["target"].to_numpy()
    ))

    print(
        f"Fold {year}: {len(train):,} training, "
        f"{len(validation):,} validation"
    )


def objective(trial):
    params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "device": "cuda",
        "tree_method": "hist",
        "seed": 133,
        "nthread": 4,
        "eta": trial.suggest_float("eta", 0.005, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 10),
        "min_child_weight": trial.suggest_float(
            "min_child_weight", 1, 500, log=True
        ),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.5, 1.0
        ),
        "lambda": trial.suggest_float("lambda", 0.01, 100, log=True),
        "alpha": trial.suggest_float("alpha", 0.0001, 100, log=True),
        "gamma": trial.suggest_float("gamma", 0, 10)
    }

    scores = []
    auc_scores = []
    rounds = []
    start_time = time.perf_counter()

    for year, dtrain, dvalidation, actual in folds:
        model = xgb.train(
            params,
            dtrain,
            num_boost_round=10000,
            evals=[(dvalidation, "validation")],
            early_stopping_rounds=300,
            maximize=True,
            verbose_eval=False
        )

        device = json.loads(model.save_config())[
            "learner"
        ]["generic_param"]["device"]

        assert device.startswith("cuda")

        best_round = model.best_iteration + 1

        probability = model.predict(
            dvalidation,
            iteration_range=(0, best_round)
        )

        ap = average_precision_score(actual, probability)
        auc = roc_auc_score(actual, probability)

        scores.append(ap)
        auc_scores.append(auc)
        rounds.append(best_round)

        trial.set_user_attr(f"ap_{year}", float(ap))
        trial.set_user_attr(f"auc_{year}", float(auc))
        trial.set_user_attr(f"rounds_{year}", best_round)

    elapsed = time.perf_counter() - start_time

    trial.set_user_attr("mean_roc_auc", float(np.mean(auc_scores)))
    trial.set_user_attr("std_ap", float(np.std(scores)))
    trial.set_user_attr("mean_rounds", float(np.mean(rounds)))
    trial.set_user_attr("training_seconds", elapsed)

    return float(np.mean(scores))


def save_results(study, trial):
    study.trials_dataframe().to_csv(
        OUTPUT / "optuna_trials.csv", index=False
    )

    if study.best_trial.number == trial.number:
        result = {
            "trial": trial.number,
            "mean_average_precision": trial.value,
            "params": trial.params,
            "metrics": trial.user_attrs
        }

        with open(OUTPUT / "best_configuration.json", "w") as file:
            json.dump(result, file, indent=2)


study = optuna.create_study(
    study_name="sp500_xgboost_walk_forward",
    storage="sqlite:///outputs/gpu/optuna_study.db",
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=133),
    load_if_exists=True
)

if len(study.trials) == 0:
    study.enqueue_trial({
        "eta": 0.03,
        "max_depth": 4,
        "min_child_weight": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "lambda": 1,
        "alpha": 0.0001,
        "gamma": 0
    })

start_time = time.perf_counter()

study.optimize(
    objective,
    n_trials=args.trials,
    n_jobs=1,
    callbacks=[save_results],
    gc_after_trial=True
)

print("\nSearch summary")
print("Total recorded trials:", len(study.trials))
print("Best trial:", study.best_trial.number)
print("Best mean AP:", study.best_value)
print("Best parameters:", study.best_params)
print("Best trial metrics:", study.best_trial.user_attrs)
print("Session duration:", time.perf_counter() - start_time)
