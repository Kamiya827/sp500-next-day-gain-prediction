import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import optuna
import xgboost as xgb

from sklearn.metrics import average_precision_score, roc_auc_score
from build_expanded_dataset import FEATURES


OUTPUT = Path("outputs/gpu/expanded")
OUTPUT.mkdir(parents=True, exist_ok=True)

data = pd.read_csv(
    "data/interim/train_expanded.csv",
    parse_dates=["date", "target_date"],
)

assert len(data) == 739960
assert len(FEATURES) == 30
assert data["target_date"].lt("2023-01-01").all()
assert np.isfinite(data[FEATURES].to_numpy()).all()

folds = []

for year in [2020, 2021, 2022]:
    start = pd.Timestamp(f"{year}-01-01")
    end = pd.Timestamp(f"{year+1}-01-01")

    train = data.loc[
        (data["date"] < start)
        & (data["target_date"] < start)
    ]

    validation = data.loc[
        (data["date"] >= start)
        & (data["date"] < end)
        & (data["target_date"] < end)
    ]

    dtrain = xgb.DMatrix(
        train[FEATURES],
        label=train["target"],
    )

    dvalidation = xgb.DMatrix(
        validation[FEATURES],
        label=validation["target"],
    )

    folds.append((
        year,
        dtrain,
        dvalidation,
        validation["target"].to_numpy(),
    ))

    print(
        f"Fold {year}: "
        f"train={len(train)}, "
        f"validation={len(validation)}",
        flush=True,
    )


def objective(trial):
    params = {
        "objective": "binary:logistic",
        "eval_metric": "aucpr",
        "tree_method": "hist",
        "device": "cuda",
        "seed": 133,
        "nthread": 4,
        "eta": trial.suggest_float(
            "eta", 0.005, 0.2, log=True
        ),
        "max_depth": trial.suggest_int(
            "max_depth", 2, 10
        ),
        "min_child_weight": trial.suggest_float(
            "min_child_weight", 1, 500, log=True
        ),
        "subsample": trial.suggest_float(
            "subsample", 0.5, 1
        ),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree", 0.5, 1
        ),
        "lambda": trial.suggest_float(
            "lambda", 0.01, 100, log=True
        ),
        "alpha": trial.suggest_float(
            "alpha", 0.0001, 100, log=True
        ),
        "gamma": trial.suggest_float(
            "gamma", 0, 10
        ),
    }

    ap_scores = []
    roc_scores = []

    for year, dtrain, dvalidation, labels in folds:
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

        ap = average_precision_score(
            labels, probabilities
        )

        roc = roc_auc_score(
            labels, probabilities
        )

        ap_scores.append(ap)
        roc_scores.append(roc)

        trial.set_user_attr(f"ap_{year}", float(ap))
        trial.set_user_attr(f"roc_{year}", float(roc))
        trial.set_user_attr(f"rounds_{year}", rounds)

    trial.set_user_attr(
        "mean_roc_auc", float(np.mean(roc_scores))
    )

    trial.set_user_attr(
        "std_ap", float(np.std(ap_scores))
    )

    return float(np.mean(ap_scores))


def save_progress(study, trial):
    study.trials_dataframe().to_csv(
        OUTPUT / "optuna_trials.csv",
        index=False,
    )

    best = study.best_trial

    result = {
        "trial": best.number,
        "mean_average_precision": best.value,
        "params": best.params,
        "fold_metrics": best.user_attrs,
        "features": FEATURES,
    }

    with open(
        OUTPUT / "best_configuration.json", "w"
    ) as file:
        json.dump(result, file, indent=2)

    print(
        f"Completed trial {trial.number + 1} | "
        f"AP={trial.value:.6f} | "
        f"Best={best.value:.6f}",
        flush=True,
    )


study = optuna.create_study(
    study_name="sp500_expanded_30_walk_forward",
    storage="sqlite:///outputs/gpu/expanded/optuna_study.db",
    direction="maximize",
    sampler=optuna.samplers.TPESampler(seed=133),
    load_if_exists=True,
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
        "gamma": 0,
    })

optuna.logging.set_verbosity(optuna.logging.WARNING)

completed = sum(
    trial.state == optuna.trial.TrialState.COMPLETE
    for trial in study.trials
)

remaining = max(0, 500 - completed)

print("\nStarting expanded GPU optimization")
print("Features:", len(FEATURES))
print("Completed trials:", completed)
print("Remaining trials:", remaining)
print("GPU device: CUDA")
print("Validation folds: 2020, 2021, 2022")
print("Objective: Mean average precision", flush=True)

start = time.perf_counter()

study.optimize(
    objective,
    n_trials=remaining,
    n_jobs=1,
    callbacks=[save_progress],
)

print("\nOPTIMIZATION COMPLETE")
print("Best trial:", study.best_trial.number)
print("Best mean AP:", study.best_value)
print("Best parameters:", study.best_params)
print("Elapsed minutes:", (time.perf_counter() - start) / 60)
