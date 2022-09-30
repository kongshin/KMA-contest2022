"""Train three boosting models and predict 2016 with their weighted mean."""

import argparse
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor
from xgboost import XGBRegressor

from common import fit_best, rmse

GRIDS = {
    "gradient_boosting": {"subsample": [0.5, 0.7, 0.9], "n_estimators": [5000], "max_depth": [3],
                          "min_samples_leaf": [5], "min_samples_split": [2, 4, 6, 8, 10, 12],
                          "learning_rate": [0.1]},
    "xgboost": {"subsample": [0.5, 0.7, 0.9], "max_depth": [3, 5, 7, 9, 11],
                "n_estimators": [20000], "learning_rate": [0.01, 0.1, 0.3]},
}
# Parameters of the submission.
FINAL = {
    "gradient_boosting": {"subsample": [0.7], "n_estimators": [1000], "max_depth": [3],
                          "min_samples_leaf": [5], "min_samples_split": [2], "learning_rate": [0.1]},
    "xgboost": {"subsample": [0.7], "max_depth": [3], "n_estimators": [20000], "learning_rate": [0.1]},
    "lightgbm": {"bagging_fraction": [0.72], "num_iterations": [20000], "max_depth": [7],
                 "min_data_in_leaf": [8], "learning_rate": [0.01], "colsample_bytree": [0.72],
                 "scale_pos_weight": [1.5], "lambda_l1": [0.1], "lambda_l2": [0.35]},
}


def features(table):
    """One dummy variable per area."""
    X = table.drop(columns=["date", "frequency"], errors="ignore")
    return pd.get_dummies(X, columns=["area"], dtype=float)


def train_all(X, y, X_val, y_val, grids=FINAL):
    return {
        "gradient_boosting": fit_best(GradientBoostingRegressor(random_state=42),
                                      grids["gradient_boosting"], X, y),
        "xgboost": fit_best(XGBRegressor(random_state=42, early_stopping_rounds=300, eval_metric="rmse"),
                            grids["xgboost"], X, y, eval_set=[(X_val, y_val)], verbose=False),
        "lightgbm": fit_best(LGBMRegressor(random_state=42, verbose=-1), grids["lightgbm"], X, y,
                             eval_set=[(X_val, y_val)], eval_metric="rmse",
                             callbacks=[lightgbm.early_stopping(300, verbose=False)]),
    }


def ensemble(predictions, errors):
    """Mean of the predictions, weighted by 1 / RMSE on the held-out months."""
    return np.average(predictions, axis=0, weights=1 / np.asarray(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/vascular_disease"))
    parser.add_argument("--search", action="store_true", help="repeat the grid search instead of using FINAL")
    args = parser.parse_args()

    train, validation, test = (pd.read_csv(args.data / f"{n}.csv") for n in ("train", "validation", "test"))
    X = features(train)
    X_val, X_test = (features(t).reindex(columns=X.columns, fill_value=0) for t in (validation, test))
    grids = {**FINAL, **GRIDS} if args.search else FINAL
    models = train_all(X, train["frequency"], X_val, validation["frequency"], grids)

    errors = [rmse(validation["frequency"], model.predict(X_val)) for model in models.values()]
    for name, error in zip(models, errors):
        print(f"{name}: held-out RMSE {error:.4f}")

    result = test[["date", "area", "sex"]].copy()
    result["frequency"] = ensemble([model.predict(X_test) for model in models.values()], errors)
    result = pd.concat([result, pd.read_csv(args.data / "seasonal_mean.csv")])
    result.sort_values(["date", "sex", "area"]).to_csv(args.data / "prediction.csv", index=False)


if __name__ == "__main__":
    main()
