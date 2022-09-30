"""Train a model for the UV index and predict June 2022."""

import argparse
import json
from pathlib import Path

import lightgbm
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

from common import fit_best, rmse

# Date, band 15 and precipitation had p > 0.05 in a linear regression.
DROPPED = ["date", "band15", "precipitation", "uv"]

GRIDS = {
    # The submitted model. Its parameters were tuned against the contest score.
    "lightgbm": {"bagging_fraction": [0.72], "num_iterations": [20000], "max_depth": [7],
                 "min_data_in_leaf": [8], "learning_rate": [0.03], "colsample_bytree": [0.72],
                 "scale_pos_weight": [1.5], "lambda_l1": [0.1], "lambda_l2": [0.35]},
    "xgboost": {"subsample": [0.5, 0.7, 0.9], "max_depth": [3, 5, 7, 9, 11],
                "n_estimators": [500, 1000, 10000], "learning_rate": [0.01, 0.1, 0.3]},
    "random_forest": {"min_samples_leaf": [8, 12, 18], "min_samples_split": [8, 16, 20],
                      "max_depth": [6, 8, 10, 12], "n_estimators": [1000, 10000, 100000]},
}


def train(name, X, y, X_val, y_val, grid=None):
    grid = grid or GRIDS[name]
    if name == "lightgbm":
        return fit_best(LGBMRegressor(random_state=42, verbose=-1), grid, X, y,
                        eval_set=[(X_val, y_val)], eval_metric="rmse",
                        callbacks=[lightgbm.early_stopping(300, verbose=False)])
    if name == "xgboost":
        model = XGBRegressor(random_state=42, early_stopping_rounds=100, eval_metric="rmse")
        return fit_best(model, grid, X, y, eval_set=[(X_val, y_val)], verbose=False)
    return fit_best(RandomForestRegressor(random_state=42, n_jobs=-1), grid, X, y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/uv_index"))
    parser.add_argument("--model", choices=GRIDS, default="lightgbm")
    args = parser.parse_args()

    parts = {name: pd.read_csv(args.data / f"{name}.csv") for name in ("train", "validation", "test")}
    X = {name: part.drop(columns=DROPPED) for name, part in parts.items()}
    model = train(args.model, X["train"], parts["train"]["uv"], X["validation"], parts["validation"]["uv"])
    print(f"Validation RMSE (scaled): {rmse(parts['validation']['uv'], model.predict(X['validation'])):.4f}")

    uv = json.loads((args.data / "uv_range.json").read_text())
    prediction = parts["test"][["date", "time", "station"]].copy()
    prediction["uv"] = model.predict(X["test"]) * (uv["max"] - uv["min"]) + uv["min"]
    prediction.to_csv(args.data / "prediction.csv", index=False)


if __name__ == "__main__":
    main()
