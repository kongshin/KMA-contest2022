"""Helpers shared by both tasks."""

import re

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, ParameterGrid, TimeSeriesSplit


def read_kma_export(path):
    """Read a file from the KMA Open MET Data Portal as date, hour, value.

    The portal prints the month only in the header and in a "Start : yyyymm01"
    row before each new month. All other rows hold just the day of the month.
    """
    table = pd.read_csv(path)
    day = table.iloc[:, 0].astype(str).str.strip()
    month = day.str.extract(r"Start : (\d{6})", expand=False)
    month.iloc[0] = re.search(r"Start : (\d{6})", table.columns[-1]).group(1)
    month = month.ffill()

    rows = day.str.fullmatch(r"\d+(\.0)?")
    return pd.DataFrame({
        "date": (month[rows] + day[rows].str.replace(".0", "").str.zfill(2)).astype(int),
        "hour": pd.to_numeric(table.iloc[:, 1][rows]).astype(int),
        "value": pd.to_numeric(table.iloc[:, -1][rows], errors="coerce"),
    }).reset_index(drop=True)


def rmse(actual, predicted):
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


def fit_best(estimator, grid, X, y, folds=4, **fit_params):
    """Fit the best parameters of a grid. Rows must be in time order."""
    options = list(ParameterGrid(grid))
    if len(options) == 1:
        return estimator.set_params(**options[0]).fit(X, y, **fit_params)
    search = GridSearchCV(estimator, grid, cv=TimeSeriesSplit(folds),
                          scoring="neg_root_mean_squared_error", verbose=1)
    search.fit(X, y, **fit_params)
    print("Best parameters:", search.best_params_)
    return search.best_estimator_
