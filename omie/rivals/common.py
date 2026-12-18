"""Shared paths, data loading and metrics for the rivals reproduction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from epftoolbox.data import read_data
from epftoolbox.evaluation import MAE, rMAE

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "omie" / "rivals"
DATASETS = DATA / "datasets"
FORECASTS = DATA / "forecasts"
HYPERPARAMS = DATA / "hyperparameters"
RESULTS = DATA / "results"
TEST_START = pd.Timestamp("2015-01-04 00:00:00")
TEST_END = pd.Timestamp("2016-12-31 23:00:00")

LEAR_WINDOWS = [56, 84, 1092, 1456]
DNN_LAYERS = [1, 2, 3, 4]

# Published MAE and rMAE for BE, Lago et al. (2021), arXiv:2008.08004, Tables 1 and 2.
PAPER_BE = {
    "DNN 1": {"mae": 6.181, "rmae": 0.608},
    "DNN 2": {"mae": 6.094, "rmae": 0.600},
    "DNN 3": {"mae": 6.066, "rmae": 0.597},
    "DNN 4": {"mae": 6.173, "rmae": 0.608},
    "DNN Ensemble": {"mae": 5.821, "rmae": 0.573},
    "LEAR 56": {"mae": 6.924, "rmae": 0.682},
    "LEAR 84": {"mae": 6.798, "rmae": 0.669},
    "LEAR 1092": {"mae": 6.594, "rmae": 0.649},
    "LEAR 1456": {"mae": 6.634, "rmae": 0.653},
    "LEAR Ensemble": {"mae": 6.140, "rmae": 0.604},
}


def load_split(dataset: str = "BE"):
    return read_data(dataset=dataset, years_test=2, path=str(DATASETS))


def load_published() -> pd.DataFrame:
    df = pd.read_csv(FORECASTS / "Forecasts_BE_DNN_LEAR_ensembles.csv", index_col=0)
    df.index = pd.to_datetime(df.index)
    return df


def published_2d(published: pd.DataFrame, column: str) -> pd.DataFrame:
    """Daily 24-column frame (rows = day 00:00), as in epftoolbox forecast files."""
    s = published[column]
    days = s.index[::24]
    out = pd.DataFrame(s.values.reshape(-1, 24), index=days, columns=[f"h{k}" for k in range(24)])
    return out


def daily_2d(values: np.ndarray, dates) -> pd.DataFrame:
    return pd.DataFrame(
        np.asarray(values).reshape(-1, 24), index=pd.DatetimeIndex(dates), columns=[f"h{k}" for k in range(24)]
    )


def metrics(p_real_daily: pd.DataFrame, p_pred_daily: pd.DataFrame) -> dict:
    """MAE and rMAE (weekly naive, m='W') using epftoolbox definitions."""
    return {
        "mae": float(MAE(p_real_daily, p_pred_daily)),
        "rmae": float(rMAE(p_real_daily, p_pred_daily, m="W")),
    }


def pct_diff(ours: float, ref: float) -> float:
    return (ours - ref) / ref * 100.0
