"""Hermetic tests for omie.model and omie.backtest helpers (synthetic data, no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from omie import data as od
from omie import model
from test_omie_data import _corrupt_unavailable


@pytest.fixture(scope="module")
def synthetic_tables():
    local_start = pd.Timestamp("2022-06-01", tz=od.TZ)
    local_end = pd.Timestamp("2024-07-01", tz=od.TZ)
    utc = pd.date_range(local_start.tz_convert("UTC"), local_end.tz_convert("UTC"), freq="1h", inclusive="left")
    rng = np.random.default_rng(11)
    hours = np.arange(len(utc))
    vals = 60 + 25 * np.sin(hours / 24 * 2 * np.pi) + 8 * np.sin(hours / (24 * 7) * 2 * np.pi)
    prices = pd.Series(vals + rng.normal(0, 2, len(utc)), index=utc, name="price")
    prices.index.name = "time"

    cols = {}
    for var in od.WEATHER_VARS:
        for agg in od.AGGS_BY_VAR[var]:
            base = rng.normal(0, 1, len(utc))
            for lead in range(1, 7):
                cols[od.prev_col(var, agg, lead)] = base + 0.01 * lead + hours * 1e-6
            cols[od.hist_col(var, agg)] = base - 5.0
    weather = pd.DataFrame(cols, index=utc)
    weather.index.name = "time"

    mondays = pd.date_range("2022-05-02", "2024-07-01", freq="W-MON")
    omip = pd.DataFrame(
        {
            "settle": np.linspace(55.0, 75.0, len(mondays)),
            "session": mondays - pd.Timedelta(days=3),
            "volume": np.where(np.arange(len(mondays)) % 4 == 0, 20.0, 0.0),
        },
        index=mondays,
    )
    omip.index.name = "monday"
    return prices, weather, omip


def test_vintage_forecast_identical_when_future_corrupted(synthetic_tables):
    prices, weather, omip = synthetic_tables
    origin = pd.Timestamp("2024-06-02")
    assert origin.day_of_week == 6
    kwargs = dict(start="2023-01-01", windows={"8w": 56, "12w": 84}, alphas=(10.0,), transforms=("raw", "asinh"))
    base = model.forecast_issue(origin, prices, weather, omip, **kwargs)
    cp, cw, co = _corrupt_unavailable(prices, weather, omip, origin, list(range(1, 8)))
    corrupted = model.forecast_issue(origin, cp, cw, co, **kwargs)
    assert set(base) == set(corrupted)
    for key in base:
        assert base[key].shape == (7, 24)
        assert np.isfinite(base[key]).all()
        np.testing.assert_array_equal(base[key], corrupted[key])


def test_extra_feature_hook_merges_values():
    frame = pd.DataFrame(
        {
            "origin": pd.to_datetime(["2025-01-05", "2025-01-05"]),
            "lead": [1, 1],
            "hour": [0, 1],
            "price_vec_d0_h00": [10.0, 11.0],
        }
    )
    extra = pd.DataFrame(
        {
            "origin": pd.to_datetime(["2025-01-05", "2025-01-05"]),
            "lead": [1, 1],
            "hour": [0, 1],
            "curve_price": [12.0, 13.0],
        }
    )
    merged, cols = model._merge_extra(frame, extra)
    assert cols == ["curve_price"]
    assert merged["curve_price"].tolist() == [12.0, 13.0]
    with pytest.raises(ValueError):
        model._merge_extra(frame, extra.drop(columns=["hour"]))
    with pytest.raises(ValueError):
        model._merge_extra(frame, pd.concat([extra, extra], ignore_index=True))


def test_arrays_to_forecast_matches_real_utc_dst_days():
    origin = pd.Timestamp("2025-03-23")  # next Sunday, 2025-03-30, is a 23-hour day
    arr = np.arange(24, dtype="float64")
    frame = model.arrays_to_forecast(origin, {k: arr + k for k in range(1, 8)})
    spring = frame[frame["lead"] == 7]
    assert len(spring) == 23
    # Autumn 25-hour day: origin 2025-10-19 targets 2025-10-26 (lead 7)
    autumn = model.arrays_to_forecast(pd.Timestamp("2025-10-19"), {k: arr + k for k in range(1, 8)})
    assert len(autumn[autumn["lead"] == 7]) == 25
    # one row per real UTC hour and no duplicates
    assert not frame.duplicated(["origin", "time"]).any()
    assert frame["time"].dt.tz is not None
    assert (frame["time"].dt.tz_convert("UTC") == frame["time"]).all()
