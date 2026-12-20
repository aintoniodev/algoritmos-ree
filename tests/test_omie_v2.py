"""Challenger v2 (PREREG-precio-v2.md): bias correction uses only the past and keeps the weekly mean."""

from __future__ import annotations

import numpy as np
import pandas as pd

from omie import model, v2
from omie.data import TZ


def _frame(n_issues: int = 12) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(0)
    rows, prices = [], {}
    for i in range(n_issues):
        o = pd.Timestamp("2025-01-05") + pd.Timedelta(days=7 * i)
        times = pd.date_range((o + pd.Timedelta(days=1)).tz_localize(TZ), periods=7 * 24, freq="h").tz_convert("UTC")
        hour = times.tz_convert(TZ).hour.to_numpy()
        actual = 80 + 20 * np.sin(hour / 24 * 2 * np.pi) + rng.normal(0, 5, len(times))
        yhat = actual + np.where((hour >= 10) & (hour <= 16), 6.0, -2.0)
        for t, y, a in zip(times, yhat, actual, strict=True):
            prices[t] = a
            rows.append({"origin": o, "time": t, "lead": 1, "yhat": y, "lo": y - 10, "hi": y + 10})
    return pd.DataFrame(rows), pd.Series(prices).sort_index()


def test_hourly_bias_uses_only_earlier_issues_and_keeps_weekly_mean():
    f, prices = _frame()
    out = v2.hourly_bias(f, prices)
    last = f["origin"].max()
    # Corrupt the prices of the last issue's own week: its correction must not change.
    bad = prices.copy()
    bad[f.loc[f["origin"] == last, "time"].to_numpy()] = 1e6
    out_bad = v2.hourly_bias(f, bad)
    a = out[out["origin"] == last]["yhat"].to_numpy()
    np.testing.assert_array_equal(a, out_bad[out_bad["origin"] == last]["yhat"].to_numpy())
    for o, g in out.groupby("origin"):
        np.testing.assert_allclose(g["yhat"].mean(), f[f["origin"] == o]["yhat"].mean(), atol=1e-9)
    # With a stable bias the correction moves forecasts toward the prices.
    later = out["origin"] > f["origin"].min()
    mae_before = (f.loc[later, "yhat"] - prices.reindex(f.loc[later, "time"]).to_numpy()).abs().mean()
    mae_after = (out.loc[later, "yhat"] - prices.reindex(out.loc[later, "time"]).to_numpy()).abs().mean()
    assert mae_after < mae_before
    # The first issue has no past and is left as it is.
    first = f["origin"].min()
    np.testing.assert_array_equal(out[out["origin"] == first]["yhat"], f[f["origin"] == first]["yhat"])


def test_default_candidates_are_the_prereg_model():
    """Without the v2 options forecast_candidates is the PREREG-precio model (explicit defaults give the same)."""
    rng = np.random.default_rng(1)
    n, p = 400, 5
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    data = {}
    for k in range(1, 8):
        for h in range(24):
            X = rng.normal(size=(n, p))
            X[:, 0] = 60 + rng.normal(0, 15, n)
            data[(k, h)] = (X, 0.8 * X[:, 0] + X[:, 1:] @ rng.normal(size=p - 1) + rng.normal(0, 3, n))
    panel = {"dates": dates, "omip_idx": 0, "data": data, "omip_issue": {}}
    o = dates[-1]
    base = model.forecast_candidates(panel, o, windows={"w": 300}, alphas=(1.0,))
    same = model.forecast_candidates(panel, o, windows={"w": 300}, alphas=(1.0,), raw_offset_weight=1.0)
    alt = model.forecast_candidates(panel, o, windows={"w": 300}, alphas=(1.0,), **v2.CAND_KW)
    for key in base:
        np.testing.assert_array_equal(base[key], same[key])
    assert not np.allclose(base[("w", 1.0, "raw")], alt[("w", 1.0, "raw")])
    assert not np.allclose(base[("w", 1.0, "asinh")], alt[("w", 1.0, "asinh")])
