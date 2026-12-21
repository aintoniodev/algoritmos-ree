"""v3 must not see anything published after the issue."""

import numpy as np
import pandas as pd
import pytest

from omie import dataset as ds
from omie.data import DATA, WEATHER_VARS

pytestmark = pytest.mark.skipif(not (DATA / "prices.parquet").exists(), reason="needs the local data/ cache")


def test_forecast_ignores_everything_after_the_issue():
    from omie_v3 import v3

    o = pd.Timestamp("2025-03-09")
    prices, weather, omip = v3.inputs()
    clean = v3.forecast(v3.table(prices, weather, omip, o), [o])[o]

    cut = (o + pd.Timedelta(days=1)).tz_localize(ds.TZ)
    p = prices.copy()
    p[p.index >= cut] = 9999.0
    m = omip.copy()
    m.loc[pd.to_datetime(m["session"]) >= o, "settle"] = 9999.0
    w = weather.copy()
    day = pd.Series((w.index.tz_convert(ds.TZ).tz_localize(None).normalize() - o).days, index=w.index)
    for c in w.columns:
        # a forecast archived at lead k for day o+d is known at the issue only when k >= d
        k = int(c.rsplit("lead", 1)[1]) if c.startswith("prev__") else 0
        w.loc[(day > k).to_numpy(), c] = 9999.0
    dirty = v3.forecast(v3.table(p, w, m, o), [o])[o]
    assert np.isfinite(clean).all()
    np.testing.assert_allclose(dirty, clean, rtol=0, atol=1e-6)

    # and it does react to what it should see: yesterday's wind
    w2 = weather.copy()
    wind = [c for c in w2.columns if c.startswith(f"prev__{WEATHER_VARS[1]}") and c.endswith("lead1")]
    w2.loc[(day == 0).to_numpy(), wind] *= 2
    assert np.abs(v3.forecast(v3.table(prices, w2, omip, o), [o])[o] - clean).mean() > 0.1
