"""Zero-leakage tests.  They FAIL if any feature or forecast for day D depends on data that did not exist
at the issue time E(D) = D-1 10:00 Europe/Madrid.

Method: corrupt everything the rules forbid (demand measured after the cut-off, weather valid after day D,
REE's own forecast everywhere) and require features / forecasts for D to be bit-identical.
A deliberately leaky feature is also built to prove the detector actually fires.
"""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from gridfc import features as F
from gridfc import models as M
from gridfc.data import LEAD_SUFFIX, OM_URL, TZ
from gridfc.dataset import TEST_START, Dataset, demand_cutoff, emission_time, load_dataset, obs_cutoff
from gridfc.eval import REFIT_LAG_DAYS, month_preds

DAYS = [
    dt.date(2024, 3, 31),
    dt.date(2024, 10, 27),
    dt.date(2024, 12, 25),
    dt.date(2025, 1, 1),
    dt.date(2025, 3, 30),
    dt.date(2025, 5, 2),
    dt.date(2025, 6, 16),
]  # incl. DST changes and holidays


@pytest.fixture(scope="module")
def ds():
    return load_dataset()


def corrupt(ds: Dataset, d) -> Dataset:
    """Copy of ds where everything unknown at the issue time of local date d is replaced by garbage."""
    rng = np.random.default_rng(0)
    cut = demand_cutoff(d)
    after = ds.index > cut  # demand hours starting after the cut-off
    end_d = (pd.Timestamp(d) + pd.Timedelta(days=1)).tz_localize(TZ).tz_convert("UTC")
    wx_after = ds.index >= end_d  # weather valid after the target day
    y, y_raw = ds.y.copy(), ds.y_raw.copy()
    y[after] = rng.uniform(1e5, 2e5, after.sum())
    y_raw[after] = rng.uniform(1e5, 2e5, after.sum())
    dem = ds.demand.copy()
    dem.loc[after, "real"] = -1e6
    dem["prevista"] = -1e6  # REE's forecast may never be an input
    dem["programada"] = -1e6
    wx, w = ds.wx.copy(), ds.weather.copy()
    wx.loc[wx_after, :] = 1e4
    w.loc[wx_after, :] = 1e4
    obs = ds.obs.copy()
    obs.loc[ds.index > obs_cutoff(d), :] = -1e4  # obs-like weather newer than issue time - 8 h
    valid = ds.valid.copy()
    valid[after] = ~valid[after]
    m9 = ds.m9.copy()
    m9[m9.index >= pd.Timestamp(d)] = 9e5  # 09:00-09:35 of day D itself or later
    return Dataset(dem, y, y_raw, valid, w, wx, obs, ds.date, m9)


def test_issue_time_is_10h_local_previous_day():
    e = emission_time(dt.date(2025, 7, 15))
    assert e == pd.Timestamp("2025-07-14 10:00", tz=TZ)
    assert demand_cutoff(dt.date(2025, 7, 15)) == pd.Timestamp("2025-07-14 08:00", tz=TZ)
    assert emission_time(dt.date(2025, 1, 15)).tz_convert("UTC").hour == 9  # winter time


def test_weather_source_is_archived_forecast_with_48h_lead():
    assert "previous-runs-api.open-meteo.com" in OM_URL and "archive-api" not in OM_URL
    assert LEAD_SUFFIX == "_previous_day2"


@pytest.mark.data
@pytest.mark.parametrize("d", DAYS)
def test_features_do_not_use_data_after_issue_time(ds, d):
    cfg = F.FeatureConfig()
    X0 = F.build_features(ds, cfg)
    X1 = F.build_features(corrupt(ds, d), cfg)
    rows = (ds.date == d).values
    cols = F.feature_cols(X0)
    a, b = X0.loc[rows, cols], X1.loc[rows, cols]
    bad = [c for c in cols if not np.array_equal(a[c].values, b[c].values, equal_nan=True)]
    assert not bad, f"features of {d} changed when post-issue data was corrupted: {bad}"
    assert np.array_equal(X0.loc[rows, "ref"].values, X1.loc[rows, "ref"].values, equal_nan=True)


@pytest.mark.data
def test_every_feature_config_field_is_covered(ds):
    """All alternative feature switches used in experiments are also leak-free."""
    d = dt.date(2025, 5, 2)
    rows = (ds.date == d).values
    for kw in (
        dict(temp="gfs"),
        dict(temp="madrid"),
        dict(relative=False),
        dict(holidays="national"),
        dict(local_lags=False),
        dict(similar_day=True, yearly=True, obs_wx=True, nwp_members=True),
        dict(temp="gfs", obs_wx=True, nwp_members=True),
        dict(m9=True, blocks=True, trend=True),
    ):
        cfg = F.FeatureConfig(**kw)
        X0, X1 = F.build_features(ds, cfg), F.build_features(corrupt(ds, d), cfg)
        cols = F.feature_cols(X0)
        assert np.array_equal(
            X0.loc[rows, cols].values.astype(float), X1.loc[rows, cols].values.astype(float), equal_nan=True
        ), kw


@pytest.mark.data
def test_detector_fires_on_a_leaky_feature(ds):
    """Sanity check of the method: a 24 h lag without the cut-off IS caught."""
    d = dt.date(2025, 5, 2)
    rows = (ds.date == d).values
    leaky0 = ds.y.shift(24)[rows].values
    leaky1 = corrupt(ds, d).y.shift(24)[rows].values
    assert not np.array_equal(leaky0, leaky1)
    cut = F.cutoff_times(ds)
    safe0, safe1 = F.lag(ds.y, 24, cut)[rows].values, F.lag(corrupt(ds, d).y, 24, cut)[rows].values
    assert np.array_equal(safe0, safe1, equal_nan=True)
    assert np.isnan(safe0).sum() >= 14  # hours after 08:00 of D-1 are not available


@pytest.mark.data
def test_lag_never_reaches_past_cutoff(ds):
    cut = F.cutoff_times(ds)
    for h in (24, 48, 168):
        v = F.lag(ds.y, h, cut)
        src = (ds.index - pd.Timedelta(hours=h)).tz_localize(None)
        assert (src[v.notna().values] <= cut[v.notna().values].values).all()


@pytest.mark.data
def test_5min_morning_window_ends_before_issue_time():
    """ds.m9 only reads 5-minute samples stamped 09:00..09:35 local: corrupting anything later changes nothing."""
    from gridfc.data import load_ree_5min
    from gridfc.dataset import LAST_5MIN_LOCAL, morning9

    assert LAST_5MIN_LOCAL <= "09:40"  # >= 20 min before the 10:00 issue time
    r = load_ree_5min()["Real"].loc["2025-02-01":"2025-03-01"]
    bad = r.copy()
    hm = bad.index.tz_convert(TZ).strftime("%H:%M")
    bad[(hm > LAST_5MIN_LOCAL)] = 1e6
    a, b = morning9(r), morning9(bad)
    assert len(a) >= 28 and np.array_equal(a.values, b.values)
    bad2 = r.copy()
    bad2[hm == "09:35"] = 1e6
    assert not np.array_equal(a.values, morning9(bad2).values)  # and the window really reaches 09:35


@pytest.mark.data
def test_whole_day_aggregates_refuse_day_minus_1(ds):
    with pytest.raises(AssertionError):
        F._day_map(pd.Series(dtype=float), ds.date, 1)


def _small_models():
    """The model classes and feature configurations of the final blend, shrunk to run fast."""
    from gridfc.linear import HourRidge
    from gridfc.zoo import B1

    fast = dict(n_estimators=40, learning_rate=0.1)
    return {
        "gbm_default_cfg": lambda: M.GBM(params=fast, train_start="2024-01-01"),
        "gbm_blocks_cfg": lambda: M.GBM(B1, params=fast, train_start="2024-01-01"),
        "gbm_members_cfg": lambda: M.GBM(
            B1.but(temp="gfs", obs_wx=True, nwp_members=True), params=fast, train_start="2024-01-01"
        ),
        "ridge_final_cfg": lambda: HourRidge(B1, alpha=3.0, halflife_days=730, rich=2, train_start="2022-01-01"),
    }


@pytest.mark.data
@pytest.mark.parametrize("name", ["gbm_default_cfg", "gbm_blocks_cfg", "gbm_members_cfg", "ridge_final_cfg"])
@pytest.mark.parametrize("d", [dt.date(2025, 3, 1), dt.date(2025, 6, 1)])
def test_fit_and_forecast_identical_when_future_is_corrupted(ds, name, d):
    """End to end: refit + forecast for the first day of a month, with all post-issue data corrupted."""
    train_end = d - dt.timedelta(days=REFIT_LAG_DAYS)
    p0 = _small_models()[name]().fit(ds, train_end).predict(ds, [d])
    bad = corrupt(ds, d)
    p1 = _small_models()[name]().fit(bad, train_end).predict(bad, [d])
    assert len(p0) == 24 and np.isfinite(p0.values).all()
    assert np.allclose(p0.values, p1.values, rtol=0, atol=1e-6)


def test_final_blend_only_combines_tested_members():
    best = M.REGISTRY["best"]()
    assert isinstance(best, M.Ensemble) and abs(best.weights.sum() - 1) < 1e-9
    from gridfc.linear import HourRidge

    for n in best.members:
        assert isinstance(M.REGISTRY[n](), (M.GBM, HourRidge))


@pytest.mark.data
def test_openstef_baseline_forecast_identical_when_future_is_corrupted(ds):
    d = dt.date(2025, 3, 1)
    train_end = d - dt.timedelta(days=REFIT_LAG_DAYS)

    def mk():
        return M.OpenSTEF("xgboost", train_from="2024-06-01")

    p0 = mk().fit(ds, train_end).predict(ds, [d])
    bad = corrupt(ds, d)
    p1 = mk().fit(bad, train_end).predict(bad, [d])
    assert len(p0) == 24 and np.allclose(p0.values, p1.values, rtol=0, atol=1e-6)


def test_training_rows_end_before_issue_time():
    """The model used from day M-01 is fitted on dates whose last hour was measured before E(M-01)."""
    d = dt.date(2025, 7, 1)
    train_end = d - dt.timedelta(days=REFIT_LAG_DAYS)
    last_hour_start = (pd.Timestamp(train_end) + pd.Timedelta(hours=23)).tz_localize(TZ)
    assert last_hour_start <= demand_cutoff(d)


@pytest.mark.data
def test_test_split_is_locked(ds):
    with pytest.raises(PermissionError):
        month_preds("naive_week", pd.Period(TEST_START, "M"), ds, allow_test=False, use_cache=False)


@pytest.mark.data
def test_scored_days_exclude_blackout(ds):
    assert not ds.valid[ds.date.isin([dt.date(2025, 4, 28), dt.date(2025, 4, 29)]).values].any()
