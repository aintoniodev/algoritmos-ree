"""Leakage tests of the nested protocol, the new model pieces and gridfc.live.

Same method as test_leakage.py: corrupt everything that did not exist at the issue time and require the
result to be identical.  The live tests replay a past day from the cache (GRIDFC_OFFLINE), with the download
functions wrapped so that every value stamped after the issue time is garbage."""

import dataclasses
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from gridfc import data as D
from gridfc import eval as ev
from gridfc import features as F
from gridfc import live, nested
from gridfc import models as M
from gridfc.data import TZ
from gridfc.dataset import LeakError, audit_asof, emission_time, load_dataset
from gridfc.stats import diebold_mariano, weekly_block_bootstrap
from gridfc.zoo import POOL, R1
from test_leakage import corrupt

LIVE_DAY = dt.date(2026, 11, 17)  # replayed from the cache: its issue time is 2026-11-16 10:00 Madrid


@pytest.fixture(scope="module")
def ds():
    return load_dataset()


# ------------------------------------------------------------------ nested protocol
@pytest.mark.data
def test_single_candidate_pool_is_plain_walk_forward(ds):
    p, W, _ = nested.nested_blend(["ridge_h16"], "2025-03", "2025-04", ds, verbose=False)
    ref = pd.concat(
        [ev.month_preds("ridge_h16", pd.Period(m, "M"), ds, allow_test=True) for m in ("2025-03", "2025-04")]
    )
    assert (W.values == 1).all() and np.array_equal(p.values, ref.reindex(p.index).values)


@pytest.mark.data
def test_weights_of_a_month_ignore_everything_measured_from_two_days_before_it(ds):
    """Blend weights and window length of month M depend only on targets dated <= M-01 minus 2 days."""
    pool, month = ["ridge_h16", "gbm_blocks"], "2025-03"
    _, W0, L0 = nested.nested_blend(pool, month, month, ds, verbose=False)
    bad_from = (ds.date > dt.date(2025, 2, 27)).values
    y = ds.y_raw.copy()
    y[bad_from] = 1e6
    _, W1, L1 = nested.nested_blend(pool, month, month, dataclasses.replace(ds, y_raw=y), verbose=False)
    assert np.array_equal(W0.values, W1.values) and L0.equals(L1)
    y2 = ds.y_raw.copy()
    y2[(ds.date > dt.date(2025, 1, 15)).values & (ds.date <= dt.date(2025, 2, 27)).values] += 3000.0
    _, W2, _ = nested.nested_blend(pool, month, month, dataclasses.replace(ds, y_raw=y2), verbose=False)
    assert W2.notna().all().all()  # (and the weights do read the targets they are allowed to read)


def test_greedy_weights_live_on_the_simplex():
    rng = np.random.default_rng(0)
    y = rng.normal(size=500)
    P = np.column_stack([y + rng.normal(scale=s, size=500) for s in (0.1, 1.0, 3.0)])
    w = nested.greedy_weights(P, y)
    assert abs(w.sum() - 1) < 1e-12 and (w >= 0).all() and w[0] > 0.8


# ------------------------------------------------------------------ new features / models
@pytest.mark.data
@pytest.mark.parametrize("d", [dt.date(2025, 12, 12), dt.date(2026, 3, 29), dt.date(2026, 10, 25), dt.date(2026, 5, 1)])
def test_regime_feature_config_is_leak_free(ds, d):
    X0, X1 = F.build_features(ds, R1), F.build_features(corrupt(ds, d), R1)
    rows, cols = (ds.date == d).values, F.feature_cols(X0)
    assert np.array_equal(
        X0.loc[rows, cols].values.astype(float), X1.loc[rows, cols].values.astype(float), equal_nan=True
    )


@pytest.mark.data
def test_regime_flag_is_a_function_of_the_date_only(ds):
    X = F.build_features(ds, R1)
    assert (X["regime"] == (pd.to_datetime(X["date"]) >= F.SELF_CONSUMPTION_SINCE).astype(float)).all()


@pytest.mark.data
@pytest.mark.parametrize("name", [n for n in POOL if not hasattr(M.REGISTRY[n](), "predict_month")])
def test_pool_models_fit_and_forecast_identically_when_future_is_corrupted(ds, name):
    d = dt.date(2026, 6, 1)
    train_end = d - dt.timedelta(days=ev.REFIT_LAG_DAYS)
    mk = M.REGISTRY[name]

    def small(m):
        if isinstance(m, M.GBM):
            m.params.update(n_estimators=40, learning_rate=0.1)
            m.train_start = "2024-01-01"
        elif hasattr(m, "train_start"):
            m.train_start = "2023-01-01"
        if hasattr(m, "seeds") and not isinstance(m, M.GBM):
            m.seeds = (0,)
        return m

    bad = corrupt(ds, d)
    p0 = small(mk()).fit(ds, train_end).predict(ds, [d])
    p1 = small(mk()).fit(bad, train_end).predict(bad, [d])
    assert len(p0) == 24 and np.isfinite(p0.values).all()
    assert np.allclose(p0.values, p1.values, rtol=0, atol=1e-6)


@pytest.mark.data
@pytest.mark.parametrize("name", [n for n in POOL if isinstance(M.REGISTRY[n](), M.OnlineAdapter)])
def test_online_adapter_only_reads_errors_measured_before_issue_time(ds, name):
    """The correction for day D is identical when every demand value after the cut-off of D is garbage."""
    month, d = pd.Period("2026-06", "M"), dt.date(2026, 6, 17)
    rows = (ds.date == d).values
    p0 = M.REGISTRY[name]().predict_month(ds, month, True)
    p1 = M.REGISTRY[name]().predict_month(corrupt(ds, d), month, True)
    a, b = p0.reindex(ds.index[rows]).values, p1.reindex(ds.index[rows]).values
    assert np.isfinite(a).all() and np.allclose(a, b, rtol=0, atol=1e-9)
    base = ev.month_preds(M.REGISTRY[name]().base, month, ds, allow_test=True).reindex(ds.index[rows]).values
    assert not np.allclose(a, base)  # the adapter does something


# ------------------------------------------------------------------ gridfc.live
def _garbage_after(asof, target):
    """Wrap the download functions: anything that did not exist at `asof` becomes garbage."""
    end_d = (pd.Timestamp(target) + pd.Timedelta(days=1)).tz_localize(TZ).tz_convert("UTC")
    ree, wx, multi, raw = D.fetch_ree_month, D.fetch_weather_month, D._fetch_multi, D._fetch_raw

    def f_ree(first, last):
        df = ree(first, last).copy()
        df.loc[df.index > asof, "Real"] = 9e5
        df[[c for c in df.columns if c != "Real"]] = -9e5  # REE's own forecast / schedule: never readable
        return df

    def f_wx(first, last):
        df = wx(first, last).copy()
        df.loc[df.index >= end_d, :] = 1e4
        return df

    def f_multi(first, last, *a):
        df = multi(first, last, *a).copy()
        df.loc[df.index >= end_d, :] = 1e4
        return df

    def f_raw(first, last, model, hourly, tag):
        df = raw(first, last, model, hourly, tag).copy()
        for c in df.columns:
            late = df.index >= end_d if c[1].endswith("_previous_day2") else df.index > asof - pd.Timedelta(hours=8)
            df.loc[late, c] = -1e4
        return df

    return dict(fetch_ree_month=f_ree, fetch_weather_month=f_wx, _fetch_multi=f_multi, _fetch_raw=f_raw)


@pytest.fixture()
def offline(monkeypatch):
    monkeypatch.setenv("GRIDFC_OFFLINE", "1")
    load_dataset.cache_clear()
    yield monkeypatch
    load_dataset.cache_clear()


@pytest.fixture(scope="module")
def clean_issue():
    """live.issue(LIVE_DAY, E) on the untouched cache: the reference several live tests compare against (computed
    once; each test that needs it used to recompute the identical call)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("GRIDFC_OFFLINE", "1")
        load_dataset.cache_clear()
        try:
            return live.issue(LIVE_DAY, emission_time(LIVE_DAY))
        finally:
            load_dataset.cache_clear()


@pytest.mark.data
def test_live_dataset_holds_nothing_stamped_after_issue_time(offline):
    E = emission_time(LIVE_DAY)
    ds = load_dataset(end=LIVE_DAY, asof=E)
    assert ds.y_raw.dropna().index.max() + pd.Timedelta(hours=1) <= E
    assert ds.index.max() == pd.Timestamp("2026-11-17 23:00", tz=TZ).tz_convert("UTC")
    assert ds.demand[["prevista", "programada"]].isna().all().all()
    assert pd.Timestamp(ds.m9.index.max()).date() == LIVE_DAY - dt.timedelta(days=1)


@pytest.mark.data
def test_audit_fails_if_post_issue_data_reaches_a_live_dataset(offline):
    """The guard itself: a dataset built without the as-of cut is refused."""
    E = emission_time(LIVE_DAY)
    full = load_dataset(end=LIVE_DAY)  # no cut: holds demand measured after E
    with pytest.raises(LeakError):
        audit_asof(full, E)
    clean = load_dataset(end=LIVE_DAY, asof=E)
    for field, value in (
        ("y_raw", clean.y_raw.fillna(1.0)),
        ("obs", clean.obs.fillna(1.0)),
        ("demand", clean.demand.assign(prevista=1.0)),
    ):
        with pytest.raises(LeakError):
            audit_asof(dataclasses.replace(clean, **{field: value}), E)


@pytest.mark.data
def test_live_forecast_is_identical_when_everything_after_issue_time_is_garbage(offline, clean_issue):
    """FAILS if gridfc.live reads any datum stamped after the issue time: the forecast would move."""
    E = emission_time(LIVE_DAY)
    out0, wx0, meta0 = clean_issue
    load_dataset.cache_clear()
    for k, f in _garbage_after(E, LIVE_DAY).items():
        offline.setattr(D, k, f)
    out1, wx1, meta1 = live.issue(LIVE_DAY, E)
    assert len(out0) == 24 and np.isfinite(out0.values).all()
    assert np.allclose(out0.values, out1.values, rtol=0, atol=1e-6)
    assert np.array_equal(wx0.values, wx1.values, equal_nan=True) and meta0["weights"] == meta1["weights"]


@pytest.mark.data
def test_live_run_later_than_issue_time_still_cuts_data_at_issue_time(offline, clean_issue):
    E = emission_time(LIVE_DAY)
    a, m0 = clean_issue[0].drop(columns="openstef_mw"), clean_issue[2]
    load_dataset.cache_clear()
    b, _, m1 = live.issue(LIVE_DAY, E + pd.Timedelta(hours=7), with_baseline=False)
    assert list(a.columns) == list(b.columns)  # the forecast and every series of the issue
    assert np.allclose(a.values, b.values, rtol=0, atol=1e-6) and m1["late"] and not m0["late"]


@pytest.mark.data
def test_live_matches_the_backtest_forecast_of_the_same_day(offline, ds, clean_issue):
    """Replaying a backtest day through gridfc.live gives the backtest forecast (same code, same data age)."""
    from gridfc import stack

    out = clean_issue[0]
    p, _, _ = nested.nested_blend(POOL, "2026-11", "2026-11", ds, verbose=False)
    assert np.allclose(out["old_blend_mw"].values, p.reindex(out.index).values, rtol=0, atol=1e-3)
    h, _, _ = stack.history_blend(stack.POOL, "2026-11", ds)
    final = stack.issued(h, stack.members_frame(stack.POOL, "2026-11", ds), ds)
    # the stack refits its members on the cut dataset: float noise of ~0.02 MW, not a different forecast
    assert np.allclose(out["r3_blend_mw"].values, h.reindex(out.index).values, rtol=0, atol=0.05)
    assert np.allclose(out["gridfc_mw"].values, final.reindex(out.index).values, rtol=0, atol=0.05)
    # the Kalman members are walked again on the cut dataset; the PREREG-5 and PREREG-4 forecasts are kept alongside
    C = stack.members_frame(sorted(set(stack.POOL + stack.P5_POOL)), "2026-11", ds)
    for k in ("k2_kalman", "r3_kalman"):
        assert np.allclose(out[f"{k}_mw"].values, C[k].reindex(out.index).values, rtol=0, atol=0.05)
    for name, pool in (("prereg5_mw", stack.P5_POOL), ("prereg4_mw", stack.P4_POOL)):
        q, _, _ = stack.history_blend(pool, "2026-11", ds)
        ref = stack.issued(q, C, ds, members=stack.P4_POOL)
        assert np.allclose(out[name].values, ref.reindex(out.index).values, rtol=0, atol=0.05)
    rv = pd.concat(
        [ev.month_preds("ridge_v2", m, ds, allow_test=True) for m in pd.period_range("2026-07", "2026-11", freq="M")]
    )
    g4 = stack.g4(rv, ds, "2026-09-01")  # the long history run of the intraday backtest (gridfc_intraday.r3_run)
    assert np.allclose(out["g4_mw"].values, g4.reindex(out.index).values, rtol=0, atol=1e-3)


def test_issued_forecast_is_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "LIVE", tmp_path)
    idx = pd.date_range("2026-12-12 23:00", periods=24, freq="1h", tz="UTC")
    out, wx = pd.DataFrame({"gridfc_mw": 1.0}, index=idx), pd.DataFrame({"fc48_t": 1.0}, index=idx)
    meta = dict(target_day="2026-12-13", nominal_issue="2026-12-12T10:00:00+01:00")
    live.write_forecast(out.copy(), wx.copy(), meta, pd.Timestamp("2026-12-12 09:51", tz=TZ))
    with pytest.raises(FileExistsError):
        live.write_forecast(out.copy(), wx.copy(), meta, pd.Timestamp("2026-12-12 09:52", tz=TZ))


@pytest.mark.data
@pytest.mark.network
def test_live_weather_snapshots_equal_the_archive():
    """Empirical check of the weather issue time: what was downloaded live for day D must be what the archive
    returns for D afterwards.  Needs the network; skipped until a snapshot is old enough to compare."""
    r = live.check_weather()
    if not r["n"]:
        pytest.skip(r["text"])
    assert r["ok"], r["text"]


# ------------------------------------------------------------------ statistics
def test_dm_and_bootstrap_detect_a_clearly_better_model():
    idx = pd.date_range("2025-01-01", periods=24 * 140, freq="1h", tz="UTC")
    rng = np.random.default_rng(1)
    good, bad = (
        pd.Series(np.abs(rng.normal(300, 80, len(idx))), idx),
        pd.Series(np.abs(rng.normal(420, 80, len(idx))), idx),
    )
    dm = diebold_mariano(good, bad)
    assert dm["dm"] < -5 and dm["p"] < 1e-6 and dm["n_days"] >= 140
    bs = weekly_block_bootstrap(pd.DataFrame({"good": good, "bad": bad}))
    assert bs["good"]["lo"] < good.mean() < bs["good"]["hi"] and bs["bad"]["diff_hi"] < 0
    same = diebold_mariano(good, good + rng.normal(0, 1, len(idx)))
    assert same["p"] > 0.01
