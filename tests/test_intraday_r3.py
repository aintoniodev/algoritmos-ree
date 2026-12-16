"""The round-3 intraday model (gridfc_intraday.r3, r3_run) on synthetic data: what a forecast may read, the model
store, and the live issue equal to the backtest.  Hermetic: no data/, no network; the walk dates are moved into a
five-month synthetic world and LightGBM runs a few rounds."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gridfc_intraday import r3, r3_run
from gridfc_intraday.core import LAG, TZ

T0, T1 = "2025-01-15", "2025-06-12"


SMALL = {
    (r3, "RIDGE_START"): "2025-03",
    (r3, "SCALE_END"): "2025-04",
    (r3, "GBM_START"): "2025-05",
    (r3, "NEW"): pd.Timestamp("2025-05-10", tz=TZ),
    (r3, "ROUNDS"): 5,
    (r3_run, "WINDOW"): pd.Timedelta(days=16),
}


@pytest.fixture(scope="module")
def small():
    """Walk dates inside the synthetic world and 5 boosting rounds."""
    with pytest.MonkeyPatch.context() as mp:
        for (mod, k), v in SMALL.items():
            mp.setattr(mod, k, v)
        yield


def _world(seed=0):
    rng = np.random.default_rng(seed)
    i5 = pd.date_range(pd.Timestamp(T0, tz="UTC"), pd.Timestamp(T1, tz="UTC"), freq="5min", inclusive="left")
    loc = i5.tz_convert(TZ)
    t = loc.hour.values + loc.minute.values / 60
    shape = 28000 + 4000 * np.sin(2 * np.pi * (t - 6) / 24) - 2500 * (loc.dayofweek.values >= 5)
    noise = np.cumsum(rng.normal(0, 15, len(i5)))
    real = pd.Series(shape + noise - pd.Series(noise).rolling(288, min_periods=1).mean().values, index=i5)
    y = real.groupby(real.index.floor("1h")).mean()
    idx = y.index
    da = pd.DataFrame(
        {
            c: y + rng.normal(b, 300, len(idx))
            for c, b in (
                ("final", 50),
                ("f1_blend", 80),
                ("f1_ridge", -100),
                ("f1_mlp", 120),
                ("f1_gbm_reg", 0),
                ("old_blend", 150),
                ("g4", -60),
                ("ridge_v2", 200),
            )
        },
        index=idx,
    )
    da["sw"], da["cc"] = rng.uniform(0, 600, len(idx)), rng.uniform(0, 100, len(idx))
    return real, da


def _model(world, store_dir, end="2025-06"):
    real, da = world
    stop = r3.month_start(pd.Period(end, "M") + 1) - pd.Timedelta(hours=1)
    A = r3_run.frame(da[da.index <= stop], real)
    F = r3.features(A, real)
    T = r3.targets(A, F.index)
    st = r3.Store(store_dir)
    r3.prepare(F, T, end, st, log=lambda *a: None)
    return A, F, T, st


def test_features_of_an_issue_hour_read_nothing_after_its_cut():
    real, da = _world()
    H = pd.Timestamp("2025-05-20 10:00", tz="UTC")
    tau = H + pd.Timedelta(minutes=50)

    def row(real, da):
        A = r3_run.frame(da, real)
        return r3.features(A, real).loc[H]

    clean = row(real[real.index <= tau - LAG], da[da.index <= H + pd.Timedelta(hours=6)])
    bad_r, bad_d = real.copy(), da.copy()
    bad_r[bad_r.index > tau - LAG] = 1e6
    bad_d[bad_d.index > H + pd.Timedelta(hours=6)] = -1e6
    pd.testing.assert_series_equal(row(bad_r, bad_d), clean)
    assert clean[r3.gbm_cols(6) + r3.H1_NEW].notna().mean() > 0.9


def test_ridge_coefficients_of_a_month_ignore_later_rows_and_where_the_data_end():
    real, da = _world()
    A = r3_run.frame(da, real)
    F = r3.features(A, real)
    T = r3.targets(A, F.index)
    cfg = r3.member_cfg(365.0, 2.0)
    _, c1 = r3.ridge_walk(F, T, r3.ridge_cols, cfg, "2025-03", "2025-04", keep=["2025-04"])
    a = r3.month_start("2025-04")
    late = F.index + pd.Timedelta(hours=6) >= a
    F2, T2 = F.copy(), T.copy()
    F2.loc[late] = F2.loc[late] * 3 + 7
    T2.loc[late] = -T2.loc[late]
    _, c2 = r3.ridge_walk(F2, T2, r3.ridge_cols, cfg, "2025-03", "2025-06", keep=["2025-04"])
    for k, (mu, _sd, c) in c1["2025-04"].items():
        assert np.allclose(c, c2["2025-04"][k][2], rtol=1e-9, atol=1e-9)
        assert np.array_equal(mu, c2["2025-04"][k][0])


def test_bias_never_reads_the_issue_or_later_residuals():
    idx = pd.date_range("2025-05-01", periods=24 * 40, freq="1h", tz="UTC")
    rng = np.random.default_rng(1)
    P0 = pd.DataFrame(rng.normal(0, 100, (len(idx), 6)), index=idx, columns=range(1, 7))
    T = pd.DataFrame(rng.normal(50, 100, (len(idx), 6)), index=idx, columns=range(1, 7))
    since = pd.Timestamp("2025-05-05", tz=TZ)
    b = r3.ewma_bias(P0, T, since)
    i = 24 * 30 + 5
    T2 = T.copy()
    T2.iloc[i:] = 1e6
    assert b.iloc[: i + 1].equals(r3.ewma_bias(P0, T2, since).iloc[: i + 1])
    assert (b[idx < since] == 0).all().all() and b.iloc[i].abs().gt(0).all()


def test_store_files_are_written_once(tmp_path):
    st = r3.Store(tmp_path)
    st.put_ridge("2025-05", {0: {(1, 1): (np.zeros(2), np.ones(2), np.ones(3))}})
    st.put_ridge("2025-05", {0: {}})
    assert (1, 1) in st.ridge("2025-05")[0]
    with pytest.raises(FileNotFoundError):
        st.gbm("2025Q2")


@pytest.fixture(scope="module")
def fitted(small, tmp_path_factory):
    """The store fitted through 2025-05, its files, then extended through 2025-06."""
    world, root = _world(), tmp_path_factory.mktemp("r3") / "store"
    _model(world, root, end="2025-05")
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    return world, before, *_model(world, root, end="2025-06")


def test_live_issue_equals_the_backtest_and_ignores_what_comes_after_the_cut(fitted):
    world, _, A, F, T, st = fitted
    real, da = world
    rows = (F.index >= r3.month_start(r3.GBM_START)) & (F.index <= A.index.max())
    P, _ = r3.predict(F, T, st, rows)
    D = r3_run.demand(P, A)
    files = sorted(st.root.rglob("*"))
    for local in ("2025-05-22 09:50", "2025-06-03 18:50"):
        tau = pd.Timestamp(local, tz=TZ)
        H = tau.tz_convert("UTC").floor("1h")
        d = r3_run.forecast(tau, real, da, st)
        assert np.allclose(d["intradia_mw"].values, D.loc[H].values, rtol=0, atol=1e-6)
        bad_r, bad_d = real.copy(), da.copy()
        bad_r[bad_r.index > tau - LAG] = 1e6
        bad_d[bad_d.index > H + pd.Timedelta(hours=6)] = -1e6
        assert r3_run.forecast(tau, bad_r, bad_d, st)["intradia_mw"].equals(d["intradia_mw"])
        assert (pd.to_datetime(d["target_utc"], utc=True) > tau).all()
    assert sorted(st.root.rglob("*")) == files  # a forecast never writes to the store


def test_prepare_adds_a_month_without_touching_stored_ones(fitted):
    _, before, _, _, _, st = fitted
    assert st.has_ridge("2025-05") and st.has_ridge("2025-06") and st.has_gbm("2025Q2")
    assert not any(p.name.startswith("2025-06") for p in before)
    assert all(p.read_bytes() == b for p, b in before.items())


def test_dayahead_reads_live_days_only_with_their_series(tmp_path):
    idx = pd.date_range(
        pd.Timestamp("2026-11-01", tz=TZ), pd.Timestamp("2026-12-01", tz=TZ), freq="1h", inclusive="left"
    ).tz_convert("UTC")
    hist = pd.DataFrame(1.0, index=idx, columns=r3_run.DA_COLS)
    live = tmp_path / "live"
    for sub in ("series", "weather"):
        (live / sub).mkdir(parents=True)

    def write(day, series=True):
        h = pd.date_range(pd.Timestamp(day, tz=TZ), periods=24, freq="1h").tz_convert("UTC")
        key = h.strftime("%Y-%m-%dT%H:%MZ")
        pd.DataFrame({"time_utc": key, "gridfc_mw": 2.0}).to_csv(live / f"{day}.csv", index=False)
        pd.DataFrame({"time_utc": key, "fc48_sw_blend": 3.0, "fc48_cc_blend": 4.0}).to_csv(
            live / "weather" / f"{day}.csv", index=False
        )
        if series:
            cols = {c: 5.0 for _, c in r3_run.LIVE_COLS.values() if not c.startswith(("gridfc", "fc48"))}
            pd.DataFrame({"time_utc": key, **cols}).to_csv(live / "series" / f"{day}.csv", index=False)

    write("2026-12-01", series=False)  # issued before PREREG-4: no round-3 forecast
    write("2026-12-02")
    until = pd.Timestamp("2026-12-02 12:00", tz=TZ)
    out = r3_run.dayahead(until, hist, live)
    day = out.index.tz_convert(TZ).strftime("%Y-%m-%d")
    d1, d2 = out[day == "2026-12-01"], out[day == "2026-12-02"]
    assert len(d1) == 24 and d1.isna().all().all() and (out[day == "2026-11-30"]["final"] == 1.0).all()
    assert (d2["final"] == 2.0).all() and (d2["sw"] == 3.0).all() and (d2["g4"] == 5.0).all()
    assert d2["ridge_v2"].isna().all() and out.index.max() == until.tz_convert("UTC")


def test_live_r3_issue_file_has_the_forecast_and_ree_at_issue_time(fitted, tmp_path):
    from gridfc_intraday import live, live_r3

    world, _, _, _, _, st = fitted
    real, da = world
    tau = pd.Timestamp("2025-06-03 18:50", tz=TZ)
    r5 = pd.DataFrame({"Real": real, "Prevista": real + 100.0})
    d = live_r3.issue(tau, r5, da, st)
    assert d["intradia_mw"].equals(r3_run.forecast(tau, real, da, st)["intradia_mw"].round(1))
    assert d["ree_prevista_at_issue_mw"].notna().all() and d.attrs["model"] == "gridfc_intraday.r3"
    f = live.write(d, tau, tmp_path)
    assert f.relative_to(tmp_path).as_posix() == "2025-06-03/1850.csv"
    with pytest.raises(FileExistsError):
        live.write(d, tau, tmp_path)
    back = live.read_issues(tmp_path)  # the scoring reader of core / rich reads it (no git: not on time)
    assert back["intradia_mw"].tolist() == d["intradia_mw"].tolist()
