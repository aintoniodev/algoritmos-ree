"""The PREREG-4 day-ahead stack (gridfc.stack): rebase term, member layers and posts on synthetic data.

Hermetic: no data/, no network.  Causality is tested the usual way: change everything a day's forecast may not
read and require that day's output to stay identical."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from gridfc import adapt2, posts, regime, regridge
from gridfc.data import TZ
from gridfc.nested import base_tasks

START, END = "2023-09-01", "2025-05-31"


def _hours(a=START, b=END):
    return pd.date_range(pd.Timestamp(a, tz=TZ), pd.Timestamp(b, tz=TZ) + pd.Timedelta(hours=23), freq="1h").tz_convert(
        "UTC"
    )


class _DS(SimpleNamespace):
    """Stand-in for gridfc.dataset.Dataset (weak-referenceable, like the dataclass)."""


def _local_date(idx):
    return pd.Series(idx.tz_convert(TZ).date, index=idx)


@pytest.fixture(scope="module")
def world():
    """Hourly synthetic demand with a daily/weekly shape, three members, a blend and the matching meta / ds."""
    idx = _hours()
    rng = np.random.default_rng(0)
    loc = idx.tz_convert(TZ)
    shape = 28000 + 4000 * np.sin(2 * np.pi * (loc.hour - 6) / 24) - 3000 * (loc.dayofweek >= 5)
    y = pd.Series(shape + rng.normal(0, 400, len(idx)), index=idx)
    mem = pd.DataFrame(
        {k: y + rng.normal(b, 500, len(idx)) for k, b in (("r", 100), ("m", -200), ("g", 300))}, index=idx
    )
    p = mem.mean(axis=1)
    wx = pd.DataFrame(
        {
            c: rng.uniform(0, 1, len(idx))
            for c in ("sw_blend", "hdd", "cdd", "cc_blend", "wind", "precip", "sw_gfs", "cc_gfs")
        },
        index=idx,
    )
    wx.loc[idx < regime.CUT, ["sw_blend", "cc_blend"]] = np.nan
    obs = pd.DataFrame({"sw": 300.0, "cc": 20.0}, index=idx)
    date = _local_date(idx)
    m9 = y[loc.hour == 9].groupby(pd.to_datetime(loc[loc.hour == 9].date)).mean()
    m9.index = m9.index.date
    ds = _DS(y_raw=y.copy(), valid=pd.Series(True, index=idx), wx=wx, obs=obs, m9=m9, date=date)
    meta = pd.DataFrame({"hour": loc.hour, "dow": loc.dayofweek, "date": date.values}, index=idx)
    return SimpleNamespace(idx=idx, y=y, mem=mem, p=p, ds=ds, meta=meta)


# ------------------------------------------------------------------ rebase term
def test_rebase_term_is_zero_from_the_change_of_definition_on():
    idx = _hours("2025-11-25", "2025-12-31")
    loc = idx.tz_convert(TZ)
    sw = np.clip(800 * np.sin(np.pi * (loc.hour - 7) / 12), 0, None)
    X = pd.DataFrame({"sw": sw, "date": loc.date}, index=idx)
    for slope in (None, 0.08):
        t = regime.sc_term(X, slope=slope)
        new = idx >= regime.SINCE
        assert (t[new] == 0).all(), slope
        assert t[~new].max() > 1000 and (t[~new] >= 0).all(), slope  # midday: several GW of self-consumption
    assert pd.Timestamp(regime.SINCE).tz_convert(TZ) == pd.Timestamp("2025-12-11 00:00", tz=TZ)


def test_trend_term_grows_with_the_slope_and_follows_the_clear_sky_shape():
    idx = _hours("2023-06-01", "2023-06-03")
    loc = idx.tz_convert(TZ)
    X = pd.DataFrame({"sw": np.where((loc.hour > 8) & (loc.hour < 20), 500.0, 0.0), "date": loc.date}, index=idx)
    t0, t8 = regime.sc_term(X, slope=0.0), regime.sc_term(X, slope=0.08)
    assert np.allclose(t8[t0 > 0] / t0[t0 > 0], 1 + 0.08 * (2023 + 151 / 365 - 2020), rtol=1e-3)
    night = (loc.hour < 4) | (loc.hour > 22)
    assert (t8[night] == 0).all() and t8.max() > 0


def test_rebase_and_obsfill_do_not_modify_the_dataset(world):
    ds = world.ds
    wx0, y0 = ds.wx.copy(), ds.y_raw.copy()
    d2 = regime.obsfilled(ds)
    assert d2.wx.loc[d2.wx.index < regime.CUT, "sw_blend"].eq(300.0).all()
    assert d2.wx.loc[d2.wx.index >= regime.CUT, "sw_blend"].equals(wx0.loc[wx0.index >= regime.CUT, "sw_blend"])
    term = pd.Series(10.0, index=ds.y_raw.index)
    d3 = regime.rebased(_DS(**{**vars(ds), "y": ds.y_raw}), term)
    assert np.allclose(d3.y_raw - ds.y_raw, 10.0)
    assert ds.wx.equals(wx0) and ds.y_raw.equals(y0)


# ------------------------------------------------------------------ ridge
def _packed(n_days=400, seed=1):
    rng = np.random.default_rng(seed)
    idx = _hours("2019-01-01", str((pd.Timestamp("2019-01-01") + pd.Timedelta(days=n_days - 1)).date()))
    loc = idx.tz_convert(TZ)
    Z = pd.DataFrame({"a": rng.normal(size=len(idx)), "sw": rng.uniform(0, 1, len(idx))}, index=idx)
    X = pd.DataFrame(
        {
            "date": loc.date,
            "ref": 30000.0,
            "y": 30000 * (1 + 0.01 * Z["a"] + 0.02 * Z["sw"]),
            "hour": loc.hour,
            "valid": True,
            "lag_48": 1.0,
            "regime": 0.0,
        },
        index=idx,
    )
    return regridge.pack(X, Z), X


def test_ridge_fit_reads_only_rows_up_to_its_train_end():
    P, X = _packed()
    te = pd.Timestamp("2019-10-31").date()
    a = regridge.fit_ridge(P, te)
    P2 = dict(P, y=np.where(P["dvals"] > np.datetime64(te), 1e9, P["y"]))
    b = regridge.fit_ridge(P2, te)
    for h in range(24):
        assert np.array_equal(a["models"][h][0], b["models"][h][0])
    days = [d for d in sorted(set(X["date"])) if d > te]
    assert np.array_equal(regridge.predict_ridge(a, P, days).values, regridge.predict_ridge(b, P, days).values)


# ------------------------------------------------------------------ a2post
def test_a2post_of_a_day_never_reads_later_days(world):
    """The long run equals the run on the history cut at the month, and garbage after D-1 09:00 local leaves D."""
    D = pd.Timestamp("2025-01-15")
    full = adapt2.a2post(world.mem["r"], world.ds, world.meta)
    dates = pd.to_datetime(world.meta["date"].values)
    hist = world.mem["r"][dates <= pd.Timestamp("2025-01-31")]
    cut = adapt2.a2post(hist, world.ds, world.meta)
    jan = (dates >= pd.Timestamp("2025-01-01")) & (dates <= pd.Timestamp("2025-01-31"))
    assert np.allclose(full[jan].values, cut.reindex(world.idx[jan]).values, rtol=0, atol=1e-9)

    known = world.idx < pd.Timestamp(D - pd.Timedelta(days=1), tz=TZ) + pd.Timedelta(hours=9)
    later = dates > D
    y_bad = world.ds.y_raw.where(known, 99999.0)
    m9_bad = world.ds.m9.copy()
    m9_bad[pd.to_datetime(m9_bad.index) >= D] = 1.0
    ds_bad = _DS(**{**vars(world.ds), "y_raw": y_bad, "m9": m9_bad})
    base_bad = world.mem["r"].where(~later, 1.0)
    bad = adapt2.a2post(base_bad, ds_bad, world.meta)
    day = dates == D
    assert np.allclose(full[day].values, bad[day].values, rtol=0, atol=1e-9)
    assert not np.allclose(full[later].values, bad[later].values)


def test_a2post_live_shape_equals_the_backtest(world):
    """Live: the history ends at D and nothing after D-1 08:59 local is measured.  Day D gets the same correction as
    in the backtest, where D and the days after it are measured."""
    D = pd.Timestamp("2025-02-12")
    full = adapt2.a2post(world.mem["r"], world.ds, world.meta)
    dates = pd.to_datetime(world.meta["date"].values)
    known = world.idx < pd.Timestamp(D - pd.Timedelta(days=1), tz=TZ) + pd.Timedelta(hours=9)
    m9 = world.ds.m9[pd.to_datetime(world.ds.m9.index) < D]
    live = _DS(**{**vars(world.ds), "y_raw": world.ds.y_raw.where(known), "m9": m9})
    out = adapt2.a2post(world.mem["r"][dates <= D], live, world.meta)
    day = dates == D
    assert np.allclose(full[day].values, out.reindex(world.idx[day]).values, rtol=0, atol=1e-9)
    assert not np.allclose(full[day].values, world.mem["r"][day].values), "no correction on D"


# ------------------------------------------------------------------ posts
def test_anchor_post_is_ninety_percent_blend_plus_ten_percent_clipped_member_mean():
    idx = _hours("2025-03-03", "2025-03-03")
    C = pd.DataFrame({"r": 30000.0, "m": 30100.0, "g": 33000.0}, index=idx)
    p = pd.Series(31000.0, index=idx)
    out = posts.anchor_post(p, C)
    med = 30100.0
    clipped = np.mean([max(30000.0, med * 0.99), 30100.0, min(33000.0, med * 1.01)])
    assert np.allclose(out.values, 0.9 * 31000.0 + 0.1 * clipped)
    assert np.allclose(posts.anchor_post(C["m"], C).values, 0.9 * 30100 + 0.1 * clipped)


def test_special_day_classes():
    days = pd.to_datetime(
        [
            "2024-05-01",
            "2025-08-15",
            "2025-08-16",
            "2022-12-07",
            "2024-12-24",
            "2022-12-24",
            "2025-01-07",
            "2025-04-20",
            "2025-04-23",
            "2025-03-12",
        ]
    )
    k = posts.day_keys(days).reindex(days)
    assert k.tolist() == ["may1", "aug15_wd", None, "sandwich", "dec24_wd", "dec24_we", "jan7_8", None, "east_p3", None]


def test_posts_of_a_day_read_no_target_after_d_minus_2(world):
    """Everything measured from D-1 on, and every forecast for days after D, is garbage: day D does not move.
    Each day has earlier days of its class in the history (one earlier May 1: level post only), so posts act."""
    C, p, y = world.mem, world.p, world.y
    dates = pd.to_datetime(world.meta["date"].values)
    for D in (pd.Timestamp("2025-01-08"), pd.Timestamp("2025-04-24"), pd.Timestamp("2025-05-01")):
        out = posts.final_posts(p, C, y)
        y_bad = y.where(dates <= D - pd.Timedelta(days=2), 1.0)
        later = dates > D
        C_bad, p_bad = C.where(np.repeat(~later[:, None], C.shape[1], 1), 5.0), p.where(~later, 7.0)
        bad = posts.final_posts(p_bad, C_bad, y_bad)
        day = dates == D
        assert np.allclose(out[day].values, bad[day].values, rtol=0, atol=1e-9), D
        assert not np.allclose(out[day].values, posts.anchor_post(p, C)[day].values), f"posts inactive on {D}"


def test_posts_train_mask_removes_hours_from_the_history(world):
    C, p, y = world.mem, world.p, world.y
    dates = pd.to_datetime(world.meta["date"].values)
    D = pd.Timestamp("2025-01-08")
    keep = ~((dates.month == 1) & (dates.day == 7) & (dates.year == 2024))
    a = posts.final_posts(p, C, y, train=keep)
    b = posts.final_posts(p, C, y.where(keep))
    day = dates == D
    assert np.allclose(a[day].values, b[day].values, rtol=0, atol=1e-9)


# ------------------------------------------------------------------ registry
def test_a2post_members_need_the_pre_base_before_2024_and_the_post_base_after():
    tasks = base_tasks(["f1_mlp", "r3_ridge"], [pd.Period("2023-12", "M"), pd.Period("2024-01", "M")])
    names = {(n, str(m)) for n, m in tasks}
    assert ("day_mlp", "2023-12") in names and ("f1_mlp_post", "2024-01") in names
    assert ("f1_mlp_post", "2023-12") not in names and ("day_mlp", "2024-01") not in names
    for v in ("hl1460", "alpha2", "nocovid"):
        assert (f"r3_ridge_{v}_pre", "2023-12") in names and (f"r3_ridge_{v}_post", "2024-01") in names
