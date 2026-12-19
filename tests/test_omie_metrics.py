"""Hermetic tests for omie.metrics and omie.bands (synthetic data, no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from omie.bands import _quantile, aci_bands, band_report
from omie.metrics import (
    TZ,
    align,
    capture_metrics,
    goal,
    mae_metrics,
    omip_metrics,
    probs_from_error_weeks,
    probs_from_forecast_history,
    probs_from_paths,
    relative_economic_value,
    report,
    weekly_dm,
    weekly_dm_metrics,
)


def _local_hours(start: str, end: str) -> pd.DatetimeIndex:
    idx = pd.date_range(start, end, freq="h", tz=TZ)
    return idx.tz_convert("UTC")


def _make_forecast(origins, prices: pd.Series, fn, model_name: str | None = None) -> pd.DataFrame:
    rows = []
    local_days = pd.DatetimeIndex(prices.index.tz_convert(TZ).date)
    by_day = pd.Series(prices.index, index=range(len(prices.index))).groupby(local_days).apply(list)
    date_map = {pd.Timestamp(k).date(): v for k, v in by_day.items()}
    for o in origins:
        o = pd.Timestamp(o)
        for k in range(1, 8):
            d = (o + pd.Timedelta(days=k)).normalize()
            times = pd.DatetimeIndex(date_map.get(d.date(), []))
            if len(times) == 0:
                continue
            y = (
                fn(pd.DatetimeIndex(times), k, d, prices.reindex(times).to_numpy())
                if fn
                else prices.reindex(times).to_numpy()
            )
            rows.append(
                pd.DataFrame(
                    {
                        "origin": o.date(),
                        "time": times,
                        "lead": k,
                        "yhat": np.asarray(y, dtype=float),
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def _sundays(first="2025-01-05", n=20) -> list[pd.Timestamp]:
    return [pd.Timestamp(first) + pd.Timedelta(days=7 * i) for i in range(n)]


def _prices(start="2024-11-01", end="2025-12-31", seed=0) -> pd.Series:
    idx = _local_hours(start, end)
    rng = np.random.default_rng(seed)
    local = idx.tz_convert(TZ)
    vals = 80 + 20 * np.sin(2 * np.pi * (local.hour.to_numpy() + 6) / 24) + 5 * local.day_of_week.to_numpy()
    vals = vals + rng.normal(0, 3, len(idx))
    return pd.Series(vals, index=idx)


def test_mae_hand_computed_and_naive_rmae_exactly_one():
    # A small two-week window with known actual and forecasts.
    idx = _local_hours(
        "2025-01-06",
        "2025-01-19",
    )
    actual = pd.Series(np.arange(len(idx), dtype=float), index=idx)
    prices = actual.copy()
    # Extend backwards 7 days so the naive forecast exists.
    prior = pd.date_range(idx[0] - pd.Timedelta(days=7), idx[0] - pd.Timedelta(hours=1), freq="h", tz="UTC")
    prices = pd.concat([pd.Series(np.zeros(len(prior)), index=prior), actual])
    origins = [pd.Timestamp("2025-01-05"), pd.Timestamp("2025-01-12")]
    fc = _make_forecast(origins, prices, lambda t, k, d, a: a + 1.0)
    res = mae_metrics({"m": fc}, prices)
    assert res["coverage"]["n_weeks"] == 2
    m = res["overall"]["models"]["m"]
    assert m["mae"] == pytest.approx(1.0)
    naive_mae = res["overall"]["naive_mae"]
    assert naive_mae > 0
    # Copy-last-week model has rMAE exactly 1.
    fc_naive = _make_forecast(origins, prices, lambda t, k, d, a: prices.reindex(t - pd.Timedelta(days=7)).to_numpy())
    res_naive = mae_metrics({"naive": fc_naive}, prices)
    assert res_naive["overall"]["models"]["naive"]["rmae"] == 1.0
    # By lead and quarter tables are present and consistent with hours.
    assert set(res["by_lead"]) == set(range(1, 8))
    assert sum(v["n_hours"] for v in res["by_lead"].values()) == res["coverage"]["n_hours"]
    assert sum(v["n_hours"] for v in res["by_quarter"].values()) == res["coverage"]["n_hours"]


def test_weekly_dm_symmetric_and_hand_values():
    idx = pd.date_range("2025-01-05", periods=12, freq="7D")
    a = pd.Series(np.linspace(1, 2, 12), index=idx)
    b = pd.Series(np.full(12, 1.5), index=idx)
    r1 = weekly_dm(a, b, lag=2)
    r2 = weekly_dm(b, a, lag=2)
    assert r1["dm"] == pytest.approx(-r2["dm"])
    assert r1["p"] == pytest.approx(r2["p"])
    assert r1["mean_diff"] == pytest.approx(-r1["mean_diff"])  # zeros
    # Constant loss differential with nonzero mean.
    a2 = pd.Series(np.full(12, 2.0), index=idx)
    c = weekly_dm(a2, b, lag=2)
    assert c["mean_diff"] == pytest.approx(0.5)
    assert c["n_weeks"] == 12


def test_capture_perfect_is_one_and_paired_with_baselines():
    prices = _prices("2024-11-01", "2025-09-30", seed=1)
    origins = _sundays("2025-01-05", 20)
    perfect = _make_forecast(origins, prices, lambda t, k, d, a: a)
    naive = _make_forecast(origins, prices, lambda t, k, d, a: prices.reindex(t - pd.Timedelta(days=7)).to_numpy())
    res = capture_metrics({"perfect": perfect, "naive": naive}, prices, n_boot=200, seed=0)
    for label in ("mon_fri", "mon_sun"):
        assert res[label]["perfect"]["capture"] == pytest.approx(1.0)
        assert res[label]["perfect"]["lo"] <= 1.0 + 1e-9
        assert res[label]["naive"]["capture"] <= 1.0 + 1e-9
        # Fixed weekday baseline appears after the 12-week warm-up.
        assert res[label]["naive"]["baselines"]["best_fixed_weekday"]["n_weeks"] == 8
    assert "always_sunday" in res["mon_sun"]["perfect"]["baselines"]


def test_rev_hand_computed_and_perfect_is_one():
    # Four full weeks; day means chosen so that Monday is 20 % below the Mon-Fri mean in weeks 2 and 4.
    start = pd.Timestamp("2025-01-06")
    rows = []
    for w in range(4):
        for d in range(7):
            date = start + pd.Timedelta(days=7 * w + d)
            mean = 80.0 if (d == 0 and w in (1, 3)) else 100.0
            rows.append(
                pd.DataFrame(
                    {"time": pd.date_range(date, periods=24, freq="h", tz=TZ).tz_convert("UTC"), "price": mean}
                )
            )
    px = pd.concat(rows).set_index("time")["price"]
    px.index.name = "time"
    # Include the previous week's prices so naive/events weeks align; the first week has climate nan.
    event_days = [start + pd.Timedelta(days=7 * w) for w in (1, 3)]
    all_days = [start + pd.Timedelta(days=i) for i in range(28)]
    probs = pd.Series([1.0 if d in event_days else 0.0 for d in all_days], index=all_days)
    r = relative_economic_value(probs, px, cl=np.array([0.2, 0.5, 0.8]), n_boot=100, seed=0)
    assert r["n_days"] == 15  # Monday-Friday only; first of the 4 weeks has no earlier-week climate rate
    # A perfect deterministic forecast reproduces the perfect expense everywhere it is defined.
    finite = np.isfinite(r["V"])
    assert np.allclose(r["V"][finite], 1.0)
    assert r["positive_range"] == (0.2, 0.8)
    assert 0.0 <= r["brier"] <= 1.0
    assert int(r["reliability"]["n"].sum()) == 20  # Monday-Friday days


def test_omip_raw_corrected_and_premium_timing():
    # 30 weeks of constant 100 prices; OMIP settles at 110 all along, volume positive in some weeks.
    start = pd.Timestamp("2024-11-04")
    weeks = [start + pd.Timedelta(days=7 * i) for i in range(30)]
    idx = pd.date_range(start, start + pd.Timedelta(days=7 * 30), freq="h", tz="UTC", inclusive="left")
    prices = pd.Series(100.0, index=idx)
    om = pd.DataFrame(
        {
            "settle": [110.0] * len(weeks),
            "session": [w - pd.Timedelta(days=2) for w in weeks],
            "volume": [1.0 if i % 2 else 0.0 for i in range(len(weeks))],
        },
        index=pd.DatetimeIndex(weeks, name="week"),
    )
    origins = [pd.Timestamp("2025-05-04"), pd.Timestamp("2025-05-11")]
    fc = _make_forecast(origins, prices, lambda t, k, d, a: np.full(len(t), 102.0))
    res = omip_metrics({"m": fc}, prices, om, n_boot=100, seed=0)
    raw = res["raw"]["m"]
    corr = res["corrected"]["m"]
    assert raw["n_weeks"] == 2
    assert raw["mae"] == pytest.approx(2.0)
    assert raw["omip_mae"] == pytest.approx(10.0)
    assert raw["beats_raw"] is True
    # Ex-post premium is +10, so corrected futures settle at 100 and have zero error on constant prices.
    assert corr["mae"] == pytest.approx(2.0)
    assert corr["omip_mae"] == pytest.approx(0.0)
    assert corr["n_weeks"] == 2
    assert corr["beats_corrected"] is False and corr["beats_both"] is False
    assert np.allclose(res["corrected"]["m"]["omip_premium_corrected"].to_numpy(), 100.0)
    assert res["n_weeks_volume_pos"] == 1


def test_rev_probability_helpers_and_simulated_paths():
    # Uniform week: every day equal -> no day is 15 % below the week mean -> probabilities 0.
    idx = pd.date_range("2025-01-06", periods=7 * 24, freq="h", tz=TZ).tz_convert("UTC")
    paths = pd.DataFrame({"s0": np.full(len(idx), 100.0), "s1": np.full(len(idx), 100.0)}, index=idx)
    p = probs_from_paths(paths)
    assert (p == 0.0).all()
    # A simulated path with Monday 20 % cheap triggers the event on Monday in half the paths.
    paths2 = paths.copy()
    mon = pd.DatetimeIndex(paths2.index.tz_convert(TZ)).normalize() == pd.Timestamp("2025-01-06", tz=TZ)
    paths2.loc[mon, "s1"] = 80.0
    p2 = probs_from_paths(paths2)
    assert p2.loc[pd.Timestamp("2025-01-06")] == pytest.approx(0.5)
    assert p2.loc[pd.Timestamp("2025-01-07")] == pytest.approx(0.0)
    # Whole earlier weeks of errors only: an error week on/after the target is ignored, an earlier zero week works.
    errors = pd.DataFrame({"e": np.zeros(len(idx))}, index=idx)
    fc = pd.Series(np.full(len(idx), 100.0), index=idx)
    assert probs_from_error_weeks(fc, errors, target_week="2025-01-06").isna().all()
    prev_idx = pd.date_range("2024-12-30", periods=7 * 24, freq="h", tz=TZ).tz_convert("UTC")
    prev = pd.DataFrame({"e": np.zeros(len(prev_idx))}, index=prev_idx)
    pe = probs_from_error_weeks(fc, prev, target_week="2025-01-06")
    assert (pe == 0.0).all()


def test_bands_coverage_variance_jump_and_causality():
    rng = np.random.default_rng(42)
    idx = _local_hours("2024-11-01", "2026-06-30")
    local = idx.tz_convert(TZ)
    trend = 100 + 0.01 * np.arange(len(idx)) + 5 * np.sin(2 * np.pi * local.hour.to_numpy() / 24)
    prices = pd.Series(trend + rng.normal(0, 3.0, len(idx)), index=idx)
    origins = _sundays("2025-01-05", 70)
    fc = _make_forecast(origins, prices, lambda t, k, d, a: trend[prices.index.get_indexer(t)])
    # Inject a large variance jump halfway through.
    mid_origin = origins[35]
    mask = fc["origin"].map(pd.Timestamp) >= mid_origin
    fc_jump = fc.copy()
    fc_jump.loc[mask, "yhat"] = fc_jump.loc[mask, "yhat"] + rng.normal(0, 12.0, int(mask.sum()))
    rep = band_report(fc_jump, prices, span=3.0, gamma=0.05)
    assert 0.68 <= rep["coverage"] <= 0.90
    assert set(rep["by_lead"]) == set(range(1, 8))
    assert sum(v["n_hours"] for v in rep["by_lead"].values()) == len(rep["frame"])
    assert rep["mean_width"] > 0
    # Bands for an earlier origin do not change when future forecasts are modified.
    early = origins[:20]
    fc_early = fc[fc["origin"].isin([o.date() for o in early])].copy()
    b1 = aci_bands(fc_early, prices)
    fc_mod = fc.copy()
    fc_mod.loc[fc_mod["origin"].map(pd.Timestamp) >= origins[10], "yhat"] += 999.0
    fc_mod_early = fc_mod[fc_mod["origin"].isin([o.date() for o in early])].copy()
    b2 = aci_bands(fc_mod_early, prices)
    b1c = b1[b1["origin"].map(pd.Timestamp) < origins[8]].reset_index(drop=True)
    b2c = b2[b2["origin"].map(pd.Timestamp) < origins[8]].reset_index(drop=True)
    pd.testing.assert_frame_equal(b1c[["lo", "hi", "scale", "q"]], b2c[["lo", "hi", "scale", "q"]])


def test_dst_weeks_and_hand_report_goal():
    prices = _prices("2024-11-01", "2025-11-30", seed=3)
    # Origins covering the spring and autumn DST transitions.
    origins = [
        pd.Timestamp(x) for x in ("2025-03-23", "2025-03-30", "2025-04-06", "2025-10-19", "2025-10-26", "2025-11-02")
    ]
    fc = _make_forecast(origins, prices, lambda t, k, d, a: a + 2.0)
    df = align({"m": fc}, prices)
    assert df["origin"].nunique() == 6
    # 23-hour and 25-hour local days are present.
    counts = df.groupby(pd.DatetimeIndex(df["time"].dt.tz_convert(TZ).dt.date)).size()
    assert 23 in set(counts) and 25 in set(counts)
    rep = report({"m": fc}, prices, None)
    assert "MAE" in rep["markdown"] and "capture" in rep["markdown"].lower()
    g = goal({"lear": fc, "dnn": fc, "ours": fc}, prices, None, candidate="ours")
    assert g["candidate"] == "ours"
    assert g["conditions"]["capture_mon_fri"]["threshold"] == 0.40
    assert g["conditions"]["mae_vs_better_of_lear_dnn"]["threshold"] == pytest.approx(
        0.9 * mae_metrics({"x": fc}, prices)["overall"]["models"]["x"]["mae"]
    )


def test_corrected_fixed_climate_future_invariance():
    prices = _prices("2024-10-01", "2025-12-31", seed=5)
    origins = _sundays("2025-01-05", 24)
    fc = _make_forecast(origins, prices, lambda t, k, d, a: a + 1.0)
    # Modify future weeks from week 18 onward.
    cut = origins[18]
    fc2 = fc.copy()
    fmask = fc2["origin"].map(pd.Timestamp) >= cut
    fc2.loc[fmask, "yhat"] += 50.0
    # 1. Fixed-weekday baseline selects using earlier weeks only: same choice on early weeks.
    c1 = capture_metrics({"m": fc}, prices, n_boot=50, seed=0)["mon_fri"]["m"]
    c2 = capture_metrics({"m": fc2}, prices, n_boot=50, seed=0)["mon_fri"]["m"]
    w1 = c1["baselines"]["best_fixed_weekday"]
    w2 = c2["baselines"]["best_fixed_weekday"]
    assert w1["capture"] == pytest.approx(w2["capture"])
    # 2. Bands earlier weeks unchanged.
    b1 = aci_bands(fc, prices)
    b2 = aci_bands(fc2, prices)
    m = pd.to_datetime(b1["origin"]) < cut
    assert np.allclose(b1.loc[m, "lo"], b2.loc[m, "lo"])
    # 3. Climate rate and REV per-week q on early weeks unchanged.
    all_days = pd.DatetimeIndex(sorted(set(pd.DatetimeIndex(prices.index.tz_convert(TZ).date))))
    p1 = pd.Series(0.1, index=all_days)
    p2 = p1.copy()
    p2[p2.index >= cut] = 0.9
    r1 = relative_economic_value(p1, prices, cl=np.array([0.3]), n_boot=30, seed=0)
    r2 = relative_economic_value(p2, prices, cl=np.array([0.3]), n_boot=30, seed=0)
    early = r1["daily"]["week"] < cut
    assert np.allclose(r1["daily"].loc[early, "q"], r2["daily"].loc[early, "q"], equal_nan=True)
    # 4. Model-history probabilities for early weeks unchanged.
    h1 = probs_from_forecast_history(fc, prices)
    h2 = probs_from_forecast_history(fc2, prices)
    mh = h1.index < cut
    assert np.allclose(h1[mh], h2[mh], equal_nan=True)
    # 5. OMIP corrected weekly futures for early weeks unchanged when future settlements are modified.
    start = pd.Timestamp("2024-07-01")
    weeks = [start + pd.Timedelta(days=7 * i) for i in range(70)]
    om = pd.DataFrame(
        {"settle": [110.0] * 70, "session": [w - pd.Timedelta(days=2) for w in weeks], "volume": [1.0] * 70},
        index=pd.DatetimeIndex(weeks, name="week"),
    )
    om2 = om.copy()
    om2.loc[om2.index >= cut, "settle"] = 500.0
    o1 = omip_metrics({"m": fc}, prices, om, n_boot=20, seed=0)["corrected"]["m"]["weekly"]
    o2 = omip_metrics({"m": fc}, prices, om2, n_boot=20, seed=0)["corrected"]["m"]["weekly"]
    early_o = o1.index < cut
    assert np.allclose(o1.loc[early_o, "omip"], o2.loc[early_o, "omip"])


def test_quantile_alpha_outside_unit_interval():
    assert _quantile([1.0, 2.0, 3.0], -0.1) == 3.0
    assert _quantile([1.0, 2.0, 3.0], 1.1) == 0.0
    assert _quantile([1.0, 2.0, 3.0], 0.2) == pytest.approx(2.6)


def test_history_probabilities_use_errors_not_price_levels():
    """A perfect past gives zero error scenarios, so the probability is exactly the forecast event."""
    prices = _prices("2024-11-01", "2025-06-30", seed=7)
    fc = _make_forecast(_sundays(n=6), prices, None)
    days = pd.DatetimeIndex(pd.to_datetime(fc["time"], utc=True).dt.tz_convert(TZ).dt.date)
    fc.loc[(fc["origin"] == _sundays(n=6)[-1].date()) & (days.day_of_week == 2), "yhat"] *= 0.5
    last = probs_from_forecast_history(fc, prices).iloc[-7:]
    assert last.tolist() == [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]


def test_quarters_keep_their_year():
    prices = _prices("2024-11-01", "2026-03-31", seed=8)
    fc = _make_forecast([pd.Timestamp("2025-01-12"), pd.Timestamp("2026-01-11")], prices, None)
    assert set(mae_metrics({"m": fc}, prices)["by_quarter"]) == {"2025Q1", "2026Q1"}
    rep = band_report(fc, prices, eval_from="2026-01-01")
    assert set(rep["by_quarter"]) == {"2026Q1"}


def test_weekly_dm_metrics_uses_real_errors():
    prices = _prices("2024-11-01", "2025-06-30", seed=5)
    origins = _sundays(n=12)
    good = _make_forecast(origins, prices, lambda t, k, d, a: a + 1.0)
    bad = _make_forecast(origins, prices, lambda t, k, d, a: a + 5.0 + (t.hour % 3))
    res = weekly_dm_metrics({"good": good, "bad": bad}, prices, n_boot=50)
    pair = res["pairs"]["good vs bad"]
    assert np.isfinite(pair["p"]) and pair["p"] < 0.05
    assert res["weekly_mae"]["good"].notna().all()
    assert pair["mae_diff"] < 0
