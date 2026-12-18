"""Hermetic tests for omie.data parsing/conversions and omie.dataset vintage integrity."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from omie import data as od
from omie import dataset as ds


def _omie_text(day: dt.date, values: list[float]) -> str:
    lines = ["MARGINALPDBC;"]
    for p, v in enumerate(values, start=1):
        lines.append(f"{day.year};{day.month:02d};{day.day:02d};{p};{v};{v};")
    lines.append("*")
    return "\n".join(lines)


def _local_hours(day: dt.date) -> pd.DatetimeIndex:
    start = pd.Timestamp(day, tz=od.TZ)
    end = pd.Timestamp(day + dt.timedelta(days=1), tz=od.TZ)
    return pd.date_range(start, end, freq="1h", inclusive="left")


def test_parse_hourly_and_dst_periods():
    normal = dt.date(2024, 6, 1)
    vals = [10.0 + i for i in range(24)]
    s = od.parse_omie_day(_omie_text(normal, vals), normal)
    assert len(s) == 24
    assert s.index[0] == pd.Timestamp("2024-05-31 22:00", tz="UTC")
    assert s.index[-1] == pd.Timestamp("2024-06-01 21:00", tz="UTC")
    assert s.iloc[0] == 10.0 and s.iloc[-1] == 33.0

    spring = dt.date(2024, 3, 31)
    assert od.expected_periods(spring) == 23
    s = od.parse_omie_day(_omie_text(spring, [1.0] * 23), spring)
    assert len(s) == 23
    assert (s.index.tz_convert(od.TZ).hour == 2).sum() == 0

    fall = dt.date(2024, 10, 27)
    assert od.expected_periods(fall) == 25
    s = od.parse_omie_day(_omie_text(fall, [float(i) for i in range(1, 26)]), fall)
    assert len(s) == 25
    assert (s.index.tz_convert(od.TZ).hour == 2).sum() == 2

    with pytest.raises(ValueError):
        od.parse_omie_day(_omie_text(normal, [1.0] * 23), normal)


def test_parse_quarter_hour_and_dst():
    day = dt.date(2025, 10, 1)
    assert od.expected_periods(day) == 96
    vals = [float(i) for i in range(1, 97)]
    s = od.parse_omie_day(_omie_text(day, vals), day)
    assert len(s) == 24
    assert s.iloc[0] == pytest.approx(sum(vals[:4]) / 4)
    assert s.iloc[1] == pytest.approx(sum(vals[4:8]) / 4)

    fall = dt.date(2025, 10, 26)
    assert od.expected_periods(fall) == 100
    s = od.parse_omie_day(_omie_text(fall, [5.0] * 100), fall)
    assert len(s) == 25
    assert s.iloc[-1] == 5.0

    spring = dt.date(2026, 3, 29)
    assert od.expected_periods(spring) == 92
    s = od.parse_omie_day(_omie_text(spring, [7.0] * 92), spring)
    assert len(s) == 23


def test_to_days_to_hours_dst():
    spring = dt.date(2024, 3, 31)
    idx = _local_hours(spring).tz_convert("UTC")
    vals = pd.Series(idx.tz_convert(od.TZ).hour.astype(float), index=idx)
    day = ds.to_days(vals)
    assert list(day.columns) == list(range(24))
    assert day.loc[pd.Timestamp(spring), 2] == pytest.approx(2.0)
    back = ds.to_hours(day.loc[[pd.Timestamp(spring)]])
    assert len(back) == 23
    assert 2 not in back.index.tz_convert(od.TZ).hour
    assert (back.index.tz_convert(od.TZ).hour == 3).any()

    fall = dt.date(2024, 10, 27)
    idx_f = _local_hours(fall).tz_convert("UTC")
    loc = idx_f.tz_convert(od.TZ)
    second_repeat = loc.tz_localize(None).duplicated(keep="first")
    vals_f = pd.Series(
        np.where(loc.hour == 2, np.where(second_repeat, 102.0, 2.0), loc.hour.astype(float)), index=idx_f
    )
    day_f = ds.to_days(vals_f)
    assert day_f.loc[pd.Timestamp(fall), 2] == pytest.approx(52.0)
    back_f = ds.to_hours(day_f.loc[[pd.Timestamp(fall)]])
    assert len(back_f) == 25
    assert (back_f[back_f.index.tz_convert(od.TZ).hour == 2] == 52.0).all()

    normal = dt.date(2024, 6, 1)
    idx_n = _local_hours(normal).tz_convert("UTC")
    vals_n = pd.Series(np.arange(24, dtype=float), index=idx_n)
    day_n = ds.to_days(vals_n)
    assert day_n.loc[pd.Timestamp(normal)].to_list() == list(np.arange(24, dtype=float))
    roundtrip = ds.to_hours(day_n)
    joined = pd.concat([vals_n.rename("a"), roundtrip.rename("b")], axis=1).dropna()
    assert len(joined) == 24
    assert np.allclose(joined["a"], joined["b"])


def test_iso_week_labels():
    assert od.omip_week_label(dt.date(2022, 1, 3)) == "FTB Wk01-22"
    assert od.omip_week_label(dt.date(2025, 12, 29)) == "FTB Wk01-26"
    assert od.omip_week_label(dt.date(2026, 12, 28)) == "FTB Wk53-26"
    assert od.omip_week_label(dt.date(2027, 1, 4)) == "FTB Wk01-27"


def test_parse_omip_by_header():
    header = [
        "Contract name",
        "",
        "Best bid (€/MWh)",
        "Best Ask (€/MWh)",
        "Volume (MWh)",
        "",
        "Price (€/MWh)",
        "Time",
        "Volume (MWh)",
        "",
        "Open Interest",
        "Nr of Contracts",
        "OTC volume (MWh)",
        "",
        "D (€/MWh)",
        "D-1 (€/MWh)",
    ]
    row_wk53 = [
        "ISIN Code: PTXNominal Fixo MWH: 168Tracking last day: 2026-12-25FTB Wk53-26",
        "",
        "n.a.",
        "n.a.",
        "7",
        "",
        "n.a.",
        "n.a.",
        "n.a.",
        "",
        "1",
        "0",
        "0",
        "",
        "123.45",
        "120.00",
    ]
    row_wk01 = list(row_wk53)
    row_wk01[0] = "FTB Wk01-27"
    row_wk01[4] = "0"
    row_wk01[14] = "88.5"

    def cells(row):
        return "".join(f"<td>{c}</td>" for c in row)

    html = (
        "<html><body><h2>SPEL Base Futures - Week</h2><table><thead><tr>"
        + "".join(f"<th>{c}</th>" for c in header)
        + "</tr></thead><tbody>"
        + f"<tr>{cells(row_wk53)}</tr><tr>{cells(row_wk01)}</tr>"
        + f"<tr>{cells(['FTB D Sa02Jan-27'] + ['0'] * 15)}</tr>"
        + "</tbody></table></body></html>"
    )
    got = od.parse_omip_html(html, "FTB Wk53-26")
    assert got == {"settle": 123.45, "volume": 7.0, "label": "FTB Wk53-26"}
    got2 = od.parse_omip_html(html, "FTB Wk01-27")
    assert got2["settle"] == pytest.approx(88.5)
    assert got2["volume"] == 0.0
    assert od.parse_omip_html(html, "FTB Wk02-27") is None

    # columns reordered: must still find D and Volume by header text
    html2 = (
        "<html><body><table><tr><td>Contract name</td><td>D (€/MWh)</td>"
        "<td>Volume (MWh)</td><td>D-1 (€/MWh)</td></tr>"
        "<tr><td>FTB Wk01-27</td><td>55.5</td><td>12</td><td>50</td></tr>"
        "</table></body></html>"
    )
    assert od.parse_omip_html(html2, "FTB Wk01-27")["settle"] == 55.5


def _synthetic_tables():
    local_start = pd.Timestamp("2024-03-15", tz=od.TZ)
    local_end = pd.Timestamp("2024-05-26", tz=od.TZ)
    utc = pd.date_range(local_start.tz_convert("UTC"), local_end.tz_convert("UTC"), freq="1h", inclusive="left")
    rng = np.random.default_rng(7)
    price = pd.Series(
        np.round(50 + 20 * np.sin(np.arange(len(utc)) / 24 * 2 * np.pi) + rng.normal(0, 2, len(utc)), 4),
        index=utc,
        name="price",
    )
    price.index.name = "time"

    n = len(utc)
    cols = {}
    for var in od.WEATHER_VARS:
        for agg in od.AGGS_BY_VAR[var]:
            base = rng.normal(0, 1, n)
            for lead in range(1, 7):
                cols[od.prev_col(var, agg, lead)] = base + 0.01 * lead + np.arange(n) * 1e-6
            cols[od.hist_col(var, agg)] = base - 7.0  # must be ignored for post-archive targets
    wx = pd.DataFrame(cols, index=utc)
    wx.index.name = "time"

    mondays = pd.date_range("2024-03-04", "2024-05-20", freq="W-MON")
    omip = pd.DataFrame(
        {
            "settle": np.linspace(40.0, 80.0, len(mondays)),
            "session": mondays - pd.Timedelta(days=3),
            "volume": np.where(np.arange(len(mondays)) % 5 == 0, 10.0, 0.0),
        },
        index=mondays,
    )
    omip.index.name = "monday"
    return price, wx, omip


def _issue_utc(origin: pd.Timestamp) -> pd.Timestamp:
    return (pd.Timestamp(origin).normalize().tz_localize(od.TZ) + pd.Timedelta(hours=9, minutes=30)).tz_convert("UTC")


def _corrupt_unavailable(prices, weather, omip, origin: pd.Timestamp, leads):
    issue = _issue_utc(origin)
    cutoff = issue - pd.Timedelta(hours=8)
    origin_day = pd.Timestamp(origin).normalize()
    next_local_midnight = (origin_day + pd.Timedelta(days=1)).tz_localize(od.TZ).tz_convert("UTC")

    cp = prices.copy()
    cp.loc[cp.index >= next_local_midnight] = 99999.0

    cw = weather.copy()
    for col in cw.columns:
        if col.startswith("prev__"):
            parts = col.split("__")
            lead = int(parts[3].replace("lead", ""))
            valid = cw.index
            run_start = valid - pd.Timedelta(days=lead + 1)
            mask = run_start > cutoff
            cw.loc[mask, col] = 88888.0
        elif col.startswith("hist__"):
            cw[col] = 77777.0

    co = omip.copy()
    bad = co["session"] >= origin_day
    co.loc[bad, "settle"] = 66666.0
    co.loc[bad, "volume"] = 99999.0
    return cp, cw, co


def _vintage_check(builder, prices, weather, omip, origins, leads):
    for origin in origins:
        base = builder(prices, weather, omip, origin, leads)
        cp, cw, co = _corrupt_unavailable(prices, weather, omip, origin, leads)
        corrupted = builder(cp, cw, co, origin, leads)
        pd.testing.assert_frame_equal(base, corrupted)


def test_vintage_build_unchanged_when_unavailable_replaced():
    prices, weather, omip = _synthetic_tables()
    origins = [pd.Timestamp("2024-04-07"), pd.Timestamp("2024-04-14")]
    leads = list(range(1, 8))

    def builder(p, w, o, origin, ls):
        return ds.build([origin], ls, prices=p, weather=w, omip=o)

    _vintage_check(builder, prices, weather, omip, origins, leads)
    frame = builder(prices, weather, omip, origins[0], leads)
    assert len(frame) == 7 * 24
    assert frame["price_vec_d0_h00"].notna().any()
    assert frame["wx_temperature_2m_es"].notna().all()
    assert (frame.loc[frame["lead"] == 7, "wx_persisted"] == 1).all()
    assert (frame.loc[frame["lead"] <= 6, "wx_persisted"] == 0).all()
    assert frame["omip_settle"].notna().all()
    assert frame["is_holiday"].isin([0.0, 1.0]).all()


def test_vintage_check_catches_planted_leak():
    prices, weather, omip = _synthetic_tables()
    origin = pd.Timestamp("2024-04-07")
    leads = [1, 2, 3]

    def leaky_builder(p, w, o, orig, ls):
        frame = ds.build([orig], ls, prices=p, weather=w, omip=o)
        target_day = (pd.Timestamp(orig) + pd.Timedelta(days=1)).tz_localize(od.TZ)
        # deliberate leak: the target-day price, which is unavailable at the Sunday issue
        future_price = p[
            (p.index >= target_day.tz_convert("UTC"))
            & (p.index < (target_day + pd.Timedelta(days=1)).tz_convert("UTC"))
        ]
        frame["leak"] = float(future_price.iloc[0]) if len(future_price) else np.nan
        return frame

    with pytest.raises(AssertionError):
        _vintage_check(leaky_builder, prices, weather, omip, [origin], leads)


def test_weather_short_lead_flag_before_archive():
    # target before wind/solar/cloud archive -> historical short-lead flag; 2024-04 target -> zero
    prices, weather, omip = _synthetic_tables()
    # add historical weather dates far before archive only; synthetic weather starts 2024-03, so shift target to 2023
    price_hist = prices.copy()
    price_hist.index = price_hist.index - pd.Timedelta(days=400)
    wx_hist = weather.copy()
    wx_hist.index = wx_hist.index - pd.Timedelta(days=400)
    omip_hist = omip.copy()
    omip_hist.index = omip_hist.index - pd.Timedelta(days=400)
    omip_hist["session"] = omip_hist["session"] - pd.Timedelta(days=400)
    origin = pd.Timestamp("2023-02-12")
    frame = ds.build([origin], [1, 2], prices=price_hist, weather=wx_hist, omip=omip_hist)
    # temp is archived from 2021-03-30 but wind/solar/cloud start 2024-01-26 -> short lead needed
    assert (frame["wx_short_lead"] == 1).all()
    frame2 = ds.build([pd.Timestamp("2024-04-07")], [1, 2], prices=prices, weather=weather, omip=omip)
    assert (frame2["wx_short_lead"] == 0).all()


def test_omip_target_week_rule_for_training_rows():
    prices, weather, omip = _synthetic_tables()
    wednesday = pd.Timestamp("2024-04-10")  # lead 5 targets next Monday, whose session is Friday 2024-04-12
    strict = ds.build([wednesday], [5], prices=prices, weather=weather, omip=omip)
    train = ds.build([wednesday], [5], prices=prices, weather=weather, omip=omip, omip_rule="target_week")
    assert strict["omip_settle"].isna().all()
    assert (train["omip_settle"] == omip.loc[pd.Timestamp("2024-04-15"), "settle"]).all()
    sunday = pd.Timestamp("2024-04-14")
    a = ds.build([sunday], range(1, 8), prices=prices, weather=weather, omip=omip)
    b = ds.build([sunday], range(1, 8), prices=prices, weather=weather, omip=omip, omip_rule="target_week")
    pd.testing.assert_frame_equal(a, b)  # identical at a real Sunday issue
