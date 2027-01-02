"""tools/versus.py and tools/demand_band.py: fair pairs, a margin that survives daily reading, a band fixed beforehand.
Hermetic."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from tools import daily_report as dr
from tools import demand_band as db
from tools import versus as vs
from tools import web_data as wd


def days(values) -> pd.Series:
    return pd.Series(values, index=pd.date_range("2027-01-01", periods=len(values)).strftime("%Y-%m-%d"), dtype=float)


def test_a_bad_day_that_only_one_has_changes_nothing() -> None:
    ours, rival = days([300, 320, 310, 290]), days([400, 380, 420, 410])
    more = pd.concat([ours, pd.Series({"2027-01-09": 9000.0})])
    assert vs.versus(more, rival) == vs.versus(ours, rival)
    assert vs.versus(ours, rival)["days"] == 4


def test_the_skill_is_the_error_saved_against_the_named_rival() -> None:
    out = vs.versus(days([300, 300]), days([400, 400]))
    assert out["skill"] == 0.25 and out["error"] == 300 and out["rival_error"] == 400


@pytest.mark.parametrize("n", [0, 1, 2])
def test_with_too_few_days_nothing_is_said(n: int) -> None:
    out = vs.versus(days([100] * n), days([900, 950][:n]))
    assert out["margin"] is None and out["verdict"] in ("sin datos", "aún no se sabe")


def test_a_large_steady_gain_is_seen_from_both_sides() -> None:
    rng = np.random.default_rng(1)
    ours, rival = days(rng.normal(300, 40, 30)), days(rng.normal(420, 40, 30))
    assert vs.versus(ours, rival)["verdict"] == "falla menos"
    assert vs.versus(rival, ours)["verdict"] == "falla más"


@pytest.mark.parametrize("shape", ["normal", "heavy"])
def test_two_equal_forecasts_read_every_day_for_a_year_rarely_give_a_false_win(shape: str) -> None:
    rng = np.random.default_rng(7)
    runs, n = 2000, 365
    draw = rng.standard_normal if shape == "normal" else lambda size: rng.standard_t(4, size)
    x = draw((runs, n)) * 90
    false_win = np.zeros(runs, dtype=bool)
    k = np.arange(1, n + 1)
    mean, square = x.cumsum(1) / k, (x**2).cumsum(1) / k
    for i in range(1, n):  # the same formula as versus.margin, for every run at once
        m = k[i]
        c, spread = (np.sqrt(1 + m * vs.PRIOR) / vs.ALPHA) ** (2 / m), 1 + m * vs.PRIOR
        if c >= spread:
            continue
        sd = np.sqrt((square[:, i] - mean[:, i] ** 2) * m / (m - 1))
        half = sd / np.sqrt(m) * np.sqrt((m - 1) * (c - 1) / (1 - c / spread))
        false_win |= np.abs(mean[:, i]) > half
        if i in (10, 200):
            assert vs.margin(pd.Series(x[0, : i + 1])) == pytest.approx((mean[0, i] - half[0], mean[0, i] + half[0]))
    assert false_win.mean() < 0.05


def test_the_band_follows_the_local_hour_also_when_the_clock_changes() -> None:
    table = {"lo": list(range(-24, 0)), "hi": list(range(24))}
    t = pd.date_range("2027-03-28", "2027-03-29", freq="1h", tz=db.TZ, inclusive="left").tz_convert("UTC")
    b = db.band(pd.Series(1000.0, index=t), table)
    assert len(b) == 23 and b["hi"].iloc[1] == 1001 and b["hi"].iloc[2] == 1003  # there is no 02:00


def test_the_published_band_is_complete_and_says_how_it_did_on_unseen_years() -> None:
    table = db.load()
    assert len(table["lo"]) == len(table["hi"]) == 24
    assert all(lo < 0 < hi for lo, hi in zip(table["lo"], table["hi"], strict=True))
    assert table["promised"] == 0.8 and 0 < table["tests"]["hit"] < 1


def test_the_tests_of_the_band_never_use_the_year_they_score() -> None:
    t = pd.date_range("2024-01-01", "2026-01-01", freq="1h", tz=db.TZ, inclusive="left").tz_convert("UTC")
    error = pd.Series(np.random.default_rng(3).normal(0, 100, len(t)), index=t)
    error[t.tz_convert(db.TZ).year == 2025] *= 5
    assert db.walk_forward(error)["hit"] < 0.3


def test_the_band_scores_only_days_since_it_was_fixed() -> None:
    t = pd.date_range("2027-01-02", "2027-01-05", freq="1h", tz=db.TZ, inclusive="left").tz_convert("UTC")
    table = {"promised": 0.8, "from": "2027-01-03", "tests": {}, "lo": [-10] * 24, "hi": [10] * 24}
    real, fc = pd.Series(100.0, index=t), pd.Series(100.0, index=t)
    fc.iloc[24:30] = 500.0  # six hours of the 3rd outside
    out = dr.band_score(real, fc, ["2027-01-02", "2027-01-03"], table)
    assert (out["days"], out["hours"], out["hit"], out["width"]) == (1, 24, 0.75, 20)
    empty = dr.band_score(real, fc, ["2027-01-02"], table)
    assert empty["days"] == 0 and empty["hit"] is None


def test_the_peak_keeps_the_days_the_rival_wins_and_drops_incomplete_ones() -> None:
    t = pd.date_range("2027-01-02", "2027-01-04", freq="1h", tz=db.TZ, inclusive="left").tz_convert("UTC")
    real = pd.Series(100.0, index=t)
    ours, ree = real.copy(), real.copy()
    real.iloc[21], ours.iloc[20], ree.iloc[21] = 200, 150, 199
    real.iloc[30] = float("nan")
    (row,) = dr.peaks(real, ours, ree, ["2027-01-02", "2027-01-03"])
    assert row == {
        "day": "2027-01-02",
        "real": 200,
        "real_hour": "21:00",
        "ours": 150,
        "ours_hour": "20:00",
        "ree": 199,
        "ree_hour": "21:00",
    }


def test_every_product_says_its_role_and_today_is_not_compared() -> None:
    now = pd.Timestamp("2027-01-08 10:15", tz=dr.TZ)
    d = pd.DataFrame({"gridfc": 300.0, "REE D+1": 400.0, "OpenSTEF": 800.0}, index=days([0] * 8).index)
    d.iloc[-1] = 9000.0
    p = dr.Product("vispera", "Previsión", "REE D+1", d, 8, 8)
    (row,) = json.loads(json.dumps(dr.summary([p], {}, now, 7), allow_nan=False))["products"]
    assert row["role"] == "oficial" and set(dr.ROLES) == {"vispera", "medianoche", "rich", "r3"}
    assert [v["rival"] for v in row["versus"]] == ["REE D+1", "OpenSTEF"]
    assert row["versus"][0]["days"] == 7 and row["versus"][0]["skill"] == 0.25


def test_the_page_data_repeats_the_issued_files(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(wd.day_ahead, "LIVE", tmp_path / "m")
    monkeypatch.setattr(wd.sm.live, "OUT", tmp_path / "n")
    t = pd.date_range("2027-02-01", periods=24, freq="1h", tz=dr.TZ).tz_convert("UTC")
    for folder, column, base in (("m", "gridfc_mw", 20000), ("n", "mid_mw", 21000)):
        (tmp_path / folder).mkdir()
        f = pd.DataFrame({"time_utc": t, column: [base + i for i in range(24)]})
        f.to_csv(tmp_path / folder / "2027-02-01.csv", index=False)
    none = pd.Series(dtype=float)
    rows = wd.day_rows(pd.Timestamp("2027-02-01", tz=dr.TZ), none, none, none, none)["hours"]
    assert [r["morning"] for r in rows] == [20000 + i for i in range(24)]
    assert [r["midnight"] for r in rows] == [21000 + i for i in range(24)]
    table = db.load()
    assert rows[5]["lo"] == 20005 + table["lo"][5] and rows[5]["hi"] == 20005 + table["hi"][5]
    early = wd.day_rows(pd.Timestamp("2027-01-02", tz=dr.TZ), none, none, none, none)["hours"]
    assert "lo" not in early[0]
