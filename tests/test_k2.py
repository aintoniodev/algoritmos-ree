"""The calendar columns of PREREG-6 (gridfc.k2) and the two members that read them.

Hermetic, except the `data` tests: those corrupt everything dated D-1 or later in the real designs and require day
D's forecast to stay bit-identical in the Kalman ridge and in the three ridges of the bag."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from gridfc import k2, kalman, live, regridge, stack
from gridfc.data import TZ
from test_kalman import _corrupt, _design, _on

DAYS_PRE = ("2021-06-15", "2022-01-10", "2023-05-15")
DAYS_POST = ("2024-08-20", "2025-01-08", "2025-12-28", "2026-09-23")


def _day(day):
    a = pd.Timestamp(day, tz=TZ)
    return pd.date_range(a, a + pd.Timedelta(days=1), freq="1h", inclusive="left").tz_convert("UTC")


def _value(day, column):
    v = k2.columns(_day(day))[column]
    assert v.nunique() == 1, "a daily column is constant over the local day"
    return float(v.iloc[0])


# ------------------------------------------------------------------ return from leave
@pytest.mark.parametrize(
    ("column", "first", "last"),
    [
        ("ret_xmas", "2027-01-08", "2027-01-14"),
        ("ret_easter", "2027-03-30", "2027-04-05"),  # Easter Monday is 2027-03-29
        ("ret_sep", "2027-09-01", "2027-09-07"),
    ],
)
def test_return_from_leave_is_the_week_after_the_leave_period(column, first, last):
    days = pd.date_range(pd.Timestamp(first) - pd.Timedelta(days=3), pd.Timestamp(last) + pd.Timedelta(days=3))
    got = [_value(d, column) for d in days]
    assert got == [0.0] * 3 + [1.0] * 7 + [0.0] * 3


def test_ret_hol7_marks_the_working_day_a_week_after_a_holiday():
    assert _value("2027-01-08", "ret_hol7") == 1.0  # Friday; 1 January was a national holiday
    assert _value("2027-01-15", "ret_hol7") == 0.0
    assert _value("2027-08-22", "ret_hol7") == 0.0  # Sunday, one week after 15 August


# ------------------------------------------------------------------ daylight
def test_daylight_shares_follow_the_sun():
    winter, summer = (
        k2.columns(_day(d))[["dark_sun", "twilight"]].to_numpy(float) for d in ("2027-01-08", "2027-06-21")
    )
    for v in (winter, summer):
        assert (v >= 0).all() and (v <= 1 + 1e-6).all()
        assert (v[:, 1] <= v[:, 0] + 1e-6).all()  # twilight is a part of the time after sunset
        assert v[0, 0] == pytest.approx(1) and v[13, 0] == 0
    assert winter[19, 0] == pytest.approx(1) and summer[19, 0] == 0


# ------------------------------------------------------------------ municipal holidays
def test_san_valero_is_a_municipal_holiday_of_zaragoza():
    listed = k2._lists().loc["2027-01-29"]
    assert listed["AR"] > 650_000  # Zaragoza
    expected = listed.sum() / 1e6 / k2.PENINSULA_M / k2.MUN_SCALE
    assert _value("2027-01-29", "munhol") == pytest.approx(expected, rel=1e-6)


def test_municipal_holidays_on_weekends_and_regional_holidays_count_zero():
    days = pd.date_range("2026-01-01", "2027-12-31")
    share = k2.municipal_share(days)
    assert (share[days.dayofweek >= 5] == 0).all()
    assert share[days == "2027-01-06"][0] == 0  # national holiday
    assert share.max() < 0.3 and (share > 0).sum() > 300


def test_every_region_has_a_list_for_every_year_from_2021_to_2027():
    assert {y: k2.missing_lists(y) for y in range(2021, 2028)} == {y: [] for y in range(2021, 2028)}


def _without(region, year):
    lists = k2._lists().copy()
    lists.loc[lists.index.year == year, region] = 0
    return lists


def test_a_year_without_a_list_has_share_zero_for_that_region_only():
    lists = _without("AR", 2027)
    assert k2.missing_lists(2027, lists) == ["AR"] and k2.missing_lists(2026, lists) == []
    days = pd.date_range("2026-01-01", "2027-12-31")
    full, less = k2.municipal_share(days), k2.municipal_share(days, lists)
    y27 = days.year == 2027
    assert np.array_equal(full[~y27], less[~y27])
    zaragoza = k2._lists().loc["2027-01-29", "AR"] / 1e6 / k2.PENINSULA_M
    day = days == "2027-01-29"
    assert full[day][0] - less[day][0] == pytest.approx(zaragoza)
    only_aragon = k2._lists().drop(columns="AR").assign(AR=0)
    assert np.array_equal(less[y27], k2.municipal_share(days[y27], only_aragon))


def test_a_year_with_no_list_at_all_is_zero_and_not_the_dates_of_the_year_before():
    days = pd.date_range("2028-01-01", "2028-12-31")
    assert (k2.municipal_share(days) == 0).all()
    v = k2.columns(_day("2028-01-28"))
    assert np.isfinite(v.to_numpy()).all() and list(v.columns) == list(k2.COLUMNS)


def test_training_years_before_the_first_list_take_its_dates():
    """As in the research build (training rows only): Madrid's first list is 2021, San Isidro is 15 May."""
    only_madrid = k2._lists().assign(**{r: 0 for r in k2.REGIONS if r != "MD"})
    days = pd.DatetimeIndex(["2018-05-15"])
    want = k2._lists().loc["2021-05-15", "MD"] / 1e6 / k2.PENINSULA_M
    assert want > 0 and k2.municipal_share(days, only_madrid)[0] == pytest.approx(want)


def test_live_log_warns_about_a_missing_list_and_goes_on(capsys):
    assert live.warn_missing_lists(dt.date(2027, 1, 8)) == []
    assert capsys.readouterr().err == ""
    assert live.warn_missing_lists(dt.date(2028, 1, 1)) == list(k2.REGIONS)
    err = capsys.readouterr().err
    assert "WARNING" in err and "2028" in err and "AR" in err


# ------------------------------------------------------------------ causality and wiring
def test_a_day_has_the_same_columns_whatever_the_dataset_around_it():
    """The live dataset ends at the target day and the backtest one does not: the columns cannot tell."""
    long = k2.columns(pd.date_range("2025-11-30 23:00", "2027-02-01 22:00", freq="1h", tz="UTC"))
    for day in ("2026-01-08", "2026-10-25", "2027-01-08", "2027-01-29"):
        one = k2.columns(_day(day))
        pd.testing.assert_frame_equal(one, long.loc[one.index], check_exact=True, check_freq=False)


@pytest.fixture(scope="module")
def synth():
    P, term = _design()
    return P, regridge.appended(P, k2.columns(P["index"])), term


def test_the_columns_are_appended_and_nothing_else_changes(synth):
    P, Q, _ = synth
    n = len(P["cols"])
    assert Q["cols"] == [*P["cols"], *k2.COLUMNS] and Q["M"].dtype == P["M"].dtype
    assert np.array_equal(Q["M"][:, :n], P["M"], equal_nan=True)
    assert np.array_equal(Q["M"][:, n:], k2.columns(P["index"]).to_numpy())
    assert all(Q[k] is P[k] for k in P if k not in ("M", "cols"))


@pytest.mark.parametrize("day", ("2023-03-20", "2025-12-28"))
def test_forecast_of_a_day_ignores_everything_from_d_minus_1_on(synth, day):
    _, Q, term = synth
    seg = ("2019-11", "2023-12-31") if day < "2024" else ("2024-01", None)
    a = _on(kalman.walk(Q, term, seg[0], end=seg[1], **kalman.PARAMS), day)
    b = _on(kalman.walk(_corrupt(Q, day), term, seg[0], end=seg[1], **kalman.PARAMS), day)
    assert len(a) == 24 and np.isfinite(a.values).all() and np.array_equal(a.values, b.values)


def test_only_the_bag_and_the_kalman_ridge_change_in_the_stack():
    assert stack.POOL == ["k2_ridge", "f1_mlp", "gbm_reg", "k2_kalman"]
    assert stack.POST_MEMBERS == ["k2_ridge", "f1_mlp", "gbm_reg"]
    assert stack.P5_POOL == ["r3_ridge", "f1_mlp", "gbm_reg", "r3_kalman"]
    from gridfc.models import REGISTRY

    for v, kw in stack.BAG.items():
        for s in ("pre", "post"):
            a, b = REGISTRY[f"k2_ridge_{v}_{s}"](), REGISTRY[f"r3_ridge_{v}_{s}"]()
            assert (a.k2, b.k2) == (True, False)
            assert {**vars(a), "k2": False} == vars(b) and (a.alpha, a.hl) == (kw["alpha"], kw["hl"])
    assert (REGISTRY["k2_kalman"]().k2, REGISTRY["r3_kalman"]().k2) == (True, False)


# ------------------------------------------------------------------ real designs
@pytest.mark.data
@pytest.mark.parametrize("day", DAYS_PRE + DAYS_POST)
def test_real_members_of_a_day_ignore_everything_from_d_minus_1_on(day):
    from gridfc.dataset import load_dataset

    ds = load_dataset()
    post = day >= "2024-01-01"
    P, term = regridge.packed(ds, stack.SLOPE, post, "float32", k2=True)
    bad = _corrupt(P, day)
    clean = _on(kalman.walked(ds, post, k2=True), day)
    end = str((pd.Timestamp(day) + pd.Timedelta(days=3)).date())
    start = kalman.POST_START if post else kalman.PRE_START
    again = _on(kalman.walk(bad, term, start, end=end, **kalman.PARAMS), day)
    assert len(clean) == 24 and np.array_equal(clean.values, again.reindex(clean.index).values)
    train_end = pd.Timestamp(day).replace(day=1) - pd.Timedelta(days=2)
    for kw in stack.BAG.values():
        a, b = (regridge.predict_ridge(regridge.fit_ridge(D, train_end, **kw), D, [day]) for D in (P, bad))
        assert len(a) == 24 and np.isfinite(a.values).all() and np.array_equal(a.values, b.values)
