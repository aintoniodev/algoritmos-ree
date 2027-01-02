"""tools/daily_report.py and tools/web_data.py: what a review says, what is published, and that nothing private is.  Hermetic."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from tools import daily_report as dr
from tools import web_data as wd

NOW = pd.Timestamp("2027-01-08 10:15", tz=dr.TZ)


def product(n: int, mae=350.0, rival=400.0, issued=None, on_time=None, key="vispera") -> dr.Product:
    days = pd.date_range("2027-01-01", periods=n).strftime("%Y-%m-%d")
    d = pd.DataFrame({"gridfc": mae, "REE D+1": rival}, index=days)
    issued = n if issued is None else issued
    return dr.Product(key, "Previsión", "REE D+1", d, issued, issued if on_time is None else on_time)


@pytest.mark.parametrize(
    ("p", "expected"),
    [
        (product(6), "pronto"),
        (product(7), "bien"),
        (product(7, mae=390, rival=380), "vigilar"),
        (product(7, mae=518, rival=900), "mal"),  # beats the rival, but no backtest week in twenty was this bad
        (product(14, mae=480, rival=900), "mal"),  # fine for a week, not for two
        (product(9, issued=10), "bien"),
        (product(8, issued=10, on_time=8), "mal"),
        (product(7, mae=900, rival=950, key="rich"), "bien"),  # no backtest limit for this product
    ],
)
def test_state(p: dr.Product, expected: str) -> None:
    assert dr.state(p)[0] == expected


def test_a_rival_without_data_is_not_a_win() -> None:
    p = product(7)
    p.days["REE D+1"] = float("nan")
    assert dr.state(p)[0] == "vigilar"


def test_reviews_come_every_n_days_and_are_kept_once_reached() -> None:
    assert [dr.due(n, 7) for n in (0, 6, 7, 13, 14, 15)] == [None, None, 7, 7, 14, 14]


def test_the_public_summary_is_json_and_says_nothing_about_the_computer() -> None:
    p = product(3)
    p.days.iloc[0, 1] = float("nan")
    out = json.loads(json.dumps(dr.summary([p], {}, NOW, 7), allow_nan=False))
    (row,) = out["products"]
    assert row["days"] == 2 and row["next_review"] == 7 and row["by_day"][0]["REE D+1"] is None
    assert not {"problems", "machine", "path"} & set(out) | {k for k in row if "disk" in k}


def test_a_late_day_is_listed_and_marked_but_never_counted() -> None:
    p, same = product(7), product(7)
    p.late = pd.DataFrame({"gridfc": 9000.0, "REE D+1": 1.0}, index=["2026-12-31"])
    (row,), (without,) = (dr.summary([x], {}, NOW, 7)["products"] for x in (p, same))
    assert row["by_day"][0] == {"day": "2026-12-31", "gridfc": 9000.0, "REE D+1": 1.0, "late": True}
    assert [r["late"] for r in row["by_day"][1:]] == [False] * 7
    assert {k: v for k, v in row.items() if k != "by_day"} == {k: v for k, v in without.items() if k != "by_day"}


def test_the_rule_count_leaves_out_the_day_scored_apart_and_nothing_else_changes() -> None:
    p = product(7, mae=500.0, rival=550.0)
    p.days.index = [dr.APART, *p.days.index[1:]]
    p.days.iloc[0] = [100.0, 900.0]
    p.days.iloc[1] = [450.0, 560.0]
    p.notes = ["Incluye el 24", "Otra"]
    (before,) = dr.summary([p], {}, NOW, 7)["products"]
    p.apart = {"day": dr.APART, "late_s": 84, "note": "Incluye el 24"}
    (row,) = dr.summary([p], {}, NOW, 7)["products"]
    assert {k: v for k, v in row.items() if k != "rule"} == {k: v for k, v in before.items() if k != "rule"}
    assert row["rule"]["apart"] == {"day": dr.APART, "late_s": 84} and row["rule"]["notes"] == ["Otra"]
    (every,), (counted,) = row["versus"], row["rule"]["versus"]
    assert (every["days"], counted["days"]) == (7, 6)
    rest = p.days.drop(index=dr.APART)
    assert counted == {"rival": "REE D+1", **dr.versus.versus(rest["gridfc"], rest["REE D+1"])}
    assert counted["margin"] != every["margin"]


def test_without_a_day_apart_the_rule_count_is_the_whole_count() -> None:
    p = product(5)
    p.pairs = {"REE": p.days.rename(columns={"REE D+1": "REE"}).iloc[:3]}
    (row,) = dr.summary([p], {}, NOW, 7)["products"]
    assert row["rule"] == {"versus": row["versus"], "apart": None, "notes": []} and row["versus"][0]["days"] == 3


def test_the_page_escapes_and_lists_the_problems() -> None:
    text = dr.page([product(7)], {}, ["disco <lleno>"], NOW, 7)
    assert "disco &lt;lleno&gt;" in text and "va bien" in text


@pytest.mark.parametrize(("day", "hours"), [("2027-01-08", 24), ("2027-03-28", 23), ("2027-10-31", 25)])
def test_day_rows_follow_the_local_day(day: str, hours: int, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(wd.day_ahead, "LIVE", tmp_path)
    monkeypatch.setattr(wd.sm.live, "OUT", tmp_path)
    t = pd.Timestamp(day, tz=dr.TZ)
    real = pd.Series([25000.4], index=[t.tz_convert("UTC")])
    none = pd.Series(dtype=float)
    rows = wd.day_rows(t, real, none, none, none)["hours"]
    assert len(rows) == hours and rows[0] == {
        "hour": "00:00",
        "real": 25000,
        "morning": None,
        "midnight": None,
        "hour_before": None,
        "hour_before_r3": None,
        "ree": None,
    }


def test_the_official_forecast_is_put_on_our_scale_and_covers_tomorrow() -> None:
    today = pd.Timestamp("2027-01-08", tz=dr.TZ)
    hours = pd.date_range(today - pd.DateOffset(days=7), today + pd.Timedelta("12h"), freq="1h", inclusive="left")
    real = pd.Series(110.0, index=hours.tz_convert("UTC"))
    real.iloc[-1] = 120.0  # 11:00 of today, with a ratio of its own
    asked = []

    def before(days):
        asked.append(days[0])
        if len(asked) == 1:
            raise RuntimeError("down")
        t = pd.Timestamp(days[0], tz=dr.TZ)
        return pd.Series(200.0, index=pd.date_range(t, periods=24, freq="1h").tz_convert("UTC")), set()

    out = wd.official(today, real, before, lambda *a: pd.Series(100.0, index=real.index))
    assert [str(d) for d in asked] == ["2027-01-07", "2027-01-08", "2027-01-09"] and len(out) == 48
    assert out[today + pd.Timedelta("11h")] == pytest.approx(240)
    assert out[today + pd.Timedelta("10h")] == pytest.approx(220)
    assert out[today + pd.Timedelta("35h")] == pytest.approx(200 * (1.1 * 7 + 1.2) / 8)


def test_publish_refuses_another_branch(monkeypatch) -> None:
    monkeypatch.setattr(wd, "_git", lambda *a: "main")
    with pytest.raises(RuntimeError, match="live/web"):
        wd.publish("{}", NOW)
