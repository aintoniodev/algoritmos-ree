"""tools/lead_time.py: every point of the curve on the same hours, and REE never choosing them.  Hermetic."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from tools import daily_report as dr
from tools import lead_time as lt

NOW = pd.Timestamp("2027-01-04 12:30", tz=lt.TZ)
HOURS = pd.date_range("2026-12-31", "2027-01-05", freq="1h", tz=lt.TZ, inclusive="left").tz_convert("UTC")
REAL = pd.Series(25000.0, index=HOURS)
NO_REE = pd.DataFrame()


def forecasts(**errors: float) -> pd.DataFrame:
    """Every point wrong by 100 MW, or by what `errors` says."""
    return pd.DataFrame({k: REAL + errors.get(k, 100.0) for k in lt.OURS})


def errors(out: dict) -> dict[str, float]:
    return {p["key"]: p["error"] for p in out["points"]}


def test_every_point_is_scored_on_the_hours_that_all_of_them_have() -> None:
    f = forecasts(morning=-400.0, h1=50.0)
    f.iloc[3, f.columns.get_loc("h6")] = float("nan")
    f.iloc[3, f.columns.get_loc("morning")] += 24000  # an hour that only some points have must not move them
    f.iloc[30, f.columns.get_loc("midnight")] = float("nan")
    real = REAL.copy()
    real.iloc[50] = float("nan")
    out = lt.curve(lt.shared(f, NOW), real, None, NO_REE)
    assert (out["hours"], out["days"]) == (4 * 24 - 3, 4)
    assert (out["from"], out["to"], out["rehearsal_days"]) == ("2026-12-31", "2027-01-03", 1)
    assert list(errors(out)) == ["morning", "midnight", "h6", "h5", "h4", "h3", "h2", "h1"]
    assert errors(out) == {**dict.fromkeys(lt.OURS, 100.0), "morning": 400.0, "h1": 50.0}
    assert out["per_hour"] == [3, 4]


def test_the_running_day_waits_until_it_is_over() -> None:
    assert lt.local_day(lt.shared(forecasts(), NOW).index).max() == "2027-01-03"


def test_ree_is_a_point_only_if_it_has_every_hour_and_never_changes_ours() -> None:
    ours = lt.shared(forecasts(), NOW)
    whole = lt.curve(ours, REAL, REAL - 300, NO_REE)
    hole = REAL - 300
    hole.iloc[5] = float("nan")
    partial, down = lt.curve(ours, REAL, hole, NO_REE), lt.curve(ours, REAL, None, NO_REE)
    assert whole["ree"] == 300 and partial["ree"] is None and down["ree"] is None
    assert {**whole, "ree": None} == partial == down


def test_it_says_on_how_many_hours_ree_also_published_every_horizon() -> None:
    ree = pd.DataFrame({f"h{h}": REAL for h in lt.HORIZONS})
    ree.iloc[10:, 0] = float("nan")
    assert lt.curve(lt.shared(forecasts(), NOW), REAL, None, ree)["ree_hourly"] == 10


def test_a_late_morning_issue_takes_its_whole_day_out() -> None:
    fc = pd.DataFrame({"gridfc_mw": 1.0, "late": False, "commit_late": False}, index=HOURS)
    fc.loc[fc.index[lt.local_day(fc.index) == "2027-01-01"][:1], "commit_late"] = True
    assert list(lt.local_day(lt.morning(fc).index).unique()) == ["2026-12-31", "2027-01-02", "2027-01-03", "2027-01-04"]
    before = fc.set_axis(fc.index - pd.Timedelta(days=30))
    assert lt.morning(before).empty


def test_late_midnight_and_hourly_issues_are_out() -> None:
    F = pd.DataFrame({"mid_mw": 1.0, "day": lt.local_day(HOURS)}, index=HOURS)
    days = pd.DataFrame({"on_time": [True, False]}, index=["2026-12-31", "2027-01-01"])
    assert list(lt.local_day(lt.midnight(F, days).index).unique()) == ["2026-12-31"]
    tau = pd.Timestamp("2027-01-02 09:50", tz=lt.TZ)
    rows = [
        {"tau": t, "h": h, "target_utc": t.floor("1h").tz_convert("UTC") + pd.Timedelta(hours=h), "intradia_mw": h}
        for t in (tau, tau + pd.Timedelta(hours=1))
        for h in lt.HORIZONS
    ]
    d = pd.DataFrame(rows).assign(on_time=lambda d: d["tau"] == tau)
    out = lt.hourly(d, "intradia_mw")
    assert len(out) == 6 and out.loc[pd.Timestamp("2027-01-02 09:00", tz="UTC"), "h1":"h6"].isna().sum() == 5
    assert out.stack().dropna().tolist() == [1, 2, 3, 4, 5, 6]


@pytest.mark.parametrize("empty", [lt.shared(pd.DataFrame(), NOW), lt.shared(forecasts(), HOURS[0].tz_convert(lt.TZ))])
def test_without_a_shared_hour_there_is_no_curve(empty: pd.DataFrame) -> None:
    assert lt.curve(empty, REAL, REAL, NO_REE) is None


def test_the_summary_only_gains_one_field() -> None:
    curve = lt.curve(lt.shared(forecasts(), NOW), REAL, REAL, NO_REE)
    plain, more = dr.summary([], {}, NOW, 7), json.loads(json.dumps(dr.summary([], {}, NOW, 7, curve), allow_nan=False))
    assert plain.pop("by_lead") is None and more.pop("by_lead") == curve and plain == more
