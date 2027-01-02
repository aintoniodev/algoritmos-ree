"""How much the demand forecast misses depending on how early it is issued: one curve, every point on the same hours.

Only live issues, never the backtest.  An hour enters if its day is over, its demand is measured and every one of our
points forecast it on time: the 09:50 issue of the day before, the midnight one (a trial) and the official hourly one
issued 6, 5, 4, 3, 2 and 1 hours ahead.  On time means what it means in the scores of tools.daily_report; a day whose
09:50 issue was late is out, the one scored apart too.  The midnight rehearsal days are in, and counted in the result.

REE never decides which hours enter.  Its day-ahead forecast (ESIOS 1775) is one more point only if it covers them all.
Its forecast of the next hours is not in the curve: REE left days without publishing it.  `ree_hourly` says on how many
of our hours it could be compared."""

from __future__ import annotations

import datetime as dt
import sys

import pandas as pd

from gridfc import live as day_ahead
from gridfc.data import TZ
from gridfc_intraday import live as intraday
from tools import score_intraday as si
from tools import score_midnight as sm

HORIZONS = (6, 5, 4, 3, 2, 1)
OURS = ("morning", "midnight", *(f"h{h}" for h in HORIZONS))  # earliest first


def local_day(index: pd.DatetimeIndex) -> pd.Index:
    return index.tz_convert(TZ).strftime("%Y-%m-%d")


def morning(fc: pd.DataFrame) -> pd.Series:
    """The 09:50 issues of the count, without the days issued late."""
    if fc.empty:
        return pd.Series(dtype=float)
    day = pd.Series(local_day(fc.index), index=fc.index)
    ok = (~(fc["late"] | fc["commit_late"])).groupby(day).transform("all")
    return fc.loc[ok & (day >= day_ahead.COUNT_FROM), "gridfc_mw"]


def midnight(F: pd.DataFrame, days: pd.DataFrame) -> pd.Series:
    return F.loc[F["day"].isin(days.index[days["on_time"]]), "mid_mw"] if len(days) else pd.Series(dtype=float)


def hourly(issues: pd.DataFrame, column: str) -> pd.DataFrame:
    """`column` of the official hourly issues on time, by target hour; a column h1..h6 per horizon."""
    d = si.on_time(issues)
    if d.empty:
        return pd.DataFrame(columns=[f"h{h}" for h in HORIZONS], dtype=float)
    d = d[d["tau"] >= si.TESTS["rich"].start]
    return d.pivot(index="target_utc", columns="h", values=column).rename(columns="h{}".format)


def shared(ours: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """The hours of finished days with every one of our points."""
    d = ours.reindex(columns=list(OURS)).dropna()
    return d[local_day(d.index) < f"{now:%Y-%m-%d}"] if len(d) else d


def curve(ours: pd.DataFrame, real: pd.Series, ree: pd.Series | None, ree_hourly: pd.DataFrame) -> dict | None:
    """`ours`: the result of `shared`.  `ree`: its day-ahead forecast on the scale of `real`, None if it is down."""
    y = real.reindex(ours.index).dropna()
    if y.empty:
        return None
    mae = lambda f: round(float((f.reindex(y.index) - y).abs().mean()), 1)  # noqa: E731
    days = local_day(y.index)
    per_hour = pd.Series(y.index.tz_convert(TZ).hour).value_counts().reindex(range(24), fill_value=0)
    whole = ree is not None and ree.reindex(y.index).notna().all()
    both = ree_hourly.reindex(index=y.index, columns=[f"h{h}" for h in HORIZONS]).dropna()
    return {
        "hours": len(y),
        "days": int(days.nunique()),
        "from": days.min(),
        "to": days.max(),
        "rehearsal_days": int(days[days < sm.live.MIDNIGHT_START].nunique()),
        "per_hour": [int(per_hour.min()), int(per_hour.max())],  # days behind the hour of the day with fewest and most
        "points": [{"key": k, "error": mae(ours[k])} for k in OURS],
        "ree": mae(ree) if whole else None,
        "ree_hourly": len(both),
    }


def score(now: pd.Timestamp, ree_day_ahead) -> dict | None:
    """`ree_day_ahead(y)`: REE's day-ahead forecast for the hours of `y`, or RuntimeError."""
    issues = intraday.read_issues(intraday.RICH_OUT)
    ours = pd.DataFrame(
        {"morning": morning(day_ahead.read_issued()), "midnight": midnight(*sm.load(sm.live.OUT))}
    ).join(hourly(issues, "intradia_mw"), how="inner")
    ours = shared(ours, now)
    if ours.empty:
        return None
    days = local_day(ours.index)
    real = si.hourly_real(si.fetch(*(dt.date.fromisoformat(d) for d in (days.min(), days.max()))))
    try:
        ree = ree_day_ahead(real.reindex(ours.index))
    except RuntimeError as e:
        print(f"REE's day-ahead forecast, by lead time: {e}", file=sys.stderr)
        ree = None
    return curve(ours, real, ree, hourly(issues, "ree_prevista_at_issue_mw"))
