"""tools.score_intraday: the comparisons PREREG-4 keeps, without core's issues and over the whole period."""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from gridfc_intraday import live, live_r3
from tools import score_intraday as si

NOW = pd.Timestamp("2027-02-05 10:00", tz=live.TZ)
RNG = np.random.default_rng(0)


def _issues(start, days, model_err=100.0, ree_err=200.0):
    """One issue per hour at HH:50, h = 1..6, with noisy errors around the given ones; demand is 30000."""
    taus = pd.date_range(pd.Timestamp(start, tz=live.TZ) + pd.Timedelta(minutes=50), periods=24 * days, freq="1h")
    d = pd.DataFrame([(t, h) for t in taus for h in range(1, 7)], columns=si.KEY)
    d["target_utc"] = d["tau"].dt.tz_convert("UTC").dt.floor("1h") + pd.to_timedelta(d["h"], unit="h")
    d["intradia_mw"] = 30000 + model_err + RNG.normal(0, 10, len(d))
    d["ree_prevista_at_issue_mw"] = 30000 - ree_err + RNG.normal(0, 10, len(d))
    d["on_time"] = True
    return d


def _real(d):
    return pd.Series(30000.0, index=pd.DatetimeIndex(d["target_utc"].unique()))


def _rules(txt, rival):
    """Rule cell of each horizon for the rival-th rival."""
    rows = [[c.strip() for c in r.strip("|").split("|")] for r in txt.splitlines() if r.startswith("| ")]
    n = len(si.TESTS["r3" if "intradía r3" in txt else "rich"].rivals)
    return {int(r[0]): r[3 + n + rival].split(", ")[-1] for r in rows if r[0].isdigit()}


@pytest.mark.parametrize(
    ("model", "first", "last"),
    [("rich", "2026-12-22 00:50", "2027-01-20 23:50"), ("r3", "2027-01-01 00:50", "2027-01-30 23:50")],
)
def test_the_period_is_the_preregistered_one(model, first, last):
    got = si.in_period(si.on_time(_issues("2026-12-15", 60)), si.TESTS[model])["tau"].dt.tz_convert(live.TZ)
    assert (got.min(), got.max()) == (pd.Timestamp(first, tz=live.TZ), pd.Timestamp(last, tz=live.TZ))
    assert got.nunique() == 30 * 24


def test_r3_is_scored_only_where_both_models_issued_on_time(monkeypatch):
    r3, rich = _issues("2027-01-01", 1), _issues("2027-01-01", 1, 300)
    taus = r3["tau"].unique()
    r3.loc[r3["tau"] == taus[3], "on_time"] = False
    rich.loc[rich["tau"] == taus[5], "on_time"] = False
    monkeypatch.setattr(live, "read_issues", lambda out: r3 if out == live_r3.R3_OUT else rich)
    d = si.load("r3")
    assert set(taus) - set(d["tau"].dt.tz_convert(live.TZ)) == {taus[3], taus[5]}
    assert d["intradia_mw"].mean() < 30200 < d["rich_mw"].mean()


@pytest.mark.parametrize(("err", "ree_err", "want"), [(100, 200, "gana"), (200, 100, "pierde")])
def test_rich_verdict_against_ree_on_h1_and_h2_only(err, ree_err, want):
    d = _issues("2026-12-22", 30, err, ree_err)
    txt = si.report(si.TESTS["rich"], d, _real(d), NOW)
    assert _rules(txt, 0) == {1: want, 2: want, **dict.fromkeys(range(3, 7), "informativo")}
    assert "Sin veredicto" not in txt


def test_r3_verdict_against_rich_on_every_horizon():
    d = _issues("2027-01-01", 30, 150, 300)
    d["rich_mw"] = 30100 + RNG.normal(0, 10, len(d))
    txt = si.report(si.TESTS["r3"], d, _real(d), NOW)
    assert _rules(txt, 0) == dict.fromkeys(range(1, 7), "pierde")
    assert _rules(txt, 1) == {1: "gana", 2: "gana", **dict.fromkeys(range(3, 7), "informativo")}


def test_lower_mae_without_significance_is_inconclusive():
    assert si.verdict(100, 101, 0.05) == "no concluyente"


def test_a_short_period_scores_without_verdict():
    d = _issues("2026-12-22", 2)
    txt = si.report(si.TESTS["rich"], d, _real(d), NOW)
    assert _rules(txt, 0)[1] == "pendiente"
    assert "faltan 28 días" in txt


def test_a_rehearsal_never_gives_a_verdict():
    d = _issues("2026-12-15", 40)
    txt = si.report(si.TESTS["rich"], d, _real(d), NOW, rehearsal=True)
    assert _rules(txt, 0)[1] == "pendiente"
    assert "no cuenta" in txt


def test_issues_without_real_demand_are_reported_not_scored():
    d = _issues("2026-12-22", 1)
    assert "Ninguna emisión" in si.report(si.TESTS["rich"], d, pd.Series(dtype=float), NOW)


def test_hours_with_missing_samples_are_dropped():
    i5 = pd.date_range("2026-12-22", periods=24, freq="5min", tz="UTC")
    real = si.hourly_real(pd.DataFrame({"Real": 30000.0}, index=i5).iloc[:-1])
    assert real.notna().tolist() == [True, False]


def test_a_whole_period_is_fetched_in_chunks_without_gaps_or_overlaps(monkeypatch):
    spans = []

    def fake(first, last):
        spans.append((last - first).days + 1)
        return pd.DataFrame({"Real": 1.0}, index=pd.date_range(first, last, freq="1D"))

    monkeypatch.setattr(live, "fetch_5min", fake)
    got = si.fetch(dt.date(2026, 12, 22), dt.date(2027, 1, 21))
    assert got.index.equals(pd.date_range("2026-12-22", "2027-01-21", freq="1D"))
    assert max(spans) < 31
