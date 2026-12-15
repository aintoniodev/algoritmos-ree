"""Leak and robustness tests of gridfc_intraday.rich (the research model; core is tested in test_intraday.py)."""

import json

import numpy as np
import pandas as pd
import pytest

from gridfc_intraday import core, live, rich

H = pd.Timestamp("2026-03-20 10:00", tz="UTC")
TAU = H + pd.Timedelta(minutes=core.ISSUE_MIN)
CUT = TAU - core.LAG


def _toy(days=60, seed=0):
    rng = np.random.default_rng(seed)
    i5 = pd.date_range("2026-02-01", periods=days * 288, freq="5min", tz="UTC")
    real = pd.Series(
        30000 + 3000 * np.sin(np.arange(len(i5)) / 288 * 2 * np.pi) + rng.normal(0, 200, len(i5)), index=i5
    )
    base = real.groupby(real.index.floor("1h")).mean() + rng.normal(0, 300, days * 24)
    return real, base


@pytest.fixture(scope="module")
def toy():
    real, base = _toy()
    y = real.groupby(real.index.floor("1h")).mean()
    F = rich.features(real, base)
    T = rich.targets(y, base, F.index)
    a = pd.Timestamp("2026-03-15", tz="UTC")
    tr = F.index + pd.Timedelta(hours=6) < a
    model = rich.merge(
        {
            h: rich.fit(F[tr], T[tr], now=a, fset="rich" if h % 2 else "smooth", alpha=30.0, halflife=365.0)
            for h in core.HORIZONS
        }
    )
    return real, base, model


def _garbage(real, base):
    bad_r, bad_b = real.copy(), base.copy()
    bad_r[bad_r.index > CUT] = 1e9
    bad_b[bad_b.index > H + pd.Timedelta(hours=6)] = -1e9
    return bad_r, bad_b


def test_feature_row_ignores_samples_after_the_cut_and_base_after_h_plus_6(toy):
    real, base, _ = toy
    seen = rich.features(real[real.index <= CUT], base[base.index <= H + pd.Timedelta(hours=6)]).loc[H]
    bad_r, bad_b = _garbage(real, base)
    pd.testing.assert_series_equal(rich.features(bad_r[bad_r.index <= CUT], bad_b).loc[H], seen)
    pd.testing.assert_series_equal(rich.features(real, base).loc[H], seen)  # the backtest's row of H is the same


def test_rich_live_issue_is_identical_when_everything_after_the_cut_is_garbage(toy):
    real, base, model = toy
    r5 = pd.DataFrame({"Real": real, "Prevista": real})
    bad_r, bad_b = _garbage(real, base)
    a = live.issue(TAU, r5, base, model, "rich")
    b = live.issue(TAU, pd.DataFrame({"Real": bad_r, "Prevista": real}), bad_b, model, "rich")
    assert a["intradia_mw"].equals(b["intradia_mw"]) and a["intradia_mw"].notna().all()
    assert (pd.to_datetime(a["target_utc"], utc=True) > TAU).all()


def test_rich_live_issue_equals_the_backtest_forecast(toy):
    real, base, model = toy
    d = live.issue(TAU, pd.DataFrame({"Real": real, "Prevista": real}), base, model, "rich")
    P = rich.predict(rich.features(real, base).loc[[H]], model)
    want = base.reindex([H + pd.Timedelta(hours=h) for h in core.HORIZONS]).values + P.iloc[0].values
    np.testing.assert_allclose(d["intradia_mw"].values, want.round(1), atol=0.051)


def test_a_missing_sample_does_not_kill_the_issue(toy):
    real, base, model = toy
    gap = real.drop([H + pd.Timedelta(minutes=20), H + pd.Timedelta(minutes=35), H - pd.Timedelta(hours=3)])
    d = live.issue(TAU, pd.DataFrame({"Real": gap, "Prevista": gap}), base, model, "rich")
    assert d["intradia_mw"].notna().all()
    core_d = live.issue(TAU, pd.DataFrame({"Real": gap, "Prevista": gap}), base, live.load_coef())
    assert core_d["intradia_mw"].isna().all()  # the preregistered core model is left as it is (flaw a)


def test_blackout_samples_never_reach_a_feature(toy):
    real, base, _ = toy
    t = H - pd.Timedelta(hours=5, minutes=-10)
    dark = real.copy()
    dark[t] = 500.0
    pd.testing.assert_series_equal(rich.features(dark, base).loc[H], rich.features(real.drop(t), base).loc[H])


def test_rich_walk_training_rows_never_see_the_scored_month():
    idx = pd.date_range("2025-01-01", "2025-03-31 23:00", freq="1h", tz="UTC")
    cols = sorted({c for h in core.HORIZONS for c in rich.columns("rich", h)})
    F = pd.DataFrame(1.0, index=idx, columns=cols)
    T = pd.DataFrame(1.0, index=idx, columns=list(core.HORIZONS))
    seen, orig = [], rich.fit
    rich.fit = lambda f, t, **kw: (seen.append(f.index.max()), orig(f, t, **kw))[1]
    try:
        rich.walk(F, T, "2025-03", "2025-03")
    finally:
        rich.fit = orig
    a = pd.Timestamp("2025-03-01").tz_localize(core.TZ).tz_convert("UTC")
    assert seen[0] + pd.Timedelta(hours=max(core.HORIZONS)) < a


def test_h_plus_6_never_needs_a_day_ahead_forecast_not_yet_issued():
    """The base of day D+1 is issued at 10:00 (nominal; the live run starts 09:50) of D.  Every issue hour whose
    H+6 falls in D+1 issues after that, and no H+6 reaches D+2, DST days included."""
    issue = pd.date_range("2025-01-01", "2027-01-01", freq="1h", tz="UTC") + pd.Timedelta(minutes=core.ISSUE_MIN)
    loc = issue.tz_convert(core.TZ)
    last = (issue.floor("1h") + pd.Timedelta(hours=max(core.HORIZONS))).tz_convert(core.TZ)
    ahead = (pd.to_datetime(last.date) - pd.to_datetime(loc.date)).days
    assert ahead.max() == 1
    assert (loc[ahead == 1].hour >= 10).all()


def test_frozen_rich_model_covers_every_issue_hour_and_horizon():
    j = json.loads(live.RICH.read_text())
    assert {tuple(map(int, k.split(","))) for k in j["coef"]} == {(H, h) for H in range(24) for h in core.HORIZONS}
    assert "regime" not in {c for v in j["coef"].values() for c in v["cols"]}
