import json

import numpy as np
import pandas as pd

from gridfc_intraday import core, live


def _toy(days=4, seed=0):
    rng = np.random.default_rng(seed)
    i5 = pd.date_range("2026-03-01", periods=days * 288, freq="5min", tz="UTC")
    real = pd.Series(
        30000 + 3000 * np.sin(np.arange(len(i5)) / 288 * 2 * np.pi) + rng.normal(0, 200, len(i5)), index=i5
    )
    base = real.groupby(real.index.floor("1h")).mean() + rng.normal(0, 300, days * 24)
    return real, base


def _coef():
    return {(H, h): np.arange(1, 8) / 10 for H in range(24) for h in core.HORIZONS}


def test_features_ignore_every_sample_after_the_cut():
    real, base = _toy()
    H = pd.Timestamp("2026-03-03 10:00", tz="UTC")
    tau = H + pd.Timedelta(minutes=core.ISSUE_MIN)
    clean = core.features(real[real.index <= tau - core.LAG], base).loc[H]
    bad = real.copy()
    bad[bad.index > tau - core.LAG] = 1e9
    assert core.features(bad[bad.index <= tau - core.LAG], base).loc[H].equals(clean)
    assert core.features(real, base).loc[H].equals(clean)  # later samples never enter the row of H


def test_live_issue_is_identical_when_everything_after_the_cut_is_garbage():
    real, base = _toy()
    tau = pd.Timestamp("2026-03-03 10:50", tz="UTC")
    r5 = pd.DataFrame({"Real": real, "Prevista": real})
    bad = r5.copy()
    bad.loc[bad.index > tau - core.LAG, "Real"] = 1e9
    a, b = live.issue(tau, r5, base, _coef()), live.issue(tau, bad, base, _coef())
    assert a["intradia_mw"].equals(b["intradia_mw"]) and a["intradia_mw"].notna().all()


def test_targets_start_after_the_issue_time():
    real, base = _toy()
    tau = pd.Timestamp("2026-03-03 10:50", tz="UTC")
    d = live.issue(tau, pd.DataFrame({"Real": real, "Prevista": real}), base, _coef())
    assert (pd.to_datetime(d["target_utc"], utc=True) > tau).all()


def test_backtest_training_rows_never_see_the_scored_month():
    from gridfc_intraday import backtest

    idx = pd.date_range("2025-01-01", "2025-03-31 23:00", freq="1h", tz="UTC")
    F = pd.DataFrame(1.0, index=idx, columns=core.FEATURES)
    T = pd.DataFrame(1.0, index=idx, columns=list(core.HORIZONS))
    seen = []
    orig = backtest.fit
    backtest.fit = lambda f, t: (seen.append(f.index.max()), orig(f, t))[1]
    try:
        backtest.walk(F, T, "2025-03", "2025-03")
    finally:
        backtest.fit = orig
    a = pd.Timestamp("2025-03-01").tz_localize(core.TZ).tz_convert("UTC")
    assert seen[0] + pd.Timedelta(hours=max(core.HORIZONS)) < a


def test_frozen_coefficients_cover_every_issue_hour_and_horizon():
    c = json.loads(live.COEF.read_text())["coef"]
    assert {tuple(map(int, k.split(","))) for k in c} == {(H, h) for H in range(24) for h in core.HORIZONS}
