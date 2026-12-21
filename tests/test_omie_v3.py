"""v3 must not see anything published after the issue."""

import numpy as np
import pandas as pd
import pytest

from omie import dataset as ds
from omie.data import DATA, WEATHER_VARS

pytestmark = pytest.mark.skipif(not (DATA / "prices.parquet").exists(), reason="needs the local data/omie cache")


def test_forecast_ignores_everything_after_the_issue():
    from omie_v3 import v3

    o = pd.Timestamp("2025-03-09")
    prices, weather, omip = v3.inputs()
    clean = v3.forecast(v3.table(prices, weather, omip, o), [o])[o]

    cut = (o + pd.Timedelta(days=1)).tz_localize(ds.TZ)
    p = prices.copy()
    p[p.index >= cut] = 9999.0
    m = omip.copy()
    m.loc[pd.to_datetime(m["session"]) >= o, "settle"] = 9999.0
    w = weather.copy()
    day = pd.Series((w.index.tz_convert(ds.TZ).tz_localize(None).normalize() - o).days, index=w.index)
    for c in w.columns:
        # a forecast archived at lead k for day o+d is known at the issue only when k >= d
        k = int(c.rsplit("lead", 1)[1]) if c.startswith("prev__") else 0
        w.loc[(day > k).to_numpy(), c] = 9999.0
    dirty = v3.forecast(v3.table(p, w, m, o), [o])[o]
    assert np.isfinite(clean).all()
    np.testing.assert_allclose(dirty, clean, rtol=0, atol=1e-6)

    # and it does react to what it should see: yesterday's wind
    w2 = weather.copy()
    wind = [c for c in w2.columns if c.startswith(f"prev__{WEATHER_VARS[1]}") and c.endswith("lead1")]
    w2.loc[(day == 0).to_numpy(), wind] *= 2
    assert np.abs(v3.forecast(v3.table(prices, w2, omip, o), [o])[o] - clean).mean() > 0.1


def _git_repo(path):
    import subprocess

    for a in (["init", "-q"], ["config", "user.name", "t"], ["config", "user.email", "t@example.com"]):
        subprocess.run(["git", "-C", str(path), *a], check=True)
    return path


def test_issue_is_never_overwritten_and_is_scored_from_the_branches(tmp_path, monkeypatch):
    from omie import live
    from omie_v3 import live as l3

    o = pd.Timestamp("2026-12-27")
    monkeypatch.setattr(live, "ROOT", _git_repo(tmp_path))
    monkeypatch.setattr(live, "check_deadline", lambda *a, **k: None)
    t = pd.date_range("2026-12-27 23:00", periods=168, freq="h", tz="UTC")
    loc = t.tz_convert(ds.TZ)
    y = 100 + 30 * np.sin(np.arange(168) / 24 * 2 * np.pi) + np.repeat(np.arange(7), 24)
    v1 = pd.DataFrame({"time_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "local_time": loc.astype(str)})
    v1["local_date"], v1["lead"], v1["omip_weekly"] = loc.strftime("%Y-%m-%d"), np.repeat(np.arange(1, 8), 24), 100.0
    for n, off in (("lear", 9), ("dnn", 8), ("combo", 6), ("combo_v2", 5)):
        v1[n] = y + off
    with pytest.raises(live.LiveError):
        l3.issue(str(o.date()), push=False, dry_run=False)  # nothing to build on yet
    live.commit_live_files(tmp_path, {f"live/omie/{o.date()}.csv": v1.to_csv(index=False).encode()}, "live/omie", "v1")
    cols = {"combo_v3": y + 2, "ours_v3": y + 3, "pick_v3": "2026-12-28"}
    monkeypatch.setattr(l3, "compute", lambda origin, f: f.drop(columns="time").assign(**cols))
    l3.issue(str(o.date()), push=False, dry_run=False)
    with pytest.raises(FileExistsError):
        l3.issue(str(o.date()), push=False, dry_run=False)

    real = ds.load_prices()
    gap = pd.date_range(real.index.max(), t[0], freq="h", inclusive="neither")
    real = pd.concat([real[real.index < t[0]], pd.Series(90.0, index=gap), pd.Series(y, index=t)])
    real = real[~real.index.duplicated()]
    md = l3.score(push=False, prices=real)
    assert "Semanas puntuadas: 1. Semanas de v1 sin v3: 0" in md
    assert "| combo_v3 | 2.00 |" in md and "| combo | 6.00 |" in md
    assert "Meta v3: **no concluyente**" in md
    assert "mae_vs_better_of_lear_dnn" in md, md
    assert "Semanas puntuadas: 0" in l3.score(push=False, prices=real[real.index < t[-1]])
