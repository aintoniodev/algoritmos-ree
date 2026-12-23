"""v4 must not see anything published after the issue, and its live inputs must follow the frozen history."""

import json

import numpy as np
import pandas as pd
import pytest

from omie import dataset as ds
from omie.data import DATA

pytestmark = pytest.mark.skipif(
    not (DATA / "prices.parquet").exists() or not list((DATA.parent / "omie_v4/runs").glob("*.parquet")),
    reason="needs the local data/omie and data/omie_v4 caches",
)


def _days_after(index, o):
    return (index.tz_convert(ds.TZ).tz_localize(None).normalize() - o).days.to_numpy()


ISSUE = pd.Timestamp("2025-03-09")


def _run(p, w, m, **live):
    from omie_v4 import v4

    t, new = v4.table(p, w, m, ISSUE, **live)
    return v4.forecast(t, new, [ISSUE], seeds=(0,))[ISSUE]


@pytest.fixture(scope="module")
def clean():
    from omie_v3 import v3

    return _run(*v3.inputs())


def test_forecast_ignores_everything_after_the_issue(clean):
    from omie_v3 import v3
    from omie_v4 import gen, nwp

    o = ISSUE
    prices, weather, omip = v3.inputs()

    p = prices.copy()
    p[_days_after(p.index, o) > 0] = 9999.0
    m = omip.copy()
    m.loc[pd.to_datetime(m["session"]) >= o, "settle"] = 9999.0
    w = weather.copy()
    day = _days_after(w.index, o)
    for c in w.columns:
        w.loc[day > (int(c.rsplit("lead", 1)[1]) if c.startswith("prev__") else 0), c] = 9999.0
    g = pd.read_parquet(gen.HISTORY)
    g[_days_after(g.index, o) >= 0] = 99999.0  # generation of the issue day itself is not known at 09:30

    def late(model, end=nwp.END, hub=False):
        d = nwp.load(model, end=end, hub=hub).copy()
        after = _days_after(d.index, o)
        for c in d.columns:
            d.loc[after > int(c.split("|")[1]), c] = 9999.0
        return d

    dirty = _run(p, w, m, generation=g, load=late)
    assert np.isfinite(clean).all()
    np.testing.assert_allclose(dirty, clean, rtol=0, atol=1e-6)


def test_forecast_reacts_to_yesterdays_generation_and_to_another_weather_model(clean):
    from omie_v3 import v3
    from omie_v4 import gen, nwp

    o = ISSUE
    g = pd.read_parquet(gen.HISTORY)
    g.loc[_days_after(g.index, o) == -1, "wind"] *= 3

    def windier(model, end=nwp.END, hub=False):
        d = nwp.load(model, end=end, hub=hub).copy()
        cols = [c for c in d.columns if c.startswith("wind") and c.split("|")[1] == "3"]
        d.loc[_days_after(d.index, o) == 3, cols] *= 2
        return d

    assert np.abs(_run(*v3.inputs(), generation=g) - clean).mean() > 0.05
    moved = np.abs(_run(*v3.inputs(), load=windier) - clean).mean(1)
    assert moved[2] > 0.1


def test_live_inputs_continue_the_frozen_history(tmp_path, monkeypatch):
    from omie_v4 import gen, inputs, nwp, runs, v4

    o = pd.Timestamp("2026-12-20")
    calls = []

    def download(model, first, last, hub=False):
        calls.append((model, hub))
        h = nwp.load(model, hub=hub)
        i = pd.date_range(f"{first} 00:00", f"{last} 23:00", freq="h", tz="UTC")
        return pd.DataFrame(7.0, index=i, columns=h.columns, dtype="float32")

    def generation(first, last):
        i = pd.date_range(f"{first} 00:00", f"{last} 08:00", freq="h", tz="UTC")
        return pd.DataFrame({"wind": 5000.0, "solar": 1000.0, "load": 25000.0}, index=i)

    monkeypatch.setattr(inputs, "LIVE", tmp_path)
    monkeypatch.setattr(nwp, "download", download)
    monkeypatch.setattr(inputs, "generation", generation)
    monkeypatch.setattr(runs, "fetch", lambda day: pd.DataFrame())
    inputs.fetch(o)
    n = len(calls)
    assert n == len(nwp.MODELS) + len(v4.HUB)
    inputs.fetch(o)
    assert len(calls) == n  # a complete copy is never downloaded again

    live = inputs.load(o)
    g = live["generation"]
    assert g.index.is_unique and g.index.max() < o.tz_localize(ds.TZ)  # nothing of the issue day
    old = pd.read_parquet(gen.HISTORY)
    assert g["wind"].iloc[0] == old["wind"].iloc[0] and g["wind"].iloc[-1] == 5000.0
    d = live["load"]("icon_seamless")
    assert d.index.is_unique and d.index.max() >= (o + pd.Timedelta(days=8)).tz_localize("UTC")
    pd.testing.assert_frame_equal(d.loc[: f"{nwp.END} 23:00"], nwp.load("icon_seamless"), check_freq=False)

    monkeypatch.setattr(runs, "fetch", lambda day: None)
    with pytest.raises(inputs.LiveError, match="ECMWF"):
        inputs.fetch(o)


def test_issue_is_never_overwritten_and_is_scored_with_every_challenger(tmp_path, monkeypatch):
    import subprocess

    from omie import live
    from omie_v4 import inputs
    from omie_v4 import live as l4

    for a in (["init", "-q"], ["config", "user.name", "t"], ["config", "user.email", "t@example.com"]):
        subprocess.run(["git", "-C", str(tmp_path), *a], check=True)
    o = pd.Timestamp("2026-12-27")
    monkeypatch.setattr(live, "ROOT", tmp_path)
    monkeypatch.setattr(live, "check_deadline", lambda *a, **k: None)
    monkeypatch.setattr(inputs, "fetch", lambda origin: None)
    monkeypatch.setattr(inputs, "hashes", lambda origin: {"ecmwf_run": "x"})
    t = pd.date_range("2026-12-27 23:00", periods=168, freq="h", tz="UTC")
    loc = t.tz_convert(ds.TZ)
    y = 100 + 30 * np.sin(np.arange(168) / 24 * 2 * np.pi) + np.repeat(np.arange(7), 24)
    v1 = pd.DataFrame({"time_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "local_time": loc.astype(str)})
    v1["local_date"], v1["lead"], v1["omip_weekly"] = loc.strftime("%Y-%m-%d"), np.repeat(np.arange(1, 8), 24), 100.0
    for n, off in (("lear", 9), ("dnn", 8), ("combo", 6), ("combo_v2", 5)):
        v1[n] = y + off
    with pytest.raises(live.LiveError):
        l4.issue(str(o.date()), push=False, dry_run=False)  # nothing to build on yet
    v3 = v1.assign(combo_v3=y + 4)
    for f, d in ((v1, "live/omie"), (v3, "live/omie_v3")):
        branch = d.replace("omie_v3", "omie-v3")
        live.commit_live_files(tmp_path, {f"{d}/{o.date()}.csv": f.to_csv(index=False).encode()}, branch, "previous")
    cols = {"combo_v4": y + 2, "ours_v4": y + 3, "pick_v4": "2026-12-28"}
    monkeypatch.setattr(l4, "compute", lambda origin, f: f.drop(columns="time").assign(**cols))
    l4.issue(str(o.date()), push=False, dry_run=False)
    meta = json.loads(l4.l3._read(l4.BRANCH, f"{l4.DIR}/{o.date()}.inputs.json"))
    assert {"omie_v3/v3.py", "omie_v4/v4.py"} <= set(meta["code_sha256"]) and meta["v4_inputs_sha256"]
    with pytest.raises(FileExistsError):
        l4.issue(str(o.date()), push=False, dry_run=False)

    real = ds.load_prices()
    gap = pd.date_range(real.index.max(), t[0], freq="h", inclusive="neither")
    real = pd.concat([real[real.index < t[0]], pd.Series(90.0, index=gap), pd.Series(y, index=t)])
    real = real[~real.index.duplicated()]
    md = l4.score(push=False, prices=real)
    assert "Semanas puntuadas: 1. Semanas de v1 sin v4: 0" in md
    assert "| combo_v4 | 2.00 |" in md and "| combo_v3 | 4.00 |" in md and "| combo | 6.00 |" in md
    assert "Meta v4: **no concluyente**" in md
    assert "Semanas puntuadas: 0" in l4.score(push=False, prices=real[real.index < t[-1]])
