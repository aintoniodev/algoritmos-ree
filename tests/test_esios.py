import datetime as dt

import pandas as pd

from gridfc import esios, live


def test_without_token_the_esios_snapshot_is_skipped_and_the_issue_goes_on(monkeypatch, tmp_path):
    monkeypatch.delenv("ESIOS_TOKEN", raising=False)
    monkeypatch.setattr(esios, "TOKEN_FILE", tmp_path / "missing")
    monkeypatch.setattr(live, "LIVE", tmp_path)
    assert live.esios_snapshot(dt.date(2026, 12, 15)) is None
    assert not (tmp_path / "esios").exists()


def test_a_failing_esios_call_never_stops_the_issue(monkeypatch, tmp_path):
    monkeypatch.setenv("ESIOS_TOKEN", "x")
    monkeypatch.setattr(live, "LIVE", tmp_path)
    monkeypatch.setattr(esios, "fetch", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("HTTP 403")))
    assert live.esios_snapshot(dt.date(2026, 12, 15)) is None


def test_hourly_keeps_only_complete_hours():
    i = pd.date_range("2026-01-01", periods=8, freq="15min", tz="UTC")
    s = pd.Series(range(8), index=i, dtype=float).drop(i[5])
    h = esios.hourly(s)
    assert h.iloc[0] == 1.5 and pd.isna(h.iloc[1])
