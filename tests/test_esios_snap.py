import pandas as pd

from tools.ops import esios_snap as S

TZ = "Europe/Madrid"


def _fetch(ind, start, end):
    if ind == 603:
        raise RuntimeError("HTTP 500")
    t = pd.date_range(pd.Timestamp(start, tz=TZ), pd.Timestamp(end, tz=TZ) + pd.Timedelta(hours=23), freq="h")
    return pd.DataFrame(
        {
            "time_utc": t.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
            "geo": "Península",
            "value": float(ind),
            "updated": "2026-12-22T09:37:00+01:00",
        }
    )


def test_the_0945_run_keeps_one_vintage_per_target_day_and_never_overwrites_it(tmp_path):
    now = pd.Timestamp("2026-12-22 09:45:03", tz=TZ)
    assert S.extra(now, tmp_path / "e", tmp_path / "v", _fetch) == ["603: HTTP 500"]
    f = tmp_path / "v" / "2026-12-23.csv"
    d = pd.read_csv(f, comment="#")
    assert set(d.indicator) == set(S.EXTRA) - {603} and (d.groupby("indicator").size() == 24).all()
    before = f.read_text()
    S.extra(now + pd.Timedelta(minutes=2), tmp_path / "e", tmp_path / "v", _fetch)
    assert f.read_text() == before


def test_other_runs_do_not_write_a_cut_vintage(tmp_path):
    for hm in ("09:52", "10:45", "09:37"):
        S.extra(pd.Timestamp(f"2026-12-22 {hm}", tz=TZ), tmp_path / "e", tmp_path / "v", _fetch)
    assert not (tmp_path / "v").exists() and len(list((tmp_path / "e").glob("*.csv.gz"))) == 3


def test_a_failing_extra_never_stops_the_base_snapshot(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(S, "extra", lambda now: (_ for _ in ()).throw(OSError("disk")))
    idx = pd.Index(["2026-12-22T00:00Z"], name="time_utc")
    monkeypatch.setattr(
        S.esios, "snap", lambda: (tmp_path / "x.csv", pd.DataFrame({"indicator": 460, "mw": 1.0}, index=idx))
    )
    assert S.main(["--extra"]) == 0
    assert "extra series" in capsys.readouterr().err
