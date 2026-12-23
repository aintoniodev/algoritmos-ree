"""tools/score_midnight.py: which days count, the rule, and REE's snapshots.  Hermetic."""

from __future__ import annotations

import gzip
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from gridfc import esios
from gridfc.data import TZ
from gridfc_midnight import cut, live
from tools import score_midnight as sm

NOW = pd.Timestamp("2027-03-01 12:00", tz=TZ)


def _days(first="2027-01-01", n=31, late=()):
    idx = pd.date_range(first, periods=n).strftime("%Y-%m-%d")
    return pd.DataFrame(
        {"on_time": [d not in late for d in idx], "published": "MID", "notes": "none"}, index=pd.Index(idx, name="day")
    )


def _mae(days, gain, sd=60.0):
    rng = np.random.default_rng(0)
    e = rng.normal(0, sd, len(days))
    e -= e.mean()
    k2 = pd.Series(350.0, index=days.index)
    return pd.DataFrame({"MID": k2 - gain + e, "MIDREE": k2 - gain, "SIMPLE": k2 - 30, "K2 de las 09:50": k2})


@pytest.mark.parametrize(("gain", "word"), [(50, "gana"), (5, "no concluyente"), (-5, "pierde")])
def test_the_rule(gain, word):
    days = _days(n=30)
    txt = sm.report(_mae(days, gain), days, False, NOW)
    assert f"**{word}**" in txt and "Sin veredicto" not in txt


def test_only_the_first_30_on_time_measured_days_decide():
    days = _days(n=40, late=("2027-01-03",))
    D = _mae(days, 50, sd=5)
    D.loc["2027-01-05"] = np.nan  # not measured
    D.iloc[35:, 0] = 9999.0  # after the 30th counted day: must not weigh
    txt = sm.report(D, days, False, NOW)
    assert "medidos: 30. Tarde: 2027-01-03." in txt and "**gana**" in txt
    assert "2027-02-01 |" in txt and "2027-02-02 |" not in txt
    few = sm.report(D, days.iloc[:20], False, NOW)
    assert "pendiente" in few and "faltan 12 días de 30" in few
    assert "**gana**" not in sm.report(D, days, True, NOW)


def test_missing_days_are_listed():
    days = _days(n=5).drop("2027-01-04")
    assert "Sin emisión desde 2027-01-01: 2027-01-04." in sm.report(_mae(days, 50), days, False, NOW)


def test_reserved_weeks_end_when_the_prospective_days_begin():
    assert sm.reserved("2026-12-21") and sm.reserved("2026-12-22")
    assert not sm.reserved("2026-12-20") and not sm.reserved("2026-12-23") and not sm.reserved("2027-01-28")


def test_daily_needs_every_hour():
    idx = pd.date_range(cut.at("2027-01-01", "00:00"), cut.at("2027-01-03", "00:00"), freq="1h", inclusive="left")
    ae = pd.DataFrame({"MID": 1.0}, index=idx)
    ae.iloc[30, 0] = np.nan
    d = sm.daily(ae)["MID"]
    assert d["2027-01-01"] == 1.0 and np.isnan(d["2027-01-02"])


def _issue(f: Path, target: str, issued: str) -> None:
    idx = pd.date_range(cut.at(target, "00:00"), cut.day_end(target), freq="1h", inclusive="left")
    d = pd.DataFrame({c: 25000.0 for c in live.COLUMNS.values()}, index=idx.strftime("%Y-%m-%dT%H:%MZ"))
    d.index.name = "time_utc"
    f.write_text(f"# title\n# issued_at: {issued}\n# published: MID\n# notes: none\n" + d.to_csv())


def test_on_time_is_the_time_of_the_commit(tmp_path, monkeypatch):
    git = lambda *a: subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)  # noqa: E731
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    git("init", "-q")
    for target, when in (("2027-01-01", "2026-12-31T23:54:00+01:00"), ("2027-01-02", "2027-01-02T00:00:00+01:00")):
        _issue(tmp_path / f"{target}.csv", target, "2026-12-31T23:51:00+01:00")
        for k, v in {"NAME": "t", "EMAIL": "t@example.invalid", "DATE": when}.items():
            monkeypatch.setenv(f"GIT_AUTHOR_{k}", v)
            monkeypatch.setenv(f"GIT_COMMITTER_{k}", v)
        git("add", "-A")
        git("commit", "-q", "-m", target)
    F, days = sm.load(tmp_path)
    assert days["on_time"].tolist() == [True, False] and len(F) == 48


def test_ree_snapshot_is_the_last_one_before_midnight(tmp_path):
    for d in ("snaps", "snaps_ext"):
        (tmp_path / d).mkdir()
    for hm, mw in (("2252", 1.0), ("2337", 2.0), ("2352", 3.0)):
        rows = "".join(f"2027-01-0{1 + h // 24}T{h % 24:02d}:{m}Z,460,{mw}\n" for h in range(30) for m in ("00", "30"))
        (tmp_path / "snaps" / f"2027-01-01T{hm}.csv").write_text("# x\ntime_utc,indicator,mw\n" + rows)
    s = sm.snapshot(460, "2027-01-02", tmp_path)
    assert (s == 3.0).all() and s.index[0] == cut.at("2027-01-02", "00:00")
    assert sm.snapshot(460, "2027-01-03", tmp_path) is None and sm.snapshot(2563, "2027-01-02", tmp_path) is None
    with gzip.open(tmp_path / "snaps_ext" / "2027-01-01T2352.csv.gz", "wt") as fh:
        fh.write("indicator,time_utc,geo,value,updated,fetched_at\n")
        fh.write("".join(f"2563,2027-01-02T{h:02d}:00:00Z,Península,20000.0,u,f\n" for h in range(23)))
    y = pd.Series(21000.0, index=pd.date_range("2027-01-01 23:00", periods=24, freq="1h", tz="UTC"))
    e = sm.ree_errors(["2027-01-02"], y, y / 1.05, tmp_path)
    k = pd.read_csv(esios.SCALE, index_col="local_hour")["factor"]
    assert e["REE 2563 (23:52)"].loc[y.index[13]] == pytest.approx(0.0, abs=1e-6)
    assert e["REE 460 (23:52)"].iloc[1] == pytest.approx((20000 - 3) / 20000 * 21000 * k.loc[1])
