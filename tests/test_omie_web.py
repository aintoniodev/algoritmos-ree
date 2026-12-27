import json
import subprocess

import pandas as pd
import pytest

from tools import omie_web as ow


def _issue(first="2026-12-21", days=7):
    t = pd.date_range(first, periods=24 * days, freq="h", tz=ow.TZ)
    f = pd.DataFrame({"time": t.tz_convert("UTC"), "local_date": t.strftime("%Y-%m-%d")})
    f["time_utc"] = f["time"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    f["combo"], f["combo_lo80"], f["combo_hi80"] = 100.0, 90.0, 110.0
    f["lear"], f["dnn"], f["pick"] = 120.0, 80.0, "2026-12-22"
    f["omip_weekly"] = 90.0
    return f


def _prices(f, by_day):
    return pd.Series([by_day[d] for d in f["local_date"]], index=pd.DatetimeIndex(f["time"]), dtype=float)


DAYS = [f"2026-12-{d}" for d in range(21, 28)]


def test_full_week_scores_error_band_and_pick():
    f = _issue()
    p = _prices(f, dict(zip(DAYS, [120, 105, 130, 125, 100, 50, 40], strict=True)))
    w = ow.week_payload("2026-12-20", {"live/omie": f}, p)
    v1 = w["modelos"]["v1"]
    assert w["completa"] and w["real"]["dia_barato"] == "2026-12-25"
    assert v1["mae_dias"] == [20, 5, 30, 25, 0, 50, 60]
    assert v1["mae"] == pytest.approx(190 / 7, abs=0.01)
    assert v1["en_banda"] == pytest.approx(2 / 7, abs=0.01)
    assert v1["ahorro"] == 11 and v1["captura"] == pytest.approx(11 / 16, abs=0.01)
    assert w["modelos"]["omip"]["mae_dias"] == [30, 15, 40, 35, 10, 40, 50]
    assert w["modelos"]["omip"]["error_media"] == pytest.approx(670 / 7 - 90, abs=0.01)
    assert "v3" not in w["modelos"]
    assert ow.summary([w])["modelos"]["v1"]["semanas"] == 1
    assert not ow.summary([w])["concluyente"]


def test_half_published_day_and_open_week_are_not_scored():
    f = _issue()
    p = _prices(f, dict.fromkeys(DAYS, 110)).iloc[:30]
    w = ow.week_payload("2026-12-20", {"live/omie": f}, p)
    assert w["dias_publicados"] == 1 and not w["completa"]
    assert w["real"]["dias"] == [110] + [None] * 6
    assert w["modelos"]["v1"]["mae"] == 10 and "captura" not in w["modelos"]["v1"]
    assert ow.summary([w])["semanas"] == 0
    json.dumps(w, allow_nan=False)


def test_challenger_with_other_hours_is_rejected():
    f = _issue()
    g = _issue("2026-12-28").rename(columns={"combo": "combo_v3"})
    with pytest.raises(ValueError, match="hours differ"):
        ow.week_payload("2026-12-20", {"live/omie": f, "live/omie_v3": g}, _prices(f, dict.fromkeys(DAYS, 1)))


def test_publish_keeps_one_commit_and_leaves_head_alone(tmp_path, monkeypatch):
    def git(*a):
        return subprocess.run(["git", *a], check=True, capture_output=True, text=True).stdout.strip()

    remote, repo = tmp_path / "remote.git", tmp_path / "repo"
    git("init", "-q", "--bare", str(remote))
    git("init", "-q", str(repo))
    monkeypatch.chdir(repo)
    git("config", "user.name", "t")
    git("config", "user.email", "t@localhost")
    git("commit", "-q", "--allow-empty", "-m", "base")
    head, out = git("rev-parse", "HEAD"), tmp_path / "precio.json"
    for text in ("{}", '{"version":1}'):
        out.write_text(text)
        ow.publish(out, str(remote))
    ref = f"refs/heads/{ow.WEB_BRANCH}"
    assert git("-C", str(remote), "rev-list", "--count", ref) == "1"
    assert git("-C", str(remote), "show", f"{ref}:precio.json") == '{"version":1}'
    assert git("rev-parse", "HEAD") == head and git("status", "--short") == ""
