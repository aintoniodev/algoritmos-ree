import datetime as dt
import json
import subprocess
import threading
import time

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


def _with_week_before(p, price):
    """The same prices with the seven days before them at `price`, which is what copying last week predicts."""
    return pd.concat([pd.Series(price, index=p.index - pd.Timedelta(days=7), dtype=float), p])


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
        ow.publish(out, {"2026-12-21": {"h": 1.2345}}, str(remote))
    ref = f"refs/heads/{ow.WEB_BRANCH}"
    assert git("-C", str(remote), "rev-list", "--count", ref) == "1"
    assert git("-C", str(remote), "show", f"{ref}:precio.json") == '{"version":1}'
    assert json.loads(git("-C", str(remote), "show", f"{ref}:omie.json")) == {"2026-12-21": {"h": 1.2345}}
    assert git("rev-parse", "HEAD") == head and git("status", "--short") == ""


D1, D2, D3 = (dt.date(2026, 12, d) for d in (21, 22, 23))


def _day(day, price):
    t = pd.date_range(str(day), periods=24, freq="h", tz=ow.TZ).tz_convert("UTC")
    return pd.Series(price, index=t, dtype=float)


def _saved(day, price):
    return {str(day): {t.isoformat(): v for t, v in _day(day, price).items()}}


def test_only_missing_days_are_fetched_and_kept_exactly(monkeypatch):
    asked = []
    monkeypatch.setattr(ow.od, "fetch_omie_day", lambda d: (asked.append(d), (_day(d, 50.12345), "omie_daily"))[1])
    prices, save = ow.fetch_prices([D1, D2], _saved(D1, 40.0), D2)
    assert asked == [D2]
    pd.testing.assert_series_equal(prices, pd.concat([_day(D1, 40.0), _day(D2, 50.12345)]), check_freq=False)
    again, _ = ow.fetch_prices([D1, D2], json.loads(json.dumps(save)), D2)
    assert asked == [D2]
    pd.testing.assert_series_equal(again, prices, check_freq=False)


def test_slow_or_broken_omie_does_not_stop_the_page(monkeypatch, capsys):
    release = threading.Event()

    def fetch(d):
        if d == D2:
            raise ValueError("cut file")
        release.wait(30)
        return None, None

    monkeypatch.setattr(ow.od, "fetch_omie_day", fetch)
    start = time.monotonic()
    prices, save = ow.fetch_prices([D1, D2, D3], _saved(D1, 40.0), D3, budget=0.3)
    release.set()
    assert time.monotonic() - start < 5
    assert len(prices) == 24 and list(save) == [str(D1)]
    out = capsys.readouterr().out
    assert "2026-12-22: ValueError: cut file" in out and "2026-12-23: no answer" in out


def test_fallback_prices_are_shown_but_asked_again(monkeypatch):
    monkeypatch.setattr(ow.od, "fetch_omie_day", lambda d: (_day(d, 60.0), "energy_charts"))
    prices, save = ow.fetch_prices([D1, D2], _saved(D1, 40.0), D2)
    assert len(prices) == 48 and list(save) == [str(D1)]


def test_without_saved_prices_a_missing_past_day_keeps_the_old_page(monkeypatch):
    monkeypatch.setattr(ow.od, "fetch_omie_day", lambda d: (None, None) if d == D2 else (_day(d, 1.0), "omie_daily"))
    with pytest.raises(RuntimeError, match="keeping the page"):
        ow.fetch_prices([D1, D2], {}, D2)
    assert len(ow.fetch_prices([D1, D2], {}, D1)[0]) == 24  # tomorrow not published yet is normal


WEEK = dict(zip(DAYS, [120, 105, 130, 125, 100, 50, 40], strict=True))


def test_relative_mae_is_one_for_the_copy_and_matches_the_official_metric():
    f = _issue()
    p = _with_week_before(_prices(f, WEEK), 90.0)
    m = ow.week_payload("2026-12-20", {"live/omie": f}, p)["modelos"]
    assert m["copia"]["rmae"] == 1
    naive_mae = sum(abs(v - 90) for v in WEEK.values()) / 7
    assert m["v1"]["rmae"] == pytest.approx(190 / 7 / naive_mae, abs=0.006)


@pytest.mark.parametrize("monday", ["2026-12-21", "2026-10-26", "2027-03-29", "2026-10-19", "2027-03-22"])
def test_copied_week_is_the_official_one_around_clock_changes(monday):
    from omie.metrics import _naive_prices

    start = pd.Timestamp(monday, tz=ow.TZ)
    t = pd.date_range(start - pd.Timedelta(days=9), start + pd.Timedelta(days=9), freq="h").tz_convert("UTC")
    prices = pd.Series(range(len(t)), index=t, dtype=float)
    week = pd.Series(pd.date_range(start, start + pd.DateOffset(days=7), freq="h", inclusive="left").tz_convert("UTC"))
    official = _naive_prices(prices, pd.DatetimeIndex(week)).to_numpy()
    assert ow.copy_last_week(prices, week).tolist() == official.tolist()


def test_without_the_week_before_there_is_no_copy_and_no_relative_error():
    f = _issue()
    m = ow.week_payload("2026-12-20", {"live/omie": f}, _prices(f, WEEK))["modelos"]
    assert "copia" not in m and m["v1"]["rmae"] is None and m["v1"]["mae"] is not None


def test_value_is_all_for_the_cheapest_day_and_negative_for_a_dear_one():
    f = _issue()
    f["combo"] = [0.0 if d == "2026-12-27" else 100.0 for d in f["local_date"]]
    f["lear"] = [10.0 if d == "2026-12-23" else 100.0 for d in f["local_date"]]
    f["pick"] = "2026-12-25"
    m = ow.week_payload("2026-12-20", {"live/omie": f}, _prices(f, WEEK))["modelos"]
    assert m["v1"]["captura"] == 1
    assert m["lear"]["dia_barato"] == "2026-12-23"  # the rule of the official pick, Monday to Friday only
    assert m["lear"]["ahorro"] == 116 - 130 and m["lear"]["captura"] < 0


def test_interval_score_cannot_be_won_with_a_huge_band():
    y = pd.Series([100.0, 100.0, 100.0, 125.0])
    good = ow.interval_score(y, y * 0 + 90, y * 0 + 110)
    assert good.tolist() == [20, 20, 20, 20 + 10 * 15]
    huge = ow.interval_score(y, y * 0 - 1000, y * 0 + 1000)
    assert huge.mean() > good.mean()


def _week(**mae):
    return {"modelos": {k: {"mae": v} for k, v in mae.items()}}


def test_relative_skill_ignores_weeks_a_model_did_not_forecast():
    shared = [_week(v1=20, v4=10, lear=40)]
    assert ow.relative_skill(shared) == {"v1": 1.0, "v4": 0.35, "lear": 2.83}
    # A dreadful week before v4 existed: v1 and LEAR err the same, v4 neither gains nor loses against them.
    later = ow.relative_skill([_week(v1=200, lear=400), *shared])
    assert later == ow.relative_skill(shared)
    hard = ow.relative_skill([_week(v1=400, lear=200), *shared])
    assert hard["v4"] == 0.35 and hard["v1"] > hard["lear"]


def test_summary_joins_value_band_and_relative_error():
    f = _issue()
    w = ow.week_payload("2026-12-20", {"live/omie": f}, _with_week_before(_prices(f, WEEK), 90.0))
    s = ow.summary([w, w])["modelos"]
    for key in ("rmae", "ahorro", "captura", "en_banda", "ancho_banda", "nota_banda"):
        assert s["v1"][key] == pytest.approx(w["modelos"]["v1"][key], abs=0.011), key
    assert s["copia"]["rmae"] == 1 and "relativo" not in s["omip"] and "nota_banda" not in s["lear"]
