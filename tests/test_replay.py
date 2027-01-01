"""tools.replay: hermetic tests (synthetic frames, temp dirs, no data/, no network) and, marked `data`, mutation
checks on the real cache: an injected behaviour change must be caught by `issue` and by the backtest recompute,
while the cached path keeps returning the old numbers."""

from __future__ import annotations

import datetime as dt
import os
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from tools import replay as R

TZ = R.TZ


# ------------------------------------------------------------------ synthetic forecasts
def day_frame(day: str, seed: int = 0) -> pd.DataFrame:
    """A forecast of local day `day` in the committed layout (UTC index, one row per local hour)."""
    start = pd.Timestamp(day, tz=TZ)
    end = pd.Timestamp(start.date() + dt.timedelta(days=1), tz=TZ)
    idx = pd.date_range(start, end, freq="h", inclusive="left").tz_convert("UTC")
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {"gridfc_mw": 30000 + rng.normal(0, 2000, len(idx)), "openstef_mw": 30000 + rng.normal(0, 2000, len(idx))},
        index=idx,
    )


def committed_file(tmp_path: Path, frame: pd.DataFrame, header: dict[str, str]) -> Path:
    f = tmp_path / "committed.csv"
    f.write_text(R.format_forecast_csv(frame, header))
    return f


@pytest.mark.parametrize(("day", "hours"), [("2026-12-15", 24), ("2026-03-29", 23), ("2026-10-25", 25)])
def test_round_trip_matches_and_keeps_every_hour(tmp_path: Path, day: str, hours: int) -> None:
    replay = day_frame(day)
    header, committed = R.read_committed(committed_file(tmp_path, replay, {"issued_at": "x", "weights": "a=1"}))
    assert header == {"issued_at": "x", "weights": "a=1"}
    assert len(committed) == hours
    diffs = R.compare_forecast(replay, committed)
    assert [d.column for d in diffs] == ["gridfc_mw", "openstef_mw"]
    assert all(d.ok and d.hours == hours and d.missing_hours == 0 and d.max_abs_mw <= R.CSV_TOL_MW for d in diffs)


@pytest.mark.parametrize("day", ["2026-03-29", "2026-10-25"])
def test_a_change_beyond_csv_rounding_is_a_mismatch_at_its_hour(tmp_path: Path, day: str) -> None:
    replay = day_frame(day)
    _, committed = R.read_committed(committed_file(tmp_path, replay, {}))
    moved = replay.copy()
    hour = moved.index[5]
    moved.loc[hour, "gridfc_mw"] += 0.3
    gridfc, openstef = R.compare_forecast(moved, committed)
    assert not gridfc.ok and openstef.ok
    assert gridfc.at_local == hour.tz_convert(TZ).strftime("%Y-%m-%d %H:%M%z")
    assert gridfc.max_abs_mw == pytest.approx(0.3, abs=0.051)


def test_differences_within_half_a_csv_unit_match() -> None:
    committed = day_frame("2026-12-15").round(1)
    replay = committed + 0.049
    assert all(d.ok for d in R.compare_forecast(replay, committed))
    assert not all(d.ok for d in R.compare_forecast(committed + 0.051, committed))


def test_missing_extra_and_nan_hours_are_mismatches() -> None:
    committed = day_frame("2026-10-25").round(1)
    short = R.compare_forecast(committed.iloc[:-1], committed)
    assert not short[0].ok and short[0].missing_hours == 1
    extra = pd.concat([committed, day_frame("2026-10-26").iloc[:1]])
    assert not R.compare_forecast(extra, committed)[0].ok
    nan = committed.copy()
    nan.iloc[3, 0] = np.nan
    assert not R.compare_forecast(nan, committed)[0].ok
    assert not R.compare_forecast(committed[["gridfc_mw"]], committed)[1].ok  # openstef column absent


def test_metadata_compared_as_text() -> None:
    header = {k: "v" for k in R.META_KEYS} | {"m9_present": "True", "window_months": "8"}
    meta: dict[str, Any] = {k: "v" for k in R.META_KEYS} | {"m9_present": True, "window_months": 8}
    assert all(m.ok for m in R.compare_meta(meta, header))
    bad = [m.key for m in R.compare_meta(meta | {"weights": "a=0.5;b=0.5"}, header) if not m.ok]
    assert bad == ["weights"]
    moved = meta | {"data_asof": "later", "late": True}
    assert {m.key for m in R.compare_meta(moved, header) if not m.ok} == {"data_asof", "late"}
    kept = R.compare_meta(moved, header, exclude=R.ASOF_KEYS)
    assert all(m.ok for m in kept) and not {m.key for m in kept} & set(R.ASOF_KEYS)


def synthetic_result(gridfc_ok: bool, m9_replay: str, m9_live: str, excluded: tuple[str, ...] = ()) -> R.IssueResult:
    cols = [R.ColumnDiff("gridfc_mw", 24, 0.0 if gridfc_ok else 812.4, "2026-12-16 09:00+0100", 0, gridfc_ok)]
    meta = [R.MetaCheck("m9_present", m9_replay, m9_live)]
    day = dt.date(2026, 12, 16)
    return R.IssueResult(day, pd.Timestamp.now(TZ), cols, meta, R.InputCheck(), 0.0, day_frame(str(day)), {}, excluded)


def test_verdict_names_a_revised_m9_and_states_the_tolerance() -> None:
    revised = R.format_issue(synthetic_result(False, "True", "False"))
    assert "verdict   DIFFERS (probable reason: input revised since issue: m9" in revised
    assert R.TOLERANCE_TEXT in revised and "0.05 MW" in revised and "can still print MATCH" in revised
    bare = R.format_issue(synthetic_result(False, "True", "True"))
    assert "verdict   DIFFERS\n" in bare and "probable reason" not in bare
    assert "probable reason" not in R.format_issue(synthetic_result(True, "True", "False"))  # forecast matched
    note = R.format_issue(synthetic_result(True, "True", "True", R.ASOF_KEYS))
    assert "not compared, --asof given: data_asof, late" in note and "verdict   MATCH" in note


def test_issue_help_states_the_tolerance(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        R.main(["issue", "--help"])
    assert "0.05 MW" in capsys.readouterr().out


def test_default_asof_is_data_asof_then_issued_at() -> None:
    both = {"issued_at": "2026-12-15T09:51:25+01:00", "data_asof": "2026-12-15T09:50:02+01:00"}
    assert R.default_asof(both) == pd.Timestamp("2026-12-15T09:50:02+01:00")
    assert R.default_asof({"issued_at": both["issued_at"]}) == pd.Timestamp(both["issued_at"])


def wx_frame() -> pd.DataFrame:
    idx = day_frame("2026-12-16").index
    return pd.DataFrame({"fc48_temp": np.linspace(5, 15, len(idx)), "obs_temp": np.linspace(4, 14, len(idx))}, idx)


def test_input_check_flags_a_cache_written_before_the_asof_time() -> None:
    asof = pd.Timestamp("2026-12-15 09:50:01", tz=TZ)
    header = {"last_demand_sample": "2026-12-15 08:00:00+01:00", "m9_present": "True"}
    w = wx_frame()
    args = (header["last_demand_sample"], float("nan"), w, w)
    stale = R.check_inputs(header, asof, asof - pd.Timedelta(minutes=25), *args)
    assert stale.missing and "before the as-of time" in stale.missing[0] and not stale.differs
    fresh = R.check_inputs(header, asof, asof + pd.Timedelta(seconds=3), *args)
    assert not fresh.missing and not fresh.differs
    assert R.check_inputs(header, asof, None, *args).missing


def test_input_check_demand_and_weather() -> None:
    asof = pd.Timestamp("2026-12-15 09:50:01", tz=TZ)
    later = asof + pd.Timedelta(hours=1)
    header = {"last_demand_sample": "2026-12-15 08:00:00+01:00"}
    w = wx_frame()
    older = R.check_inputs(header, asof, later, "2026-12-15 07:00:00+01:00", 1.0, w, w)
    assert older.missing and "demand" in older.missing[0]
    lost = w.copy()
    lost.iloc[2, 0] = np.nan
    r = R.check_inputs(header, asof, later, header["last_demand_sample"], 1.0, lost, w)
    assert r.missing and "weather" in r.missing[0]
    revised = w * 1.01
    r = R.check_inputs(header, asof, later, header["last_demand_sample"], 1.0, revised, w)
    assert not r.missing and r.differs
    assert not R.check_inputs(header, asof, later, header["last_demand_sample"], 1.0, w * (1 + 1e-7), w).differs


# ------------------------------------------------------------------ bootstrap
def fake_cache(root: Path) -> Path:
    src = root / "main" / "data"
    for d in R.BOOTSTRAP_DIRS + ("live_models", "nested"):
        (src / d).mkdir(parents=True)
        (src / d / "a.parquet").write_bytes(os.urandom(64))
    (src / "download.log").write_text("x")
    old = time.time() - 86400
    os.utime(src / "ree" / "a.parquet", (old, old))
    return src


def test_bootstrap_copies_what_replays_read_and_keeps_mtimes(tmp_path: Path) -> None:
    src = fake_cache(tmp_path)
    wt = tmp_path / "wt"
    wt.mkdir()
    lines: list[str] = []
    assert R.bootstrap(wt, src, say=lines.append) == R.OK
    dest = wt / "data"
    assert not dest.is_symlink()
    assert sorted(p.name for p in dest.iterdir()) == sorted(R.BOOTSTRAP_DIRS)
    a, b = src / "ree" / "a.parquet", dest / "ree" / "a.parquet"
    assert a.read_bytes() == b.read_bytes() and a.stat().st_mtime_ns == b.stat().st_mtime_ns
    assert not os.path.samefile(a, b)
    assert any("copied" in s for s in lines) and any("live_models" in s for s in lines)
    assert not list(wt.glob(".data.*"))


def test_bootstrap_existing_data_is_kept_unless_refresh(tmp_path: Path) -> None:
    src = fake_cache(tmp_path)
    wt = tmp_path / "wt"
    (wt / "data" / "ree").mkdir(parents=True)
    (wt / "data" / "ree" / "old.parquet").write_text("old")
    (wt / "data" / "nested").mkdir()
    lines: list[str] = []
    assert R.bootstrap(wt, src, say=lines.append) == R.OK
    assert "already exists" in lines[0] and (wt / "data" / "ree" / "old.parquet").exists()
    assert R.bootstrap(wt, src, refresh=True, say=lines.append) == R.OK
    assert not (wt / "data" / "ree" / "old.parquet").exists() and (wt / "data" / "ree" / "a.parquet").exists()
    assert (wt / "data" / "nested").is_dir()  # what bootstrap does not copy is left alone
    assert (src / "ree" / "a.parquet").exists()  # source untouched


def test_bootstrap_refuses(tmp_path: Path) -> None:
    src = fake_cache(tmp_path)
    with pytest.raises(R.CannotRun, match="same directory"):
        R.bootstrap(src.parent, src)
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "data").symlink_to(src)
    with pytest.raises(R.CannotRun, match="symlink"):
        R.bootstrap(wt, src, refresh=True)
    (wt / "data").unlink()
    with pytest.raises(R.CannotRun, match="not a directory"):
        R.bootstrap(wt, tmp_path / "nowhere")
    (tmp_path / "empty").mkdir()
    with pytest.raises(R.CannotRun, match="not a gridfc cache"):
        R.bootstrap(wt, tmp_path / "empty")
    with pytest.raises(R.CannotRun, match="nested"):
        R.bootstrap(src / "ree", src)
    assert not (wt / "data").exists()


def test_bootstrap_cli_reports_refusal_with_exit_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = fake_cache(tmp_path)
    assert R.main(["bootstrap", "--from", str(src)], root=src.parent) == R.CANNOT
    assert "bootstrap COULD NOT RUN (refused)" in capsys.readouterr().out


def test_default_source_is_the_first_worktree() -> None:
    src = R.default_source(R.ROOT)
    assert src.name == "data" and src.parent.is_dir()


# ------------------------------------------------------------------ exit codes without data
def test_issue_without_data_dir_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert R.main(["issue", "2026-12-15"], root=tmp_path) == R.CANNOT
    out = capsys.readouterr().out
    assert "COULD NOT RUN (no data)" in out and "bootstrap" in out


def test_issue_without_committed_file_exits_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for d in R.BOOTSTRAP_DIRS:
        (tmp_path / "data" / d).mkdir(parents=True)
    (tmp_path / "live").mkdir()
    assert R.main(["issue", "2026-12-15"], root=tmp_path) == R.CANNOT
    assert "COULD NOT RUN (no committed file)" in capsys.readouterr().out
    assert R.main(["issue", "--all"], root=tmp_path) == R.CANNOT


def test_backtest_and_baseline_without_data_exit_2(tmp_path: Path) -> None:
    assert R.main(["backtest"], root=tmp_path) == R.CANNOT
    assert R.main(["baseline"], root=tmp_path) == R.CANNOT


def test_every_command_refuses_a_symlinked_data_dir(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = fake_cache(tmp_path)
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "data").symlink_to(src)
    for argv in (["issue", "2026-12-15"], ["backtest"], ["baseline"]):
        assert R.main(argv, root=wt) == R.CANNOT
        out = capsys.readouterr().out
        assert "COULD NOT RUN (refused)" in out and "symlink" in out and "bootstrap" in out, argv
    (wt / "data").unlink()
    (wt / "data").mkdir()
    for d in R.BOOTSTRAP_DIRS:
        (wt / "data" / d).mkdir()
    (wt / "data" / "preds").rmdir()
    (wt / "data" / "preds").symlink_to(src / "preds")
    for argv in (["issue", "2026-12-15"], ["backtest"], ["baseline"]):
        assert R.main(argv, root=wt) == R.CANNOT
        assert "symlinked preds" in capsys.readouterr().out, argv
    assert sorted(p.name for p in (src / "preds").iterdir()) == ["a.parquet"]  # nothing written through


def test_temp_preds_redirects_writes_and_restores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from gridfc import eval as ev

    canon = tmp_path / "preds"
    for n, m in [("ridge_v2", "2026-09"), ("ridge_v2", "2026-10")]:
        (canon / n).mkdir(parents=True, exist_ok=True)
        (canon / n / f"{m}.parquet").write_text(m)
    monkeypatch.setattr(ev, "PRED", canon)
    with R.temp_preds({("ridge_v2", "2026-10")}) as copy:
        assert ev.PRED == copy and copy != canon
        assert not (copy / "ridge_v2" / "2026-10.parquet").exists() and (copy / "ridge_v2" / "2026-09.parquet").exists()
        (copy / "ridge_v2" / "2026-10.parquet").write_text("recomputed")
    assert ev.PRED == canon and not copy.exists()
    assert (canon / "ridge_v2" / "2026-10.parquet").read_text() == "2026-10"


def test_replay_never_writes_under_live(tmp_path: Path) -> None:
    f = day_frame("2026-12-15")
    r = R.IssueResult(dt.date(2026, 12, 15), pd.Timestamp.now(TZ), [], [], R.InputCheck(), 0.0, f, {})
    with pytest.raises(R.CannotRun, match="under live"):
        R._write_replay_csv(r, tmp_path / "live" / "2026-12-15.csv", tmp_path)
    R._write_replay_csv(r, tmp_path / "out.csv", tmp_path)
    assert "NOT an issued forecast" in (tmp_path / "out.csv").read_text()


def test_no_network_blocks_http_and_tcp_and_restores() -> None:
    import socket

    import requests

    with R.no_network():
        with pytest.raises(R.NetworkBlocked):
            requests.get("http://127.0.0.1:9/")
        with pytest.raises(R.NetworkBlocked), socket.socket() as s:
            s.connect(("127.0.0.1", 9))
    assert requests.sessions.Session.request.__name__ == "request"
    assert not issubclass(R.NetworkBlocked, requests.RequestException)  # gridfc retries those, with sleeps


# ------------------------------------------------------------------ baseline file and tolerance
def test_baseline_round_trip_and_tolerance() -> None:
    s = R.Score("nested", "2026-10", 745, 745, 408.0862, 29032.3507, "L=4 a=0.5;b=0.5")
    base = R.parse_baseline(R.format_baseline([s], ["made by a test"]))
    assert base == {("nested", "2026-10"): s}
    near = R.Score(s.model, s.month, s.rows, s.n_scored, s.mae_mw + R.BACKTEST_TOL_MW / 2, s.mean_mw, s.note)
    far = R.Score(s.model, s.month, s.rows, s.n_scored, s.mae_mw, s.mean_mw + 2 * R.BACKTEST_TOL_MW, s.note)
    rows = R.Score(s.model, s.month, 744, s.n_scored, s.mae_mw, s.mean_mw, s.note)
    other = R.Score("ridge_v2", "2026-10", 1, 1, 1.0, 1.0)
    checks = R.compare_scores([near, far, rows, other], base)
    assert [c.ok for c in checks] == [True, False, False, False] and checks[3].base is None


def test_committed_baseline_parses() -> None:
    base = R.parse_baseline(R.BASELINE_FILE.read_text())
    assert {m for m, _ in base} >= {"adapt_v2", "day_mlp", "gbm_reg", R.NESTED}
    assert all((R.NESTED, m) in base for m in R.DEFAULT_MONTHS)
    assert R.BASELINE_FILE.read_text().startswith("# ") and "produced by" in R.BASELINE_FILE.read_text()


# ------------------------------------------------------------------ map
def test_map_matches_the_code() -> None:
    assert R.validate_map() == []


def test_map_flags_frozen_artifact_writers_as_dangerous() -> None:
    frozen = ("intraday_coef.json", "intraday_rich.json", "esios_scale.csv")
    for e in R.MAP:
        if any(p.startswith(frozen) for p, _ in e.writes):
            assert e.danger.startswith("DANGEROUS"), e.command
    assert {e.target for e in R.MAP if e.danger.startswith("DANGEROUS")} == {
        "gridfc.live:main",
        "gridfc.esios:backtest",
        "gridfc_intraday.live:main",
        "gridfc_intraday.live_r3:main",
        "gridfc_intraday.backtest:main",
        "research/intraday_rich_exp.py",
        "tools.ops.live_run:main",
        "tools.ops.job:main",
        "install-cron.sh",
        "install-intraday.sh",
        "install-intraday-rich.sh",
        "install-intraday-r3.sh",
        "gridfc_midnight.live:main",
        "install-midnight.sh",
        "install-report.sh",
        "install-reserve.sh",
        "tools.ops.reserve:main",
        "tools.frozen:main",
    }
    installers = [e for e in R.MAP if e.target.startswith("install-")]
    assert len(installers) == 7 and all("--render" in e.flags and "production timers" in e.danger for e in installers)
    text = R.format_map()
    for name in ("gridfc_intraday.live", "tools.replay backtest", "tools.ops.live_run", "tools/ops/alert.py"):
        assert name in text
    for name in ("tools.ops.migrate_checkout", "make check", "make check-full", "tools.frozen", "--render"):
        assert name in text


def test_map_validation_catches_stale_entries() -> None:
    stale = R.Entry("x", "", "gridfc.live:no_such_function", (), (), False, False)
    bad_flag = R.Entry("y", "", "gridfc.live:main", (), (), False, False, flags=("--no-such-flag",))
    bad_path = R.Entry("z", "", "gridfc.live:main", (("data/elsewhere", "gridfc.live:LIVE"),), (), False, False)
    bad_file = R.Entry("w", "", "gridfc.live:main", (("no_such_file.json", None),), (), False, False)
    no_script = R.Entry("v", "", "install-nothing.sh", (), (), False, False)
    script_flag = R.Entry("u", "", "install-cron.sh", (), (), False, False, flags=("--no-such-flag",))
    assert len(R.validate_map([stale, bad_flag, bad_path, bad_file, no_script, script_flag])) == 6


def test_map_table_parses_commands_that_contain_bars() -> None:
    (e,) = R.parse_map("cmd A | --b | purpose | mod:f | x @m:P; y | | net | DANGEROUS: z | --b")
    assert (e.command, e.purpose, e.target, e.net, e.git, e.danger, e.flags) == (
        "cmd A | --b",
        "purpose",
        "mod:f",
        True,
        False,
        "DANGEROUS: z",
        ("--b",),
    )
    assert e.reads == (("x", "m:P"), ("y", None)) and e.writes == ()


# ------------------------------------------------------------------ data: mutation checks
def _shift_temp() -> None:
    """Behaviour change for the backtest mutation: every model sees temperatures 0.5 C warmer.  Module-level so
    that it can be sent to the spawned fitting processes."""
    from gridfc import models

    orig = models.build_features

    def shifted(ds: Any, cfg: Any) -> pd.DataFrame:
        f = orig(ds, cfg).copy()
        if "temp" in f:
            f["temp"] = f["temp"] + 0.5
        return f

    models.build_features = shifted


@pytest.fixture
def reuse_prefit(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The second issue of the same day reuses the first one's fitted models (same dataset object), so the
    mutated replay costs a prediction, not a refit.  Predictions run in this process, where the mutation is."""
    from gridfc import eval as ev

    orig: Callable[..., list] = ev.prefit_live
    fitted: dict = {}

    def prefit(names: list, month: pd.Period, ds: Any, workers: int = 4) -> list:
        if fitted:
            ev._PREFIT.update(fitted)
            return list(names)
        out = orig(names, month, ds, workers)
        fitted.update(ev._PREFIT)
        return out

    monkeypatch.setattr(ev, "prefit_live", prefit)
    yield


@pytest.mark.data
def test_issue_matches_then_catches_an_injected_change(
    reuse_prefit: None, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from gridfc import models

    day = dt.date(2026, 12, 15)
    r = R.replay_issue(day)
    assert r.inputs_ok and r.ok, R.format_issue(r)
    orig = models.GBM.predict
    monkeypatch.setattr(models.GBM, "predict", lambda self, *a, **k: orig(self, *a, **k) * (1 + 1e-4))
    m = R.replay_issue(day)
    assert not m.ok
    gridfc, openstef = m.columns
    assert not gridfc.ok and gridfc.max_abs_mw > R.CSV_TOL_MW and openstef.ok
    with capsys.disabled():
        print("\n" + R.format_issue(r) + "\n--- GBM.predict x (1 + 1e-4) ---\n" + R.format_issue(m))


@pytest.mark.data
def test_backtest_recompute_catches_a_change_the_cache_hides(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from gridfc import eval as ev
    from gridfc.dataset import load_dataset

    base = R.parse_baseline(R.BASELINE_FILE.read_text())
    month = "2026-10"
    run = R.recompute(["ridge_v2", "adapt_v2"], [month], patch=_shift_temp, say=lambda s: None)
    checks = R.compare_scores(run.scores, base)
    assert {c.fresh.model for c in checks} == {"ridge_v2", "adapt_v2"}
    assert not any(c.ok for c in checks), R.format_checks(checks)

    from gridfc import models

    monkeypatch.setattr(models, "build_features", models.build_features)  # restored after the test
    _shift_temp()  # the same change in this process, where the cached path runs
    canon = Path(ev.PRED)
    before = {f: f.stat().st_mtime_ns for f in (canon / "ridge_v2").glob("*.parquet")}
    ds = load_dataset()
    cached = ev.month_preds("ridge_v2", pd.Period(month, "M"), ds, allow_test=True)
    s = R.score_month(ds, "ridge_v2", pd.Period(month, "M"), cached)
    assert s == base[("ridge_v2", month)]
    assert {f: f.stat().st_mtime_ns for f in (canon / "ridge_v2").glob("*.parquet")} == before
    with capsys.disabled():
        print("\n" + R.format_checks(checks) + f"\ncached path with the same change: ridge_v2 {month} MAE {s.mae_mw}")
