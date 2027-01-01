"""Production plumbing around the frozen packages: the rendered systemd units, the failure alert and the day-ahead
wrapper (tools/ops).  Hermetic: units are rendered into tmp_path, git runs against temporary repositories."""

from __future__ import annotations

import datetime as dt
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tools.ops import live_run

REPO = Path(__file__).resolve().parent.parent
INSTALLERS = (
    "install-cron.sh",
    "install-intraday.sh",
    "install-intraday-rich.sh",
    "install-intraday-r3.sh",
    "install-midnight.sh",
    "install-report.sh",
    "install-reserve.sh",
)
SYSTEM_DIRS = {"/usr/local/bin", "/usr/bin", "/bin"}
EXPECTED = {
    "gridfc-live.service",
    "gridfc-live.timer",
    "gridfc-live-prepare.service",
    "gridfc-live-prepare.timer",
    "gridfc-esios-snap.service",
    "gridfc-esios-snap.timer",
    "gridfc-intraday.service",
    "gridfc-intraday.timer",
    "gridfc-intraday-rich.service",
    "gridfc-intraday-rich.timer",
    "gridfc-intraday-r3.service",
    "gridfc-intraday-r3.timer",
    "gridfc-intraday-r3-prepare.service",
    "gridfc-intraday-r3-prepare.timer",
    "gridfc-midnight.service",
    "gridfc-midnight.timer",
    "gridfc-midnight-prepare.service",
    "gridfc-midnight-prepare.timer",
    "gridfc-report.service",
    "gridfc-report.timer",
    "gridfc-report-preflight.service",
    "gridfc-report-preflight.timer",
    "gridfc-web.service",
    "gridfc-web.timer",
    "gridfc-reserve.service",
    "gridfc-reserve.timer",
    "gridfc-reserve-prepare.service",
    "gridfc-reserve-prepare.timer",
    "gridfc-alert@.service",
    "gridfc-live.crontab",
}


# ------------------------------------------------------------------ rendered units
def _fakebin(tmp: Path) -> Path:
    b = tmp / "fakebin"
    b.mkdir()
    for name in ("uv", "gh"):
        (b / name).write_text("#!/bin/sh\nexit 0\n")
        (b / name).chmod(0o755)
    return b


def _render(tmp: Path, checkout: Path | None = None) -> tuple[Path, Path, Path]:
    """Render every installer into tmp/units with a polluted PATH and a temporary HOME (kept if it exists)."""
    home, out, bogus = tmp / "home", tmp / "units", tmp / "rm-guard" / "0123abcd"
    home.mkdir(exist_ok=True)
    bogus.mkdir(parents=True)
    env = {"HOME": str(home), "PATH": f"{bogus}:{_fakebin(tmp)}:/usr/bin:/bin", "USER": "nobody"}
    if checkout:
        env["GRIDFC_CHECKOUT"] = str(checkout)
    for script in INSTALLERS:
        r = subprocess.run(
            ["bash", str(REPO / script), "--render", str(out)], env=env, capture_output=True, text=True, check=False
        )
        assert r.returncode == 0, r.stderr
    return out, home, bogus


def _keys(path: Path) -> dict[str, list[str]]:
    keys: dict[str, list[str]] = {}
    for line in path.read_text().splitlines():
        if "=" in line and not line.startswith("["):
            k, v = line.split("=", 1)
            keys.setdefault(k, []).append(v)
    return keys


def test_rendered_units_keep_the_invariants(tmp_path: Path) -> None:
    out, home, bogus = _render(tmp_path)
    assert {p.name for p in out.iterdir()} == EXPECTED
    assert not any(home.iterdir()), "render mode must not touch HOME (units, worktrees, crontab)"
    fakebin = str(tmp_path / "fakebin")
    for svc in out.glob("*.service"):
        k = _keys(svc)
        assert k["TimeoutStartSec"], svc.name
        assert k["WorkingDirectory"] == [str(REPO)], svc.name
        if svc.name == "gridfc-alert@.service":
            assert "OnFailure" not in k, "the alert unit must not alert on itself"
        else:
            assert k["OnFailure"] == ["gridfc-alert@%n.service"], svc.name
        (path,) = [v.removeprefix("PATH=") for v in k["Environment"] if v.startswith("PATH=")]
        assert str(bogus) not in svc.read_text(), svc.name
        assert set(path.split(":")) <= SYSTEM_DIRS | {fakebin}, path
        assert path.split(":")[0] == fakebin, "uv's directory comes first"
    for tmr in out.glob("*.timer"):
        k = _keys(tmr)
        assert all(v.endswith(" Europe/Madrid") for v in k["OnCalendar"]), tmr.name
        assert k["Persistent"] == ["false"], tmr.name
        assert (out / tmr.name.replace(".timer", ".service")).exists()
    live = _keys(out / "gridfc-live.service")["ExecStart"][0]
    assert live.startswith("/usr/bin/flock -n /tmp/gridfc-live.lock") and live.endswith("-m tools.ops.live_run")
    assert _keys(out / "gridfc-live-prepare.service")["ExecStart"][0].endswith("-m tools.ops.live_run --prepare")
    assert _keys(out / "gridfc-live.timer")["OnCalendar"] == ["*-*-* 09:50:00 Europe/Madrid"]
    assert _keys(out / "gridfc-live-prepare.timer")["OnCalendar"] == ["*-*-* 09:25:00 Europe/Madrid"]
    assert _keys(out / "gridfc-live.service")["StandardOutput"] == [f"append:{REPO}/live/cron.log"]
    cron = (out / "gridfc-live.crontab").read_text()
    assert "tools.ops.live_run" in cron and "tools/ops/alert.py" in cron and str(bogus) not in cron
    alert = _keys(out / "gridfc-alert@.service")["ExecStart"][0]
    assert alert.split()[0] in {f"{d}/python3" for d in SYSTEM_DIRS}, "the alert runs with the system python3"


def test_midnight_units_yield_to_the_other_2350_jobs(tmp_path: Path) -> None:
    out, _, _ = _render(tmp_path)
    issue, prepare = _keys(out / "gridfc-midnight.service"), _keys(out / "gridfc-midnight-prepare.service")
    for k in (issue, prepare):
        assert k["Nice"] == ["19"] and k["IOSchedulingClass"] == ["idle"]
        assert any("OMP_NUM_THREADS=2" in e for e in k["Environment"])
    locks = {k["ExecStart"][0].split()[2] for k in (issue, prepare)}
    others = {_keys(p)["ExecStart"][0].split()[2] for p in out.glob("*.service") if "midnight" not in p.name}
    assert len(locks) == 2 and not locks & others, "a late preparation or another job must not block the issue"
    assert issue["ExecStart"][0].endswith("-m tools.ops.job gridfc_midnight.live")
    assert prepare["ExecStart"][0].endswith("-m tools.ops.job gridfc_midnight.live --prepare")
    assert _keys(out / "gridfc-midnight.timer")["OnCalendar"] == ["*-*-* 23:50:00 Europe/Madrid"]
    assert _keys(out / "gridfc-midnight-prepare.timer")["OnCalendar"] == [
        f"*-*-* {t}:00 Europe/Madrid" for t in ("13:20", "21:20", "23:20")
    ]


def test_unit_path_prefers_tool_dirs_that_survive_upgrades(tmp_path: Path) -> None:
    """The mise shims and ~/.local/bin, not the versioned directory uv or gh resolves to today (fakebin here)."""
    home = tmp_path / "home"
    shims, local = home / ".local" / "share" / "mise" / "shims", home / ".local" / "bin"
    for d, tools in ((shims, ("uv",)), (local, ("uv", "gh"))):
        d.mkdir(parents=True)
        for t in tools:
            (d / t).write_text("#!/bin/sh\nexit 0\n")
            (d / t).chmod(0o755)
    out, _, _ = _render(tmp_path)
    stable = f"{shims}:{local}:/usr/local/bin:/usr/bin:/bin"
    for svc in out.glob("*.service"):
        assert f"PATH={stable}" in _keys(svc)["Environment"], svc.name
        assert str(tmp_path / "fakebin") not in svc.read_text(), svc.name
    assert _keys(out / "gridfc-live.service")["ExecStart"][0].split()[3] == f"{shims}/uv"
    # gh only in a versioned directory: that directory is added, as a last resort, unless the system dirs have gh
    # (CI runners ship /usr/bin/gh).
    (local / "gh").unlink()
    shutil.rmtree(out)
    shutil.rmtree(tmp_path / "rm-guard")
    shutil.rmtree(tmp_path / "fakebin")
    out, _, _ = _render(tmp_path)
    (path,) = [v for v in _keys(out / "gridfc-live.service")["Environment"] if v.startswith("PATH=")]
    system_gh = any(Path(d, "gh").exists() for d in ("/usr/local/bin", "/usr/bin", "/bin"))
    assert path == (f"PATH={stable}" if system_gh else f"PATH={tmp_path / 'fakebin'}:{stable}")


def test_render_targets_a_dedicated_checkout(tmp_path: Path) -> None:
    checkout = tmp_path / "prod"
    checkout.mkdir()
    out, _, _ = _render(tmp_path, checkout)
    for svc in out.glob("*.service"):
        assert _keys(svc)["WorkingDirectory"] == [str(checkout)], svc.name
    assert _keys(out / "gridfc-intraday.service")["StandardOutput"] == [f"append:{checkout}/live/intraday.log"]


def test_retired_core_installer_refuses_to_install(tmp_path: Path) -> None:
    """PREREG-4 retired the core intraday model: installing its timer is refused before anything is written."""
    home = tmp_path / "home"
    home.mkdir()
    env = {"HOME": str(home), "PATH": f"{_fakebin(tmp_path)}:/usr/bin:/bin", "USER": "nobody"}
    r = subprocess.run(
        ["bash", str(REPO / "install-intraday.sh")], env=env, capture_output=True, text=True, check=False
    )
    assert r.returncode == 1 and "retired" in r.stderr
    assert not list(home.rglob("*.service")) and not list(home.rglob("*.timer")) and not (home / ".local").exists()


@pytest.mark.skipif(shutil.which("systemd-analyze") is None, reason="systemd-analyze is not installed")
def test_rendered_units_pass_systemd_analyze_verify(tmp_path: Path) -> None:
    out, home, _ = _render(tmp_path)
    units = sorted(str(p) for p in out.iterdir() if p.suffix in (".service", ".timer") and "@" not in p.name)
    instance = tmp_path / "gridfc-alert@gridfc-live.service.service"  # a template is verified through an instance
    shutil.copy(out / "gridfc-alert@.service", instance)
    units.append(str(instance))
    env = {**os.environ, "HOME": str(home), "SYSTEMD_UNIT_PATH": f"{out}:"}
    r = subprocess.run(
        ["systemd-analyze", "--user", "verify", *units], env=env, capture_output=True, text=True, check=False
    )
    assert r.returncode == 0, r.stdout + r.stderr


# ------------------------------------------------------------------ alert
def _alert_env(tmp: Path) -> tuple[Path, dict[str, str], Path]:
    """A copy of alert.py in its own tree (so live/alerts.log is under tmp), a temporary HOME, fake notify-send."""
    root, home, bin_ = tmp / "checkout", tmp / "home", tmp / "bin"
    (root / "tools" / "ops").mkdir(parents=True)
    shutil.copy(REPO / "tools" / "ops" / "alert.py", root / "tools" / "ops" / "alert.py")
    bin_.mkdir()
    home.mkdir()
    calls = tmp / "calls"
    (bin_ / "notify-send").write_text(f'#!/bin/sh\necho "notify-send $*" >> {calls}\n')
    (bin_ / "notify-send").chmod(0o755)
    env = {"HOME": str(home), "PATH": f"{bin_}:/usr/bin:/bin", "DBUS_SESSION_BUS_ADDRESS": "unix:path=/nonexistent"}
    return root, env, calls


def _alert(root: Path, env: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", str(root / "tools" / "ops" / "alert.py"), *args],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_alert_logs_notifies_and_runs_the_hook(tmp_path: Path) -> None:
    root, env, calls = _alert_env(tmp_path)
    log = tmp_path / "cron.log"
    log.write_text("".join(f"line {i}\n" for i in range(20)) + "Traceback: boom\n")
    hook = Path(env["HOME"]) / ".config" / "gridfc" / "on-failure"
    hook.parent.mkdir(parents=True)
    hook.write_text(f'#!/bin/sh\necho "hook $1" >> {calls}\n')
    hook.chmod(0o755)
    r = _alert(root, env, "gridfc-live.service", str(log))
    assert r.returncode == 0, r.stderr
    (line,) = (root / "live" / "alerts.log").read_text().splitlines()
    assert "gridfc-live.service failed" in line and "Traceback: boom" in line and "line 0 " not in line
    got = calls.read_text()
    assert "notify-send -u critical" in got and "gridfc-live.service failed" in got
    assert "hook gridfc-live.service" in got


def test_alert_finds_the_log_from_the_unit_file(tmp_path: Path) -> None:
    root, env, _ = _alert_env(tmp_path)
    log, unit = tmp_path / "intraday.log", tmp_path / "gridfc-intraday.service"
    log.write_text("ConnectionError: REE down\n")
    unit.write_text(f"[Service]\nStandardOutput=append:{log}\n")
    systemctl = Path(env["PATH"].split(":")[0]) / "systemctl"
    systemctl.write_text(f"#!/bin/sh\necho {unit}\n")
    systemctl.chmod(0o755)
    assert _alert(root, env, "gridfc-intraday.service").returncode == 0
    assert "ConnectionError: REE down" in (root / "live" / "alerts.log").read_text()


def test_alert_never_fails_and_never_recurses(tmp_path: Path) -> None:
    root, env, calls = _alert_env(tmp_path)
    (root / "live").write_text("a file where the directory should be")
    env["PATH"] = "/nonexistent"
    r = _alert(root, env, "gridfc-live.service", str(tmp_path / "missing.log"))
    assert r.returncode == 0 and "gridfc-live.service failed" in r.stderr
    env["PATH"] = str(calls.parent / "bin")
    assert _alert(root, env, "gridfc-alert@gridfc-live.service.service").returncode == 0
    assert not calls.exists()


def test_alert_notifies_once_an_hour_per_unit_but_logs_every_failure(tmp_path: Path) -> None:
    root, env, calls = _alert_env(tmp_path)
    hook = Path(env["HOME"]) / ".config" / "gridfc" / "on-failure"
    hook.parent.mkdir(parents=True)
    hook.write_text(f'#!/bin/sh\necho "hook $1" >> {calls}\n')
    hook.chmod(0o755)
    log = tmp_path / "cron.log"
    log.write_text("boom\n")
    for unit in ("gridfc-intraday.service", "gridfc-intraday.service", "gridfc-live.service"):
        assert _alert(root, env, unit, str(log)).returncode == 0
    lines = (root / "live" / "alerts.log").read_text().splitlines()
    assert [x.endswith(" [notified]") for x in lines] == [True, False, True]
    got = calls.read_text().splitlines()
    assert sum(x.startswith("notify-send") for x in got) == 2 and sum(x.startswith("hook") for x in got) == 2
    two_hours_ago = (dt.datetime.now().astimezone() - dt.timedelta(hours=2)).isoformat(timespec="seconds")
    (root / "live" / "alerts.log").write_text(f"{two_hours_ago} gridfc-intraday.service failed: boom [notified]\n")
    assert _alert(root, env, "gridfc-intraday.service", str(log)).returncode == 0
    assert (root / "live" / "alerts.log").read_text().splitlines()[-1].endswith(" [notified]")


def test_alert_keeps_credentials_out_of_the_log_tail(tmp_path: Path) -> None:
    root, env, calls = _alert_env(tmp_path)
    hook = Path(env["HOME"]) / ".config" / "gridfc" / "on-failure"
    hook.parent.mkdir(parents=True)
    hook.write_text(f'#!/bin/sh\necho "hook $2" >> {calls}\n')
    hook.chmod(0o755)
    secrets = [
        "s3cr3tB3arer",
        "0123456789abcdef0123456789abcdef01234567",
        "QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo0NTY3OA==",
    ]
    log = tmp_path / "cron.log"
    log.write_text(
        f"GET https://api.esios.ree.es/indicators/460 Authorization: Bearer {secrets[0]}\n"
        f"headers {{'x-api-key': '{secrets[1]}'}}\n"
        f"token {secrets[2]}\n"
        "File /home/x/.t3/worktrees/algoritmos-ree/t3-5b836e87-e444e5e67d9ed019/gridfc/live.py, line 3\n"
        "ValueError: no data\n"
    )
    assert _alert(root, env, "gridfc-live.service", str(log)).returncode == 0
    for text in ((root / "live" / "alerts.log").read_text(), calls.read_text()):
        assert not any(x in text for x in secrets), text
        assert "[redacted]" in text and "t3-5b836e87-e444e5e67d9ed019/gridfc/live.py" in text
    log.write_text("Error: " + "x" * 5000 + "\n")
    assert _alert(root, env, "gridfc-intraday.service", str(log)).returncode == 0
    assert len((root / "live" / "alerts.log").read_text().splitlines()[-1]) < 700


# ------------------------------------------------------------------ day-ahead wrapper
DAY = dt.date(2026, 12, 17)
ISSUED_AT = "2026-12-16T09:50:30+01:00"
FAKE_JOB = r'''
"""Stand-in for python -m gridfc.live: same files, same commit message, same push; MODE picks the failure."""
import os, subprocess, sys
from pathlib import Path
mode, day = sys.argv[1], sys.argv[2]
rows = [f"{day}T{h:02d}:00Z,{day} {h:02d}:00+0100,{28000 + h * 10}.0,{28100 + h * 10}.0" for h in range(24)]
head = ["# gridfc day-ahead forecast of Spanish peninsular demand (MW, hourly means)", "# issued_at: ISSUED_AT",
        "# code: 0123", f"# target_day: {day}", "# nominal_issue: 2026-12-16T10:00:00+01:00", "# late: False"]
text = "\n".join(head + ["time_utc,time_local,gridfc_mw,openstef_mw"] + rows) + "\n"
f, g = Path("live", f"{day}.csv"), Path("live", "weather", f"{day}.csv")
if f.exists():
    sys.exit("FileExistsError: an issued forecast is never overwritten")
g.parent.mkdir(parents=True, exist_ok=True)
f.write_text(text if mode != "truncated" else text[:700])
g.write_text("time_utc,fc48_t\n" + "".join(f"{day}T{h:02d}:00Z,{h}.5\n" for h in range(24)))
if mode in ("crash", "truncated"):
    sys.exit("killed between the write and the commit")
git = lambda *a: subprocess.run(["git", *a], check=False).returncode
if subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True, text=True).stdout.strip() != "main":
    sys.exit("RuntimeError: live forecasts are committed on main")
git("add", "--", str(f), str(g))
if mode == "staged":
    sys.exit("killed between git add and git commit")
env = {**os.environ, "GIT_COMMITTER_DATE": "ISSUED_AT", "GIT_AUTHOR_DATE": "ISSUED_AT"}
subprocess.run(["git", "commit", "-q", "-m", f"live: forecast for {day}", "--", str(f), str(g)], env=env, check=True)
sys.exit(git("push", "-q", "origin", "HEAD:main"))
'''.replace("ISSUED_AT", ISSUED_AT)


def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
    assert r.returncode == 0, f"git {' '.join(args)}: {r.stderr}"
    return r.stdout.strip()


@pytest.fixture
def repos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """origin (bare), prod (the timers' checkout) and dev (someone else pushing to main)."""
    cfg = tmp_path / "gitconfig"
    cfg.write_text("[user]\n\tname = gridfc test\n\temail = test@example.invalid\n[init]\n\tdefaultBranch = main\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(cfg))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    origin, seed = tmp_path / "origin.git", tmp_path / "seed"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(origin))
    _git(tmp_path, "init", "-q", "-b", "main", str(seed))
    (seed / "gridfc").mkdir()
    (seed / "gridfc" / "live.py").write_text('ROOT = None\nBRANCH = "main"\n')
    (seed / "notes.txt").write_text("v1\n")
    _git(seed, "add", ".")
    _git(seed, "commit", "-q", "-m", "seed")
    _git(seed, "push", "-q", str(origin), "main")
    out = {"origin": origin, "job": tmp_path / "fake_job.py"}
    for name in ("prod", "dev"):
        _git(tmp_path, "clone", "-q", str(origin), str(tmp_path / name))
        _git(tmp_path / name, "config", "user.name", "gridfc test")
        _git(tmp_path / name, "config", "user.email", "test@example.invalid")
        out[name] = tmp_path / name
    out["job"].write_text(FAKE_JOB)
    return out


def _wrap(repos: dict[str, Path], mode: str, frozen_rc: int = 0, job_day: dt.date = DAY) -> int:
    frozen = [
        sys.executable,
        "-c",
        f"import sys; print('frozen: gridfc/live.py changed', file=sys.stderr); sys.exit({frozen_rc})",
    ]
    job = [sys.executable, str(repos["job"]), mode, str(job_day)]
    return live_run.run(repos["prod"], job, frozen, prepare=False, day=DAY, sleep=lambda _: None)


def _dev_pushes(repos: dict[str, Path], content: str = "v2\n") -> None:
    (repos["dev"] / "notes.txt").write_text(content)
    _git(repos["dev"], "commit", "-q", "-am", "someone merged a PR")
    _git(repos["dev"], "push", "-q", "origin", "main")


def _origin_log(repos: dict[str, Path], fmt: str, *paths: str) -> list[str]:
    return _git(repos["origin"], "log", "--diff-filter=A", f"--format={fmt}", "main", "--", *paths).splitlines()


def test_clean_run(repos: dict[str, Path]) -> None:
    assert _wrap(repos, "ok") == 0
    assert _origin_log(repos, "%s", f"live/{DAY}.csv") == [f"live: forecast for {DAY}"]


def test_origin_moved_is_merged_keeping_the_forecast_commit_and_its_date(
    repos: dict[str, Path], capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _dev_pushes(repos)
    # pre-flight saw the checkout behind origin, and the merge brought in only a non-forecast path (notes.txt)
    assert _wrap(repos, "ok") == 0
    prod, rel = repos["prod"], f"live/{DAY}.csv"
    out = capfd.readouterr().out
    assert "INFO:" in out and "merged origin/main" in out and "brought in 1 path(s): notes.txt" in out
    local = _git(prod, "log", "--diff-filter=A", "--format=%H %cI", "--", rel)
    (on_origin,) = _origin_log(repos, "%H %cI", rel)
    assert on_origin == local and on_origin.endswith(ISSUED_AT), "the forecast commit must reach origin unchanged"
    assert _git(prod, "log", "-1", "--format=%s %P").startswith("Merge origin/main")
    assert len(_git(prod, "log", "-1", "--format=%P").split()) == 2
    assert _git(prod, "rev-parse", "HEAD") == _git(repos["origin"], "rev-parse", "main")
    # The proof of issue time as gridfc.live computes it, on a fresh clone of origin (what a verifier sees).
    from gridfc import live

    verifier = prod.parent / "verifier"
    _git(prod.parent, "clone", "-q", str(repos["origin"]), str(verifier))
    monkeypatch.setattr(live, "ROOT", verifier)
    assert live._commit_time(verifier / rel) == live.pd.Timestamp(ISSUED_AT)


def test_stuck_complete_forecast_is_committed_and_pushed(repos: dict[str, Path]) -> None:
    assert _wrap(repos, "crash") == 0
    rel = f"live/{DAY}.csv"
    assert _origin_log(repos, "%s", rel, f"live/weather/{DAY}.csv") == [f"live: forecast for {DAY}"]
    assert _git(repos["prod"], "status", "--porcelain") == ""


def test_stuck_truncated_forecast_is_left_alone(repos: dict[str, Path]) -> None:
    f = repos["prod"] / "live" / f"{DAY}.csv"
    code = _wrap(repos, "truncated")
    assert code & live_run.STUCK and code & live_run.JOB_FAILED
    assert len(f.read_text()) == 700
    assert _git(repos["prod"], "status", "--porcelain", "--untracked-files=all").splitlines() == [
        f"?? live/{DAY}.csv",
        f"?? live/weather/{DAY}.csv",
    ]
    assert _origin_log(repos, "%s", f"live/{DAY}.csv") == []


def test_a_forecast_already_there_before_the_job_is_never_committed(repos: dict[str, Path]) -> None:
    f = repos["prod"] / "live" / f"{DAY}.csv"
    f.parent.mkdir()
    f.write_text("# planted\n")
    assert _wrap(repos, "ok") & live_run.STUCK
    assert f.read_text() == "# planted\n" and _origin_log(repos, "%s", f"live/{DAY}.csv") == []


def test_wrong_branch_still_runs_the_job_and_fails_loudly(
    repos: dict[str, Path], capfd: pytest.CaptureFixture[str]
) -> None:
    _git(repos["prod"], "switch", "-q", "-c", "feature")
    code = _wrap(repos, "ok")
    out = capfd.readouterr().out
    assert code & live_run.PREFLIGHT and code & live_run.STUCK
    assert "PRE-FLIGHT" in out and "'feature'" in out
    assert (repos["prod"] / "live" / f"{DAY}.csv").exists(), "the job ran"


def test_frozen_check_failure_still_issues_and_fails(repos: dict[str, Path], capfd: pytest.CaptureFixture[str]) -> None:
    assert _wrap(repos, "ok", frozen_rc=1) == live_run.PREFLIGHT
    assert "frozen: gridfc/live.py changed" in capfd.readouterr().out
    assert _origin_log(repos, "%s", f"live/{DAY}.csv") == [f"live: forecast for {DAY}"]


def test_merge_blocked_by_local_changes_gives_up_cleanly(
    repos: dict[str, Path], capfd: pytest.CaptureFixture[str]
) -> None:
    _dev_pushes(repos)
    prod = repos["prod"]
    (prod / "notes.txt").write_text("local edit\n")
    code = _wrap(repos, "ok")
    assert code == live_run.UNPUSHED | live_run.JOB_FAILED
    assert "notes.txt" in capfd.readouterr().out
    assert (prod / "notes.txt").read_text() == "local edit\n"
    assert _git(prod, "log", "-1", "--format=%s") == f"live: forecast for {DAY}"
    assert not (prod / ".git" / "MERGE_HEAD").exists() and _git(prod, "stash", "list") == ""
    assert _origin_log(repos, "%s", f"live/{DAY}.csv") == []


def test_branch_is_read_from_the_frozen_source() -> None:
    assert live_run.push_branch(REPO) == "main"


def test_forecast_check_accepts_the_real_format_and_dst_days(tmp_path: Path) -> None:
    head = "# issued_at: x\n# code: y\n# target_day: 2027-03-28\n# nominal_issue: z\ntime_utc,time_local,gridfc_mw\n"
    f = tmp_path / "f.csv"
    for n, ok in ((23, True), (24, True), (25, True), (22, False)):
        f.write_text(head + "".join(f"t{i},l{i},1.0\n" for i in range(n)))
        assert (live_run.forecast_problem(f, dt.date(2027, 3, 28)) is None) == ok, n
    f.write_text(head + "".join(f"t{i},l{i},nan?\n" for i in range(24)))
    assert live_run.forecast_problem(f, dt.date(2027, 3, 28))


def test_merge_conflict_is_aborted_and_leaves_the_forecast_commit(
    repos: dict[str, Path], capfd: pytest.CaptureFixture[str]
) -> None:
    dev, prod, rel = repos["dev"], repos["prod"], f"live/{DAY}.csv"
    (dev / "live").mkdir()
    (dev / rel).write_text("written on another machine\n")
    _git(dev, "add", rel)
    _git(dev, "commit", "-q", "-m", "a clash")
    _git(dev, "push", "-q", "origin", "main")
    code = _wrap(repos, "ok")
    assert code & live_run.UNPUSHED and code & live_run.JOB_FAILED
    assert "conflicts, aborted" in capfd.readouterr().out
    assert _git(prod, "status", "--porcelain") == "" and not (prod / ".git" / "MERGE_HEAD").exists()
    assert _git(prod, "log", "-1", "--format=%s %cI") == f"live: forecast for {DAY} {ISSUED_AT}"
    assert _git(repos["origin"], "show", f"main:{rel}") == "written on another machine"


def test_staged_but_uncommitted_forecast_is_committed(repos: dict[str, Path]) -> None:
    assert _wrap(repos, "staged") == 0
    assert _origin_log(repos, "%s", f"live/{DAY}.csv", f"live/weather/{DAY}.csv") == [f"live: forecast for {DAY}"]
    assert _git(repos["prod"], "status", "--porcelain") == ""


def test_target_day_comes_from_the_forecast_the_job_wrote(
    repos: dict[str, Path], capfd: pytest.CaptureFixture[str]
) -> None:
    other = DAY + dt.timedelta(days=1)
    assert _wrap(repos, "crash", job_day=other) == 0
    assert f"the job wrote the forecast for {other} (the clock said {DAY})" in capfd.readouterr().out
    assert _origin_log(repos, "%s", f"live/{other}.csv") == [f"live: forecast for {other}"]


def test_prepare_writes_nothing_and_reports_nothing_missing(
    repos: dict[str, Path], capfd: pytest.CaptureFixture[str]
) -> None:
    prod = repos["prod"]
    job = [sys.executable, "-c", "pass"]
    frozen = [sys.executable, "-c", "pass"]
    assert live_run.run(prod, job, frozen, prepare=True, day=DAY) == 0
    out = capfd.readouterr().out
    assert "PRE-FLIGHT" not in out and "no commit adds" not in out
    head = _git(prod, "rev-parse", "HEAD")
    _dev_pushes(repos)
    assert live_run.run(prod, job, frozen, prepare=True, day=DAY) == 0
    out = capfd.readouterr().out
    assert "INFO: origin/main has 1 commit(s) this checkout lacks" in out and "pull --ff-only" in out
    assert _git(prod, "rev-parse", "HEAD") == head, "pre-flight never integrates"
    job = [sys.executable, "-c", "raise SystemExit(3)"]
    assert live_run.run(prod, job, frozen, prepare=True, day=DAY) == live_run.JOB_FAILED


def test_a_crashing_pre_flight_never_stops_the_job(
    repos: dict[str, Path], capfd: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(git: live_run.Git) -> list[str]:
        raise PermissionError("cannot stat .git")

    monkeypatch.setattr(live_run, "check_leftovers", boom)
    (repos["prod"] / "gridfc" / "live.py").write_text("BRANCH = (\n")  # unparsable: BRANCH falls back to HEAD's
    assert _wrap(repos, "ok") == live_run.PREFLIGHT
    out = capfd.readouterr().out
    assert "could not read BRANCH" in out and "using 'main'" in out and "PermissionError" in out
    assert _origin_log(repos, "%s", f"live/{DAY}.csv") == [f"live: forecast for {DAY}"]


def test_branch_may_be_annotated(tmp_path: Path) -> None:
    (tmp_path / "gridfc").mkdir()
    (tmp_path / "gridfc" / "live.py").write_text('ROOT: object = None\nBRANCH: str = "main"\n')
    assert live_run.push_branch(tmp_path) == "main"


def test_leftover_git_state_is_named_and_kept(repos: dict[str, Path]) -> None:
    git = live_run.Git(repos["prod"])
    assert live_run.check_leftovers(git) == []
    lock, rebase = repos["prod"] / ".git" / "index.lock", repos["prod"] / ".git" / "rebase-merge"
    lock.write_text("")
    rebase.mkdir()
    found = live_run.check_leftovers(git)
    assert len(found) == 2 and "index.lock" in found[0] and "rebase is in progress" in found[1]
    assert lock.exists() and rebase.exists()


def test_unreachable_origin_is_a_finding_and_the_job_still_runs(
    repos: dict[str, Path], capfd: pytest.CaptureFixture[str]
) -> None:
    _git(repos["prod"], "remote", "set-url", "origin", str(repos["prod"].parent / "gone.git"))
    code = _wrap(repos, "ok")
    assert code & live_run.PREFLIGHT and code & live_run.UNPUSHED
    assert "PRE-FLIGHT: git fetch origin main failed" in capfd.readouterr().out
    assert (repos["prod"] / "live" / f"{DAY}.csv").exists(), "the job ran"


def test_git_timeouts_are_results_not_exceptions(tmp_path: Path) -> None:
    started = dt.datetime.now()
    r = live_run.Git(tmp_path)("-c", "alias.hang=!sleep 30", "hang", timeout=0.5)
    assert r.returncode == 124 and "timed out" in r.stderr
    assert (dt.datetime.now() - started).total_seconds() < 10


def test_code_brought_in_by_the_recovery_merge_is_flagged(
    repos: dict[str, Path], capfd: pytest.CaptureFixture[str]
) -> None:
    dev = repos["dev"]
    (dev / "gridfc" / "live.py").write_text('ROOT = None\nBRANCH = "main"\nEXTRA = 1\n')
    _git(dev, "commit", "-q", "-am", "change the frozen code")
    _git(dev, "push", "-q", "origin", "main")
    code = _wrap(repos, "ok")
    assert code == live_run.CODE_CHANGED
    out = capfd.readouterr().out
    assert "production code changed by the recovery merge: 1 files (1 forecast), frozen check: OK" in out
    assert _origin_log(repos, "%s", f"live/{DAY}.csv") == [f"live: forecast for {DAY}"], "the forecast went first"
