"""The forecasts on a GitHub Actions runner, with no computer of ours switched on (.github/workflows/forecast.yml).

    uv run python -m tools.cloud seed              on the computer that issues: upload the first copy of the state
    uv run python -m tools.cloud run JOB           on the runner; JOB is dayahead, midnight, intraday or monthly
    uv run python -m tools.cloud run JOB --now     same, without waiting for the issue time (a trial: published under trial/)
    uv run python -m tools.cloud exec MODULE ...   used by `run`: the job, with its refused and slow requests logged
    uv run python -m tools.cloud compare           what the runner published against what the computer published

SHADOW: for now the runner only shadows the computer.  Its `origin` pushes to a throwaway repository on the runner, so
the unchanged jobs commit and push as always and cannot reach the real branches; the files they wrote are then copied
to the branch live/cloud, whose commit times prove when each one was issued.

The state (download caches, fitted models, Kalman state) lives in the assets of a draft release, which only people with
write access can see: an asset per part, named by its time, and the newest two of each are kept."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
WORK = Path(os.environ.get("GRIDFC_CLOUD_WORK", ROOT.parent / "gridfc-cloud-work"))
TZ = ZoneInfo("Europe/Madrid")
REPO = "aintoniodev/algoritmos-ree"
RELEASE, BRANCH = "cloud-state", "live/cloud"
KEEP = 2
# What each part holds, as globs under data/.  Research files and ESIOS snapshots stay on the computer.
PARTS = {
    "day": ["ree", "ree_legacy", "weather", "preds", "live_models"],
    "r3": ["ree", "intraday_r3/dayahead.parquet", "intraday_r3/models"],  # it reads the models of past months too
    "midnight": ["midnight/*.parquet", "midnight/cache", "midnight/months", "midnight/state"],
}
# job: parts it reads, parts it saves, local issue time (None: minute 50 of the running hour)
JOBS = {
    "dayahead": (["day"], ["day"], "09:50"),
    "midnight": (["midnight", "r3"], ["midnight"], "23:50"),
    "intraday": (["r3"], [], None),
    "monthly": (["day", "r3"], ["r3"], None),  # at 00:25 of day 1, when the last demand of the month is out
}
OUTS = {"r3": "live/intraday-r3", "rich": "live/intraday-rich", "midnight": "live/midnight"}
R3 = ["gridfc_intraday.live_r3"]
RICH = ["gridfc_intraday.live", "--model", "rich"]


def say(*a) -> None:
    print(f"[{dt.datetime.now(TZ):%H:%M:%S}]", *a, flush=True)


def sh(*cmd, cwd: Path | None = None, check=True) -> str:
    r = subprocess.run([str(c) for c in cmd], cwd=cwd or ROOT, capture_output=True, text=True, check=False)
    if check and r.returncode:
        raise RuntimeError(f"{' '.join(map(str, cmd[:3]))}: {r.stderr.strip()}")
    return r.stdout.strip()


# ------------------------------------------------------------------ state
def part_files(part: str, data: Path | None = None) -> list[str]:
    data = data or DATA
    found = [p for g in PARTS[part] for p in sorted(data.glob(g))]
    if not found:
        raise RuntimeError(f"no files for the part {part}")
    return [str(p.relative_to(data)) for p in found]


def assets() -> dict[str, list[str]]:
    """Asset names of each part, oldest first (the name carries the time)."""
    names = [
        a["name"] for a in json.loads(sh("gh", "release", "view", RELEASE, "-R", REPO, "--json", "assets"))["assets"]
    ]
    return {p: sorted(n for n in names if n.startswith(f"{p}-")) for p in PARTS}


def save(part: str) -> None:
    """tar keeps the file times: gridfc.data decides by them whether a month must be downloaded again."""
    now = dt.datetime.now(dt.UTC)
    WORK.mkdir(parents=True, exist_ok=True)
    f = WORK / f"{part}-{now:%Y%m%dT%H%M%S}.tar.zst"
    sh("tar", "--zstd", "-cf", f, "-C", DATA, *part_files(part))
    sh("gh", "release", "upload", RELEASE, f, "-R", REPO)
    for old in assets()[part][:-KEEP]:
        sh("gh", "release", "delete-asset", RELEASE, old, "-R", REPO, "--yes")
    say(f"saved {f.name}, {f.stat().st_size / 1e6:.0f} MB")
    f.unlink()


def restore(part: str) -> None:
    for k in range(3):
        try:
            name = assets()[part][-1]
            sh("gh", "release", "download", RELEASE, "-R", REPO, "-p", name, "-D", WORK, "--clobber")
            break
        except (RuntimeError, IndexError):
            if k == 2:
                raise
            time.sleep(5)
    DATA.mkdir(exist_ok=True)
    sh("tar", "--zstd", "-xf", WORK / name, "-C", DATA)
    (WORK / name).unlink()
    say(f"restored {name}")


def seed() -> None:
    if sh("gh", "release", "view", RELEASE, "-R", REPO, "--json", "isDraft", check=False) == "":
        sh(
            "gh",
            "release",
            "create",
            RELEASE,
            "-R",
            REPO,
            "--draft",
            "--title",
            "State of the cloud forecasts",
            "--notes",
            "Written by tools/cloud.py. Keep it as a draft.",
        )
    for part in PARTS:
        save(part)


# ------------------------------------------------------------------ the runner
def shadow_setup() -> dict[str, str]:
    """Worktrees of the live branches and a push address that leads nowhere; returns the environment of the jobs."""
    if not os.environ.get("GITHUB_ACTIONS") and not os.environ.get("GRIDFC_CLOUD_WORK"):
        raise SystemExit("run is for the runner: it changes where this repository pushes")
    sink = WORK / "sink.git"
    sh("git", "init", "-q", "--bare", sink)
    sh("git", "config", "receive.shallowUpdate", "true", cwd=sink)  # the runner's own copy is shallow
    sh("git", "remote", "set-url", "--push", "origin", sink)
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    for name, branch in OUTS.items():
        out = WORK / name
        if not out.exists():
            sh("git", "fetch", "-q", "--depth=1", "origin", f"+{branch}:refs/remotes/origin/{branch}")
            sh("git", "worktree", "add", "-q", "-B", branch, out, f"origin/{branch}")
    env |= {
        "GRIDFC_CLOUD_WORK": str(WORK),
        "GRIDFC_INTRADAY_R3_OUT": str(WORK / "r3"),
        "GRIDFC_INTRADAY_RICH_OUT": str(WORK / "rich"),
        "GRIDFC_MIDNIGHT_OUT": str(WORK / "midnight"),
    }
    return env


def start(module: list[str], env: dict) -> subprocess.Popen:
    say("start", *module)
    return subprocess.Popen([sys.executable, "-m", "tools.cloud", "exec", *module], cwd=ROOT, env=env)


def reply_file(url: str, params) -> Path:
    key = json.dumps([url, sorted((params or {}).items())], default=str)
    return WORK / "replies" / hashlib.sha256(key.encode()).hexdigest()


def exec_module(module: str, args: list[str]) -> None:
    """Run a job as `python -m` would, with two changes to its requests:
    - the refused and the slow ones are logged (never the query or the headers): the jobs retry them in silence;
    - Open-Meteo sometimes leaves a repeated request of a runner without answer, and each one costs the job 100 s.  With
      GRIDFC_CLOUD_REUSE set (the 09:50 issue), a request it does not answer in 20 s gets the reply that the very same
      request had in the preparation, if that was less than an hour ago."""
    import requests

    send = requests.Session.request
    reuse = bool(os.environ.get("GRIDFC_CLOUD_REUSE"))

    def request(self, method, url, **kw):
        weather = "open-meteo.com" in url
        saved = reply_file(url, kw.get("params"))
        ready = weather and reuse and saved.exists() and time.time() - saved.stat().st_mtime < 3600
        if ready:
            kw["timeout"] = 20
        t, what, r = time.monotonic(), "no answer", None
        try:
            r = send(self, method, url, **kw)
            what = str(r.status_code)
        except requests.RequestException:
            if not ready:
                raise
        finally:
            s = time.monotonic() - t
            if what != "200" or s > 5:
                print(f"http {what} in {s:.1f} s: {url.split('?')[0]}", file=sys.stderr, flush=True)
        if weather and what == "200":
            saved.parent.mkdir(parents=True, exist_ok=True)
            tmp = saved.with_suffix(f".{threading.get_ident()}")
            tmp.write_bytes(r.content)
            tmp.replace(saved)
        elif ready:
            print("  reply of the preparation used instead", file=sys.stderr, flush=True)
            r = requests.Response()
            r.status_code, r._content, r.encoding = 200, saved.read_bytes(), "utf-8"
        return r

    requests.Session.request = request
    sys.argv = [module, *args]
    runpy.run_module(module, run_name="__main__", alter_sys=True)


def finish(jobs: list[subprocess.Popen]) -> bool:
    codes = [p.wait() for p in jobs]
    say("exit codes", codes)
    return not any(codes)


def issue_time(job: str, now: dt.datetime) -> dt.datetime:
    """The next HH:50 of the job; one that passed less than 9 minutes ago still counts (a late start)."""
    at = JOBS[job][2]
    hour = int(at[:2]) if at else now.hour
    t = now.replace(hour=hour, minute=50, second=0, microsecond=0)
    if now - t > dt.timedelta(minutes=9):
        raise SystemExit(f"{job}: its time ({t:%H:%M}) has passed")
    return t


def wait_until(t: dt.datetime) -> None:
    s = (t - dt.datetime.now(TZ)).total_seconds()
    if s > 0:
        say(f"waiting until {t:%H:%M:%S}")
        time.sleep(s)


def drop_issued(name: str, tau: dt.datetime) -> None:
    """Take the computer's own issue of `tau` out of the worktree (it is there if this run starts after it): the jobs
    never overwrite an issue, and this one must be the runner's."""
    f = f"{tau + dt.timedelta(days=1):%Y-%m-%d}.csv" if name == "midnight" else f"{tau:%Y-%m-%d/%H}50.csv"
    if (WORK / name / f).exists():
        sh("git", "rm", "-q", "--", f, cwd=WORK / name)
        sh("git", "commit", "-q", "-m", f"shadow: drop {f}", cwd=WORK / name)


def new_files(tree: Path, since: str) -> list[str]:
    return sh("git", "diff", "--name-only", "--diff-filter=A", since, "HEAD", cwd=tree).splitlines()


def publish(label: str, files: list[tuple[Path, str]]) -> None:
    """Copy `files` to live/cloud and push; several jobs may push at once, so a refused push starts again on top."""
    if not files:
        raise RuntimeError(f"{label}: nothing to publish")
    url = f"https://github.com/{REPO}.git"
    tree = WORK / f"publish-{label}"
    for k in range(6):
        try:
            shutil.rmtree(tree, ignore_errors=True)
            sh("git", "clone", "-q", "--depth=1", "--single-branch", "-b", BRANCH, url, tree)
            for src, dest in files:
                (tree / dest).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, tree / dest)
            sh("git", "add", "-A", cwd=tree)
            sh("git", "commit", "-q", "-m", f"cloud: {label}", cwd=tree)
            sh("git", "push", "-q", "origin", BRANCH, cwd=tree)
            say(f"published {len(files)} files ({label})")
            return
        except RuntimeError as e:
            say(f"publish, try {k + 1}: {e}")
            if k == 5:
                raise
            time.sleep(2 * k + 1)


def run_dayahead(env: dict, t: dt.datetime | None) -> bool:
    target = (dt.datetime.now(TZ) + dt.timedelta(days=1)).date()
    for f in (ROOT / "live").glob(f"**/{target}.csv"):  # the computer's own forecast, if this run starts after it
        f.unlink()
    finish([start(["gridfc.live", "--prepare"], env)])
    if t:
        wait_until(t)
    ok = finish([start(["gridfc.live", "--dry-run"], env | {"GRIDFC_CLOUD_REUSE": "1"})])
    dry = ROOT / "live" / "dry-run"
    folder = "" if t else "trial/"
    publish("dayahead", [(f, f"{folder}dayahead/{f.relative_to(dry)}") for f in sorted(dry.glob(f"**/{target}.csv"))])
    return ok


def run_issues(env: dict, t: dt.datetime | None, modules: dict[str, list[str]]) -> bool:
    """The jobs that share the minute 50, at the same time.  Each one is published as soon as it ends."""
    now = dt.datetime.now(TZ)
    for name in modules:
        drop_issued(name, t or now - dt.timedelta(hours=now.minute < 50))
    before = {name: sh("git", "rev-parse", "HEAD", cwd=WORK / name) for name in modules}
    if t:
        wait_until(t)
    running = {name: start(m, env) for name, m in modules.items()}
    ok, folder = True, "" if t else "trial/"
    while running:
        for name, p in list(running.items()):
            if p.poll() is None:
                continue
            del running[name]
            say(name, "exit", p.returncode)
            files = new_files(WORK / name, before[name])
            if p.returncode or not files:
                ok = False
            else:
                publish(name, [(WORK / name / f, f"{folder}{name}/{f}") for f in files])
        time.sleep(0.5)
    return ok


def run_midnight(env: dict, t: dt.datetime | None) -> bool:
    last = t - dt.timedelta(minutes=6) if t else dt.datetime.now(TZ)
    if t:
        wait_until(t - dt.timedelta(minutes=30))
    while not finish([start(["gridfc_midnight.live", "--prepare"], env)]) and dt.datetime.now(TZ) < last:
        time.sleep(30)
    jobs = {"r3": R3, "rich": RICH, "midnight": ["gridfc_midnight.live"]}
    if not t:
        del jobs["midnight"]  # it would wait for the data of 23:50: a trial only prepares it
    return run_issues(env, t, jobs)


def run(job: str, now: bool) -> None:
    reads, saves, _ = JOBS[job]
    began = dt.datetime.now(TZ)
    t = None if now or job == "monthly" else issue_time(job, began)
    WORK.mkdir(parents=True, exist_ok=True)
    env = shadow_setup()
    for part in reads:
        restore(part)
    if "r3" in reads and "day" not in reads and not (DATA / f"intraday_r3/models/ridge/{began:%Y-%m}.pkl").exists():
        restore("day")  # the month is not fitted yet: r3 fits it itself, from the demand history
    if job == "dayahead":
        ok = run_dayahead(env, t)
    elif job == "midnight":
        ok = run_midnight(env, t)
    elif job == "intraday":
        ok = run_issues(env, t, {"r3": R3, "rich": RICH})
    else:
        if not now:
            wait_until(began.replace(minute=25, second=0))
        ok = finish([start(["gridfc_intraday.r3_run", "prepare"], env)])
    if ok and not now:
        for part in saves:
            save(part)
    if not ok:
        raise SystemExit(f"{job}: something failed, see above")


# ------------------------------------------------------------------ comparison with the computer
SERIES = {  # folder on live/cloud: (the computer's branch, its folder, column, minute after which it is late)
    "dayahead": ("main", "live/", "gridfc_mw"),
    "midnight": ("live/midnight", "", "mid_mw"),
    "r3": ("live/intraday-r3", "", "intradia_mw"),
    "rich": ("live/intraday-rich", "", "intradia_mw"),
}


def deadline(name: str, file: str) -> dt.datetime:
    """dayahead: 10:00 of the eve; midnight: 00:00 of the day; r3 and rich: the end of their hour."""
    day = dt.datetime.fromisoformat(file[:10]).replace(tzinfo=TZ)
    if name == "dayahead":
        return (day - dt.timedelta(days=1)).replace(hour=10)
    return day if name == "midnight" else day.replace(hour=int(file[11:13]), minute=59, second=59)


def compare_file(ours: str, theirs: str, column: str) -> tuple[float, float]:
    """Mean and largest absolute difference (MW)."""
    import io

    import pandas as pd

    a, b = (pd.read_csv(io.StringIO(x), comment="#", index_col=0)[column] for x in (ours, theirs))
    d = (a - b).abs()
    if len(a) != len(b) or d.isna().any():
        return float("inf"), float("inf")
    return float(d.mean()), float(d.max())


def compare() -> None:
    branches = [BRANCH, *(s[0] for s in SERIES.values())]
    sh("git", "fetch", "-q", "origin", *(f"+{b}:refs/remotes/origin/{b}" for b in branches))
    for name, (branch, folder, column) in SERIES.items():
        rows = []
        for f in sh("git", "ls-tree", "-r", "--name-only", f"origin/{BRANCH}", f"{name}/").splitlines():
            rel = f.removeprefix(f"{name}/")
            if not rel[:1].isdigit():  # weather/, weights/, series/, esios/
                continue
            at = sh("git", "log", "-1", "--format=%cI", f"origin/{BRANCH}", "--", f)
            late = dt.datetime.fromisoformat(at) >= deadline(name, rel)
            other = sh("git", "show", f"origin/{branch}:{folder}{rel}", check=False)
            diff = compare_file(sh("git", "show", f"origin/{BRANCH}:{f}"), other, column) if other else None
            rows.append((rel, at, late, diff))
        both = [r for r in rows if r[3]]
        worst = max((r[3][1] for r in both), default=float("nan"))
        print(
            f"\n{name}: {len(rows)} issued in the cloud, {sum(r[2] for r in rows)} late; {len(both)} also on the "
            f"computer, largest difference {worst:.1f} MW"
        )
        for rel, at, late, diff in rows[-8:]:
            text = f"mean {diff[0]:.1f}, max {diff[1]:.1f} MW" if diff else "not on the computer"
            print(f"  {rel}  {at[11:19]}{'  LATE' if late else ''}  {text}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("seed")
    sub.add_parser("compare")
    r = sub.add_parser("run")
    r.add_argument("job", choices=JOBS)
    r.add_argument("--now", action="store_true")
    e = sub.add_parser("exec")
    e.add_argument("module")
    e.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.job, a.now)
    elif a.cmd == "exec":
        exec_module(a.module, a.args)
    else:
        {"seed": seed, "compare": compare}[a.cmd]()


if __name__ == "__main__":
    main()
