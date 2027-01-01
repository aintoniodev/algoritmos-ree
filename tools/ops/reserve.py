"""The computer as the reserve of the 09:50 forecast, while GitHub issues it (install-reserve.sh).

    uv run python -m tools.ops.reserve --prepare   09:25: update the checkout, warm the caches, fit the month if needed
    uv run python -m tools.ops.reserve             09:55: issue the forecast if it is not on origin/main yet

The issue is tools.ops.live_run, as when the computer was the one that issued: it takes under two minutes, and the
nominal limit is 10:00.  If origin cannot be read the forecast is issued all the same: a missed day is worse.
An update that fails is printed and never stops the run; live_run reports it too."""

from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys

from tools.ops import live_run

BRANCH = "main"


def git(*a: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *a], cwd=live_run.ROOT, capture_output=True, text=True, check=False, timeout=60)


def update() -> None:
    try:
        r = git("pull", "--ff-only", "-q", "origin", BRANCH)
        if r.returncode:
            print(f"[reserve] pull failed: {r.stderr.strip()[:300]}", flush=True)
    except subprocess.TimeoutExpired:
        print("[reserve] pull: no answer", flush=True)


def issued(day: dt.date) -> bool:
    return git("cat-file", "-e", f"origin/{BRANCH}:live/{day}.csv").returncode == 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", action="store_true")
    a = ap.parse_args(argv)
    now = dt.datetime.now(live_run.TZ)
    print(f"[reserve {now:%Y-%m-%d %H:%M:%S}]", "prepare" if a.prepare else "check", flush=True)
    update()
    if a.prepare:
        return live_run.main(["--prepare"])
    day = now.date() + dt.timedelta(days=1)
    if issued(day):
        print(f"[reserve] {day} is already issued, nothing to do", flush=True)
        return 0
    print(f"[reserve] {day} is not on origin/{BRANCH}: issuing it here", flush=True)
    return live_run.main([])


if __name__ == "__main__":
    sys.exit(main())
