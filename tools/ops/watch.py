"""Fails if the published forecasts have stopped, so that GitHub sends its mail (.github/workflows/watch.yml).

    python3 tools/ops/watch.py

A run that fails sends a mail by itself; a run that never starts (the clock in cron/ or its token) does not.  This one
is started by GitHub's own schedule, which can be hours late, and only looks at the names of the files on the live
branches: whoever issues, the computer or the runner.  Standard library and git only."""

from __future__ import annotations

import datetime as dt
import re
import subprocess
import sys
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Europe/Madrid")
MAX_AGE = dt.timedelta(hours=2, minutes=15)  # of the last hourly forecast: two in a row are missing
HOURLY = {"r3": "live/intraday-r3", "rich": "live/intraday-rich"}


def problems(files: dict[str, list[str]], now: dt.datetime) -> list[str]:
    """`files`: the paths on each live branch.  `now` is a time in Madrid."""
    out = []
    for name, branch in HOURLY.items():
        found = [f for f in files[branch] if re.fullmatch(r"\d{4}-\d\d-\d\d/\d{4}\.csv", f)]
        if not found:
            out.append(f"{name}: no hay ninguna previsión de cada hora.")
            continue
        last = dt.datetime.strptime(max(found), "%Y-%m-%d/%H%M.csv").replace(tzinfo=TZ)
        if now.astimezone(dt.UTC) - last.astimezone(dt.UTC) > MAX_AGE:
            out.append(f"{name}: la última previsión es del {last:%d/%m a las %H:%M}.")
    if f"{now:%Y-%m-%d}.csv" not in files["live/midnight"]:
        out.append("Falta la previsión de medianoche de hoy.")
    target = now.date() + dt.timedelta(days=now.hour >= 10)
    if f"live/{target}.csv" not in files["main"]:
        out.append(f"Falta la previsión de las 09:50 para el {target:%d/%m}.")
    return out


def listing(branch: str) -> list[str]:
    def git(*a: str) -> str:
        return subprocess.run(["git", *a], check=True, capture_output=True, text=True).stdout

    # No --depth: it would cut the history of the whole repository, which the scores read on the computer.
    git("fetch", "-q", "origin", f"+refs/heads/{branch}:refs/watch/{branch}")
    return git("ls-tree", "-r", "--name-only", f"refs/watch/{branch}").splitlines()


def main() -> int:
    found = problems({b: listing(b) for b in ("main", "live/midnight", *HOURLY.values())}, dt.datetime.now(TZ))
    print("\n".join(found) or "ok")
    return bool(found)


if __name__ == "__main__":
    sys.exit(main())
