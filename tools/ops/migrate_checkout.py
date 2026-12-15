"""Print the steps that move the gridfc timers off a development checkout onto a dedicated one.

    uv run python -m tools.ops.migrate_checkout [--from DIR] [--to DIR]

It only prints shell commands, with this machine's paths filled in; it runs nothing and changes nothing.  Read them,
then run them by hand, phase by phase, at the times they say.

Why: the timers run from the checkout their units name (WorkingDirectory).  If that is the checkout people and coding
agents work in, a branch switch or an edit there changes what the 09:50 issue runs, or makes it refuse to commit.
A separate clone (not a `git worktree`: one repository cannot have `main` checked out twice) gives the jobs a
checkout nobody works in.  What moves with it, read from the code:
  - <checkout>/data, the ~240 MB download cache (gridfc/data.py CACHE), including data/esios/snaps;
  - <checkout>/live: the day-ahead files are committed, the logs are not and start afresh;
  - the intraday jobs read the day-ahead forecasts from <checkout>/live (gridfc_intraday/live.py, base_issued),
    so all three installers must switch together;
  - the intraday worktrees in ~/.local/share/gridfc stay where they are, linked to the old repository;
  - the ESIOS token (~/.config/gridfc/esios-token) and git's credentials are per user and need nothing.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
from pathlib import Path

UNITS = Path.home() / ".config" / "systemd" / "user"
INSTALLERS = ("install-cron.sh", "install-intraday.sh", "install-intraday-rich.sh")


def current_checkout() -> Path:
    """The WorkingDirectory of the installed gridfc-live.service, else this repository."""
    unit = UNITS / "gridfc-live.service"
    if unit.exists():
        for line in unit.read_text().splitlines():
            if line.startswith("WorkingDirectory="):
                return Path(line.split("=", 1)[1])
    return Path(__file__).resolve().parents[2]


def git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=False)
    return r.stdout.strip()


def plan(old: Path, new: Path) -> str:
    o, n, units = shlex.quote(str(old)), shlex.quote(str(new)), shlex.quote(str(UNITS))
    url = shlex.quote(git(old, "remote", "get-url", "origin") or "<origin url>")
    name, email = git(old, "config", "user.name"), git(old, "config", "user.email")
    backup = shlex.quote(str(Path.home() / ".local/share/gridfc/units-backup"))
    install = " && ".join(f"GRIDFC_CHECKOUT={n} {n}/{i}" for i in INSTALLERS)
    return f"""\
# Move the gridfc timers from {old} to {new}.
# Never between 09:15 and 10:05 (day-ahead), and the switch (phase 4) only between HH:05 and HH:40 (intraday).
# Phases 1-3 change nothing the timers use; until phase 4 the timers keep running from {old}.

# Phase 0: preconditions.  origin/main must already contain tools/ops (this change, merged).
git -C {o} status --short --branch          # expect '## main...origin/main' and nothing else
git -C {o} fetch -q origin && git -C {o} log -1 --oneline origin/main -- tools/ops/live_run.py
systemctl --user list-timers 'gridfc-*' --no-pager

# Phase 1: the clone, its environment and its cache (any time outside the windows above).
git clone {url} {n}
git -C {n} config user.name {shlex.quote(name or "<name>")}
git -C {n} config user.email {shlex.quote(email or "<email>")}
(cd {n} && uv sync --frozen)
cp -a --reflink=auto {o}/data {n}/data

# Phase 2: checks from the clone (no commit, no push).
git -C {n} push --dry-run origin HEAD:main  # credentials work from there
(cd {n} && uv run python -m tools.frozen verify)
(cd {n} && uv run python -m gridfc.live --dry-run)   # writes live/dry-run/ only, never committed; takes minutes

# Phase 3: see what the switch changes.
mkdir -p {backup} && cp -a {units}/gridfc-* {backup}/
rm -rf /tmp/gridfc-units && for i in {" ".join(INSTALLERS)}; do GRIDFC_CHECKOUT={n} {n}/$i --render /tmp/gridfc-units; done
diff -ru {units} /tmp/gridfc-units | grep -v '^Only in {units}'

# Phase 4: the switch, all three at once, between HH:05 and HH:40, not 09:15-10:05.
{install}
cp -a --update=none {o}/data/esios/snaps/. {n}/data/esios/snaps/   # snapshots taken since phase 1
systemctl --user list-timers 'gridfc-*' --no-pager
grep -h WorkingDirectory {units}/gridfc-*.service | sort | uniq -c   # all {new}

# Phase 5: the next morning.
tail -n 30 {n}/live/cron.log; cat {n}/live/alerts.log 2>/dev/null
git -C {n} log -1 --format='%h %cI %s' -- live/      # the forecast commit, before 10:00
git -C {o} pull --ff-only                           # the development checkout no longer gets them by itself

# Rollback (any time outside 09:15-10:05): put the old units back.
cp -a {backup}/gridfc-* {units}/ && systemctl --user daemon-reload
systemctl --user list-timers 'gridfc-*' --no-pager
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="old", type=Path, default=None, help="checkout the timers run from now")
    ap.add_argument(
        "--to",
        dest="new",
        type=Path,
        default=Path.home() / ".local/share/gridfc/checkout",
        help="where the dedicated clone goes (default: %(default)s)",
    )
    a = ap.parse_args(argv)
    print(plan((a.old or current_checkout()).resolve(), a.new.resolve()), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
