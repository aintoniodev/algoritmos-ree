"""Failure alert for the gridfc jobs.

    python3 -I tools/ops/alert.py UNIT [LOG]

Started by gridfc-alert@.service through OnFailure= (UNIT is the failed unit; its log is found from the unit file's
StandardOutput=append:), or by the cron lines after `||` (LOG given).  Every failure appends one line to
live/alerts.log.  At most once an hour per unit it also raises a critical desktop notification (when notify-send and a
session bus are there) and runs ~/.config/gridfc/on-failure UNIT TAIL when that file is executable; the log lines that
did so end in "[notified]", which is the rate limit's state.  The tail of the job's log that goes into the line, the
notification and the hook is capped and has credentials taken out (Authorization and x-api-key values, long hex or
base64 runs).  Every step is best effort and the script always exits 0; gridfc-alert@.service has no OnFailure= of its
own and an alert about an alert unit is dropped, so it cannot recurse.
Standard library only, run with the system python3 so it works even when the project environment is broken.
"""

from __future__ import annotations

import datetime as dt
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ALERTS = ROOT / "live" / "alerts.log"
HOOK = Path.home() / ".config" / "gridfc" / "on-failure"
TAIL_LINES = 5
TAIL_BYTES = 16384
TAIL_CHARS = 600
NOTIFY_EVERY_S = 3600
NOTIFIED = " [notified]"
SECRETS = (
    re.compile(
        r"(?i)\b(authorization|proxy-authorization|x-api-key)(\W{1,3})(?:(?:bearer|basic|token)\s+)?[^\s\"',;}]+"
    ),
    re.compile(r"(?<![\w/.~-])[A-Za-z0-9+/_=-]{32,}"),
)


def _run(cmd: list[str], timeout: float, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env, check=False)
    except (OSError, subprocess.SubprocessError):
        return None


def unit_log(unit: str) -> Path | None:
    """The file the unit appends its output to, read from its unit file."""
    r = _run(["systemctl", "--user", "show", "-p", "FragmentPath", "--value", unit], timeout=10)
    if r is None or r.returncode or not r.stdout.strip():
        return None
    try:
        lines = Path(r.stdout.strip()).read_text().splitlines()
    except (OSError, UnicodeError):
        return None
    return next((Path(x.split(":", 1)[1]) for x in lines if x.startswith("StandardOutput=append:")), None)


def tail(log: Path | None) -> str:
    if log is None:
        return ""
    try:
        with log.open("rb") as f:
            f.seek(max(0, f.seek(0, os.SEEK_END) - TAIL_BYTES))
            text = f.read().decode(errors="replace")
    except OSError:
        return ""
    return " | ".join(x.strip() for x in text.splitlines()[-TAIL_LINES:] if x.strip())


def sanitize(text: str) -> str:
    """`text` without credentials, capped to its last TAIL_CHARS characters."""
    text = SECRETS[0].sub(lambda m: f"{m[1]}{m[2]}[redacted]", text)
    text = SECRETS[1].sub(
        lambda m: "[redacted]" if re.search(r"\d", m[0]) and re.search(r"[A-Za-z]", m[0]) else m[0], text
    )
    return text if len(text) <= TAIL_CHARS else "..." + text[-TAIL_CHARS:]


def notified_recently(unit: str, now: dt.datetime) -> bool:
    """Whether a line of live/alerts.log notified about `unit` in the last NOTIFY_EVERY_S seconds."""
    try:
        with ALERTS.open("rb") as f:
            f.seek(max(0, f.seek(0, os.SEEK_END) - 262144))
            lines = f.read().decode(errors="replace").splitlines()
    except OSError:
        return False
    for line in reversed(lines):
        stamp, _, rest = line.partition(" ")
        if rest.startswith(f"{unit} failed") and line.endswith(NOTIFIED):
            try:
                return (now - dt.datetime.fromisoformat(stamp)).total_seconds() < NOTIFY_EVERY_S
            except (ValueError, TypeError):
                return False
    return False


def notify(unit: str, body: str) -> None:
    env = dict(os.environ)
    if "DBUS_SESSION_BUS_ADDRESS" not in env:
        bus = Path(f"/run/user/{os.getuid()}/bus")
        if not bus.exists():
            return
        env["DBUS_SESSION_BUS_ADDRESS"] = f"unix:path={bus}"
    _run(["notify-send", "-u", "critical", "-a", "gridfc", f"gridfc: {unit} failed", body[-500:]], 10, env)


def alert(unit: str, log: Path | None) -> None:
    if unit.startswith("gridfc-alert@"):
        return
    last = sanitize(tail(log or unit_log(unit)))
    now = dt.datetime.now().astimezone()
    loud = not notified_recently(unit, now)
    line = f"{now.isoformat(timespec='seconds')} {unit} failed" + (f": {last}" if last else "")
    line = line.replace("\n", " ") + (NOTIFIED if loud else "")
    try:
        ALERTS.parent.mkdir(parents=True, exist_ok=True)
        with ALERTS.open("a") as f:
            f.write(line + "\n")
    except OSError as e:
        print(f"{line}\n(could not write {ALERTS}: {e})", file=sys.stderr)
    if not loud:
        return
    notify(unit, last or "see live/alerts.log")
    if HOOK.is_file() and os.access(HOOK, os.X_OK):
        _run([str(HOOK), unit, last], timeout=60)


def main(argv: list[str]) -> int:
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    alert(argv[0], Path(argv[1]) if len(argv) > 1 else None)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
