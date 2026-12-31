"""Day-ahead job wrapper, run by gridfc-live.service and gridfc-live-prepare.service instead of the bare job.

    uv run python -m tools.ops.live_run             the 09:50 issue (tools.ops.job gridfc.live)
    uv run python -m tools.ops.live_run --prepare   the 09:25 cache warm-up (the same with --prepare)

The job (gridfc.live, frozen by the preregistration) always runs, as a subprocess, with no timeout of its own.
Nothing the wrapper does before the job can stop it: a check that fails or crashes is a finding, not an abort.

1. Pre-flight, both runs, report only (nothing is changed, deleted or integrated):
   - the checkout is on the branch gridfc.live pushes to (its BRANCH; if that cannot be read, the current branch);
   - no git operation was left half done (index.lock, a merge, rebase, cherry-pick or revert in progress);
   - `git fetch origin BRANCH` works and origin has nothing this checkout lacks (if it has, run
     `git pull --ff-only` in the checkout before 09:50);
   - `python -m tools.frozen verify` passes.
   A finding never stops the issue, since a missed day is worse than a flagged one: it is printed, the job runs
   anyway and the wrapper ends non-zero so OnFailure= raises the alert.  At 09:25 that is 25 minutes of warning.
2. The target day is the target_day of the forecast this run's job wrote (a new live/YYYY-MM-DD.csv), so the
   wrapper never second-guesses the job's clock; only when the job wrote none is it tomorrow in Madrid.
3. Stuck files, 09:50 only: if this run's job wrote live/D.csv but it is not in HEAD (the job died before the
   commit, staged or not), the files it wrote are committed with the job's own message, but only if the forecast is
   complete (its header and 23, 24 or 25 hourly rows).  Otherwise everything is left in place.  The commit date is
   then the recovery time, a few seconds after the write, and the scoring marks the day late if that is after the
   nominal issue time.  Files that were already there before the job started are never committed by the wrapper.
4. Push recovery, 09:50 only: if the commit that added live/D.csv is not on origin/BRANCH (someone pushed to it
   after the checkout was last updated), fetch, merge origin/BRANCH and push, a few times, within a deadline well
   inside the unit's TimeoutStartSec.  A merge keeps the forecast commit and its committer date, which is the
   on-time proof; a rebase would rewrite both.  Never a force-push, never a stash.  Local changes that block the
   merge, or a conflict (the merge is then aborted), stop the recovery.  After a merge the incoming paths are
   printed; if any is outside live/, `tools.frozen verify` runs again on the merged code.

Exit status, bit flags: 0 the forecast is on origin (recoveries are printed); 2 pre-flight finding; 4 the job
failed and the forecast is not on origin; 8 the forecast is committed but not on origin; 16 the forecast was
written but is left uncommitted; 32 the recovery merge brought in code outside live/ (the frozen check result is
printed).  1 is a crash of the wrapper itself after the job.
"""

from __future__ import annotations

import argparse
import ast
import datetime as dt
import logging
import os
import re
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypeVar
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
TZ = ZoneInfo("Europe/Madrid")
PREFLIGHT, JOB_FAILED, UNPUSHED, STUCK, CODE_CHANGED = 2, 4, 8, 16, 32
PUSH_ATTEMPTS = 3
PUSH_PAUSE_S = 10.0
NET_TIMEOUT_S = 60.0  # one git fetch or push
FROZEN_TIMEOUT_S = 60.0
RECOVERY_S = 8 * 60.0  # the whole recovery after the job; the unit allows 20 minutes in all
HOURS = (23, 24, 25)
FORECAST_HEADER = ("issued_at", "code", "target_day", "nominal_issue")
FORECAST_COLUMNS = ("time_utc", "time_local", "gridfc_mw")
FORECAST_NAME = re.compile(r"\d{4}-\d{2}-\d{2}\.csv")
LEFTOVERS = {
    "index.lock": "a git process is running in the checkout or one died holding the index lock",
    "MERGE_HEAD": "a merge is in progress",
    "rebase-merge": "a rebase is in progress",
    "rebase-apply": "a rebase or git am is in progress",
    "CHERRY_PICK_HEAD": "a cherry-pick is in progress",
    "REVERT_HEAD": "a revert is in progress",
}
T = TypeVar("T")


def say(msg: str) -> None:
    print(f"[live_run {dt.datetime.now(TZ):%H:%M:%S}] {msg}", flush=True)


class Git:
    def __init__(self, root: Path) -> None:
        self.root = root

    def __call__(self, *args: str, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
        """git -C root ARGS; a timeout or a git that cannot start is a failed result (exit 124 or 127), never an
        exception.  On a timeout the whole process group gets SIGTERM (git removes its lock files), then SIGKILL."""
        cmd = ["git", "-C", str(self.root), *args]
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        try:
            p = subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env, start_new_session=True
            )
        except OSError as e:
            return subprocess.CompletedProcess(cmd, 127, "", f"git could not start: {e}")
        try:
            out, err = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            for sig, wait in ((signal.SIGTERM, 5.0), (signal.SIGKILL, None)):
                try:
                    os.killpg(p.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    out, err = p.communicate(timeout=wait)
                    break
                except subprocess.TimeoutExpired:
                    continue
            else:
                out, err = "", ""
            return subprocess.CompletedProcess(cmd, 124, out, f"{err}git {args[0]} timed out after {timeout:.0f} s")
        return subprocess.CompletedProcess(cmd, p.returncode, out, err)

    def out(self, *args: str) -> str:
        return self(*args).stdout.strip()

    def ok(self, *args: str) -> bool:
        return self(*args).returncode == 0


def guarded(what: str, findings: list[str], fn: Callable[[], T], default: T) -> T:
    """fn(), or `default` plus a finding if it raises: nothing before the job may keep the job from running."""
    try:
        return fn()
    except Exception as e:
        logging.exception("%s crashed", what)
        findings.append(f"{what} crashed: {type(e).__name__}: {e}")
        return default


def push_branch(root: Path) -> str:
    """BRANCH as gridfc/live.py defines it, read from the source so this never drifts from the frozen code."""
    tree = ast.parse((root / "gridfc" / "live.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            names, value = [node.target], node.value
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == "BRANCH" for t in names):
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                return value.value
    raise RuntimeError("gridfc/live.py defines no BRANCH string")


def resolve_branch(git: Git, findings: list[str]) -> str:
    try:
        return push_branch(git.root)
    except Exception as e:
        logging.exception("reading BRANCH from gridfc/live.py crashed")
        current = git.out("rev-parse", "--abbrev-ref", "HEAD") or "main"
        findings.append(f"could not read BRANCH from gridfc/live.py ({type(e).__name__}: {e}); using {current!r}")
        return current


def check_branch(git: Git, branch: str) -> list[str]:
    current = git.out("rev-parse", "--abbrev-ref", "HEAD")
    if current != branch:
        return [f"the checkout {git.root} is on {current!r}; gridfc.live commits only on {branch!r}"]
    return []


def check_leftovers(git: Git) -> list[str]:
    """Git state an interrupted command left behind, named and never removed."""
    found = []
    for name, why in LEFTOVERS.items():
        rel = git.out("rev-parse", "--git-path", name)
        path = Path(rel) if Path(rel).is_absolute() else git.root / rel
        if rel and path.exists():
            found.append(f"{path} exists: {why}; resolve it by hand (nothing was deleted)")
    return found


def _is_forecast_code(path: str) -> bool:
    """Paths whose change can affect the day-ahead forecast output."""
    return path.startswith("gridfc/") or path in ("esios_scale.csv", "uv.lock", "pyproject.toml")


def check_origin(git: Git, branch: str) -> list[str]:
    """Fetch only; anything on origin that HEAD lacks is reported, never integrated here."""
    r = git("fetch", "-q", "origin", branch, timeout=NET_TIMEOUT_S)
    if r.returncode:
        return [f"git fetch origin {branch} failed: {r.stderr.strip()[-1000:]}"]
    n = git.out("rev-list", "--count", f"HEAD..refs/remotes/origin/{branch}")
    if n.isdigit() and int(n):
        return [
            f"origin/{branch} has {n} commit(s) this checkout lacks; run `git -C {git.root} pull --ff-only` before"
            " 09:50, otherwise the 09:50 run must merge them after the issue"
        ]
    return []


def _only_behind_origin(findings: list[str], branch: str) -> bool:
    """True when the only pre-flight finding is origin/<branch> having commits this checkout lacks."""
    return len(findings) == 1 and findings[0].startswith(f"origin/{branch} has ")


def check_frozen(root: Path, frozen: Sequence[str]) -> list[str]:
    try:
        r = subprocess.run(frozen, cwd=root, capture_output=True, text=True, timeout=FROZEN_TIMEOUT_S, check=False)
    except (OSError, subprocess.SubprocessError) as e:
        return [f"frozen check could not run ({' '.join(frozen)}): {e}"]
    if r.returncode:
        return [f"frozen check failed ({' '.join(frozen)}, exit {r.returncode}): {r.stderr.strip()[-2000:]}"]
    return []


def preflight(git: Git, branch: str, frozen: Sequence[str]) -> list[str]:
    found: list[str] = []
    checks: list[tuple[str, Callable[[], list[str]]]] = [
        ("branch check", lambda: check_branch(git, branch)),
        ("leftover git state check", lambda: check_leftovers(git)),
        ("origin check", lambda: check_origin(git, branch)),
        ("frozen check", lambda: check_frozen(git.root, frozen)),
    ]
    for what, check in checks:
        found += guarded(what, found, check, [])
    return found


def target_files(root: Path, day: dt.date) -> list[Path]:
    """What gridfc.live writes for target day `day`, forecast first (write_forecast, esios_snapshot)."""
    return [
        root / "live" / f"{day}.csv",
        root / "live" / "weather" / f"{day}.csv",
        root / "live" / "esios" / f"{day}.csv",
    ]


def live_files(root: Path) -> set[Path]:
    live = root / "live"
    return {p for p in live.rglob("*") if p.is_file()} if live.is_dir() else set()


def header(path: Path) -> dict[str, str]:
    text = path.read_text()
    return dict(x[2:].split(": ", 1) for x in text.splitlines() if x.startswith("# ") and ": " in x)


def written_day(root: Path, new: set[Path], fallback: dt.date) -> dt.date:
    """The target day of the forecast this run's job wrote, from its header (or its name); `fallback` if none."""
    days = set()
    for p in sorted(new):
        if p.parent == root / "live" and FORECAST_NAME.fullmatch(p.name):
            try:
                days.add(dt.date.fromisoformat(header(p).get("target_day", p.stem)))
            except (OSError, UnicodeError, ValueError):
                days.add(dt.date.fromisoformat(p.stem))
    if not days:
        return fallback
    day = max(days)
    if len(days) > 1:
        say(f"the job wrote forecasts for {', '.join(map(str, sorted(days)))}; checking {day}")
    if day != fallback:
        say(f"the job wrote the forecast for {day} (the clock said {fallback}); checking {day}")
    return day


def table_problem(text: str, columns: Sequence[str], rows: Sequence[int] | None) -> str | None:
    """Why a CSV written by gridfc.live is not complete, or None: '# ' comment lines, a header starting with
    `columns`, rows with as many fields as the header, and the final newline of a finished write."""
    if not text.endswith("\n"):
        return "no final newline (the write did not finish)"
    lines = [x for x in text.splitlines() if not x.startswith("#")]
    if not lines or lines[0].split(",")[: len(columns)] != list(columns):
        return f"header is not {','.join(columns)},..."
    width = len(lines[0].split(","))
    body = lines[1:]
    if any(len(x.split(",")) != width for x in body):
        return "a row has the wrong number of fields"
    if rows is not None and len(body) not in rows:
        return f"{len(body)} rows, expected {' or '.join(map(str, rows))}"
    return None if body else "no rows"


def forecast_problem(path: Path, day: dt.date) -> str | None:
    try:
        text = path.read_text()
    except (OSError, UnicodeError) as e:
        return f"unreadable: {e}"
    meta = dict(x[2:].split(": ", 1) for x in text.splitlines() if x.startswith("# ") and ": " in x)
    missing = [k for k in FORECAST_HEADER if k not in meta]
    if missing:
        return f"header lacks {', '.join(missing)}"
    if meta["target_day"] != str(day):
        return f"target_day is {meta['target_day']}, expected {day}"
    problem = table_problem(text, FORECAST_COLUMNS, HOURS)
    if problem:
        return problem
    try:
        for x in text.splitlines():
            if x and not x.startswith(("#", "time_utc")):
                float(x.split(",")[2])
    except ValueError as e:
        return f"a gridfc_mw value does not parse: {e}"
    return None


def commit_stuck(git: Git, branch: str, day: dt.date, written: list[Path]) -> tuple[bool, list[str]]:
    """Commit the files this run's job wrote and HEAD lacks (untracked or staged); (forecast committed, messages)."""
    forecast, *others = written
    rel = forecast.relative_to(git.root)
    problem = forecast_problem(forecast, day)
    if problem:
        return False, [f"{rel} left uncommitted: it is incomplete ({problem})"]
    current = git.out("rev-parse", "--abbrev-ref", "HEAD")
    if current != branch:
        return False, [f"{rel} left uncommitted: the checkout is on {current!r}, not {branch!r}"]
    notes, files = [], [forecast]
    for f in others:
        try:
            problem = table_problem(f.read_text(), ("time_utc",), None)
        except (OSError, UnicodeError) as e:
            problem = str(e)
        if problem:
            notes.append(f"{f.relative_to(git.root)} left uncommitted: {problem}")
        else:
            files.append(f)
    rels = [str(f.relative_to(git.root)) for f in files]
    for step in (("add", "--", *rels), ("commit", "-q", "-m", f"live: forecast for {day}", "--", *rels)):
        r = git(*step)
        if r.returncode:
            return False, [*notes, f"{rel} left uncommitted: git {step[0]} failed: {r.stderr.strip()}"]
    return True, [*notes, f"recovered: committed {', '.join(rels)} as {git.out('rev-parse', '--short', 'HEAD')}"]


def on_origin(git: Git, sha: str, branch: str) -> bool:
    return git.ok("merge-base", "--is-ancestor", sha, f"refs/remotes/origin/{branch}")


def push_with_merge(
    git: Git, branch: str, sha: str, sleep: Callable[[float], None], deadline: float
) -> tuple[bool, list[str], str | None]:
    """Get `sha` onto origin/branch without rewriting it: fetch, merge origin into HEAD if needed, push.
    Returns (pushed, messages, HEAD before the first merge or None if nothing was merged)."""
    notes: list[str] = []
    merged_from: str | None = None
    if git.out("rev-parse", "--abbrev-ref", "HEAD") != branch:
        return False, [f"not pushing: the checkout is not on {branch!r}"], None
    for attempt in range(1, PUSH_ATTEMPTS + 1):
        if attempt > 1:
            sleep(PUSH_PAUSE_S)
        if time.monotonic() + 2 * NET_TIMEOUT_S > deadline:
            notes.append(f"recovery deadline reached before attempt {attempt}; giving up")
            break
        r = git("fetch", "-q", "origin", branch, timeout=NET_TIMEOUT_S)
        if r.returncode:
            notes.append(f"attempt {attempt}: fetch failed: {r.stderr.strip()}")
            continue
        if on_origin(git, sha, branch):
            return True, notes, merged_from
        if not git.ok("merge-base", "--is-ancestor", f"refs/remotes/origin/{branch}", "HEAD"):
            head = git.out("rev-parse", "HEAD")
            r = git("merge", "--no-edit", "-m", f"Merge origin/{branch} after the live forecast", f"origin/{branch}")
            if r.returncode:
                conflicted = git.ok("rev-parse", "-q", "--verify", "MERGE_HEAD")
                if conflicted:
                    git("merge", "--abort")
                why = (r.stdout + r.stderr).strip()
                return (
                    False,
                    [
                        *notes,
                        f"merge of origin/{branch} {'conflicts, aborted' if conflicted else 'refused'};"
                        f" HEAD still has the forecast commit {sha[:12]}, unpushed. git said: {why}",
                    ],
                    merged_from,
                )
            merged_from = merged_from or head
            notes.append(
                f"merged origin/{branch} into {branch} ({git.out('rev-parse', '--short', 'HEAD')}),"
                f" keeping the forecast commit {sha[:12]}"
            )
        r = git("push", "origin", f"HEAD:{branch}", timeout=NET_TIMEOUT_S)
        if r.returncode == 0 and on_origin(git, sha, branch):
            return True, [*notes, f"recovered: pushed {sha[:12]} to origin/{branch}"], merged_from
        notes.append(f"attempt {attempt}: push failed: {r.stderr.strip()}")
    return False, notes, merged_from


def merged_code(git: Git, since: str, frozen: Sequence[str]) -> int:
    """What a recovery merge brought in; CODE_CHANGED if frozen check fails or forecast code changed."""
    paths = git.out("diff", "--name-only", f"{since}..HEAD").splitlines()
    shown = ", ".join(paths[:10]) + (f" and {len(paths) - 10} more" if len(paths) > 10 else "")
    say(f"the recovery merge brought in {len(paths)} path(s): {shown or 'none'}")
    code = [p for p in paths if not p.startswith("live/")]
    if not code:
        return 0
    problems = check_frozen(git.root, frozen)
    for p in problems:
        say(p)
    forecast_code = [p for p in code if _is_forecast_code(p)]
    if problems or forecast_code:
        say(
            f"production code changed by the recovery merge: {len(code)} files"
            f" ({len(forecast_code)} forecast), frozen check: {'FAILED' if problems else 'OK'}"
        )
        return CODE_CHANGED
    say(f"INFO: recovery merge brought in {len(code)} non-forecast path(s); frozen check: OK")
    return 0


def deliver(
    git: Git,
    branch: str,
    day: dt.date,
    fresh: list[Path],
    frozen: Sequence[str],
    sleep: Callable[[float], None],
    deadline: float,
) -> int:
    """After the 09:50 job: make sure the forecast for `day` is committed and on origin. Returns exit flags."""
    forecast = target_files(git.root, day)[0]
    rel = str(forecast.relative_to(git.root))

    def not_in_head(files: list[Path]) -> list[Path]:
        return [f for f in files if f.exists() and not git.ok("cat-file", "-e", f"HEAD:{f.relative_to(git.root)}")]

    if not_in_head([forecast]):
        if forecast not in fresh:
            say(f"{rel} left uncommitted: it was there before the job started, so this run did not write it")
            return STUCK
        ok, notes = commit_stuck(git, branch, day, not_in_head(fresh))
        for n in notes:
            say(n)
        if not ok:
            return STUCK
    left = STUCK if not_in_head(fresh) else 0
    shas = git.out("log", "--diff-filter=A", "--format=%H", "--", rel).splitlines()
    if not shas:
        say(f"no commit adds {rel}")
        return left | JOB_FAILED
    sha = shas[-1]
    if on_origin(git, sha, branch):
        return left
    ok, notes, merged_from = push_with_merge(git, branch, sha, sleep, deadline)
    for n in notes:
        say(n)
    flags = left | (0 if ok else UNPUSHED)
    if merged_from:
        flags |= merged_code(git, merged_from, frozen)
    return flags


def run(
    root: Path,
    job: Sequence[str],
    frozen: Sequence[str],
    prepare: bool,
    day: dt.date,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    git = Git(root)
    findings: list[str] = []
    branch = resolve_branch(git, findings)
    findings += guarded("pre-flight", findings, lambda: preflight(git, branch, frozen), [])
    before = guarded("listing live/", findings, lambda: live_files(root), None)
    behind_only = _only_behind_origin(findings, branch)
    if behind_only:
        say(f"INFO: {findings[0]}")
    else:
        for f in findings:
            say(f"PRE-FLIGHT: {f}")
    say(f"running {' '.join(job)}" + (" despite the pre-flight findings" if findings and not behind_only else ""))
    rc = subprocess.run(job, cwd=root, check=False).returncode
    say(f"job exited {rc}")
    deadline = time.monotonic() + RECOVERY_S
    code = 0 if (not findings or behind_only) else PREFLIGHT
    if prepare:
        code |= JOB_FAILED if rc else 0
    else:
        new = live_files(root) - before if before is not None else set()
        day = written_day(root, new, day)
        fresh = [f for f in target_files(root, day) if f in new]
        flags = deliver(git, branch, day, fresh, frozen, sleep, deadline)
        code |= flags | (JOB_FAILED if rc and flags & ~CODE_CHANGED else 0)
        if rc and not flags & ~CODE_CHANGED:
            say(f"the job failed but the forecast for {day} is committed and on origin/{branch}")
    say(f"exit {code}" + ("" if code else " (ok)"))
    return code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", action="store_true", help="the 09:25 cache warm-up instead of the issue")
    a = ap.parse_args(argv)
    day = dt.datetime.now(TZ).date() + dt.timedelta(days=1)  # gridfc.live's target when the job writes nothing
    job = [sys.executable, "-m", "tools.ops.job", "gridfc.live", *(["--prepare"] if a.prepare else [])]
    frozen = [sys.executable, "-m", "tools.frozen", "verify"]
    return run(ROOT, job, frozen, a.prepare, day)


if __name__ == "__main__":
    sys.exit(main())
