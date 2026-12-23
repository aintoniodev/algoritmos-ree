"""Mechanical guard for the preregistered experiments (PREREG*.md).

    uv run python -m tools.frozen [verify]              frozen files and count-start constants match tools/frozen.lock
    uv run python -m tools.frozen update --prereg F     the only way to rewrite the lock: F is a NEW preregistration
    uv run python -m tools.frozen init                  bootstrap the first lock; refuses once a lock exists
    uv run python -m tools.frozen append-only           issued forecasts in live/ were never modified or deleted
    uv run python -m tools.frozen branch                the live branches named in the code exist
    uv run python -m tools.frozen lock-history          every change to the lock came with a new PREREG file
    uv run python -m tools.frozen all                   verify + append-only + lock-history + branch

Exit status: 0 clean, 1 violations or refusal; findings go to stderr.  Uses only the stdlib and local git: no
network, and the forecasting packages are never imported (their constants are read with `ast`).
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
LOCK = "tools/frozen.lock"
LOCK_VERSION = 1
TZ = ZoneInfo("Europe/Madrid")
CODE_DIRS = ("gridfc", "gridfc_intraday", "gridfc_midnight")
DATA_FILES = ("esios_scale.csv", "intraday_coef.json", "intraday_rich.json", "uv.lock")
PREREG_GLOB = "PREREG*.md"


@dataclass(frozen=True)
class Experiment:
    name: str
    file: str
    constant: str
    issue_offset: timedelta  # first counted issue time = start + issue_offset (local time)


DAY_AHEAD, CORE, RICH, R3 = "day-ahead", "intraday-core", "intraday-rich", "intraday-r3"
MIDNIGHT = "midnight"
EXPERIMENTS: tuple[Experiment, ...] = (
    # COUNT_FROM is a target day; its forecast is issued the day before at 09:50 (PREREG.md).
    Experiment(DAY_AHEAD, "gridfc/live.py", "COUNT_FROM", timedelta(hours=-14, minutes=-10)),
    Experiment(CORE, "gridfc_intraday/live.py", "START", timedelta(0)),
    Experiment(RICH, "gridfc_intraday/live.py", "RICH_START", timedelta(0)),
    Experiment(R3, "gridfc_intraday/live_r3.py", "R3_START", timedelta(0)),
    # MIDNIGHT_START is a target day; its forecast is issued at 23:50 of the day before (PREREG-medianoche.md).
    Experiment(MIDNIGHT, "gridfc_midnight/live.py", "MIDNIGHT_START", timedelta(minutes=-10)),
)
BRANCH_CONSTANTS: tuple[tuple[str, str], ...] = (
    ("gridfc/live.py", "BRANCH"),
    ("gridfc_intraday/live.py", "BRANCH"),
    ("gridfc_intraday/live.py", "RICH_BRANCH"),
    ("gridfc_intraday/live_r3.py", "R3_BRANCH"),
    ("gridfc_midnight/live.py", "MIDNIGHT_BRANCH"),
)
# Which preregistration authorizes the state at HEAD b962439, used only by `init`.
BOOTSTRAP = {DAY_AHEAD: "PREREG-3.md", CORE: "PREREG-intraday.md", RICH: "PREREG-intraday-rich.md"}
# Experiments that no longer issue (PREREG-4 retired the core intraday model): a change to their files does not
# restart their count, there is none left to keep; their lock entry and count-start constant stay as they are.
RETIRED = frozenset({CORE})
REWRITTEN_BY = {
    "esios_scale.csv": "uv run python -m gridfc.esios backtest",
    "intraday_coef.json": "uv run python -m gridfc_intraday.backtest",
    "intraday_rich.json": "research/intraday_rich_exp.py",
    "uv.lock": "uv lock / uv add / uv sync --upgrade",
}
ISSUED = re.compile(r"^live/(?:weather/|esios/|series/)?\d{4}-\d{2}-\d{2}\.csv$")


class Refusal(Exception):
    """The requested lock change would break a preregistration; the message says why and what to do."""


@dataclass(frozen=True)
class Finding:
    kind: str  # changed | added | removed | constant | lock
    path: str
    detail: str = ""


@dataclass(frozen=True)
class CheckResult:
    status: str  # ok | fail | skip
    lines: tuple[str, ...]


# ------------------------------------------------------------------ frozen set


def is_prereg(path: str) -> bool:
    return "/" not in path and fnmatch.fnmatchcase(path, PREREG_GLOB)


def experiments_of(path: str) -> frozenset[str]:
    """Experiments whose forecasts or scoring a frozen path can change.  gridfc_intraday imports gridfc, but
    gridfc/ is the day-ahead's: PREREG-3.md changed gridfc/ and declared that the intraday counts go on.  The midnight
    forecast imports both and is treated the same way: PREREG-medianoche.md says what a preregistration that changes
    them owes it (measure the effect; restart MIDNIGHT_START too if the midnight forecast itself moves)."""
    if is_prereg(path):
        return frozenset()
    if path == "uv.lock":
        return frozenset({DAY_AHEAD, CORE, RICH, R3, MIDNIGHT})
    if path.startswith("gridfc_midnight/"):
        return frozenset({MIDNIGHT})
    if path.startswith("gridfc/") or path == "esios_scale.csv":
        return frozenset({DAY_AHEAD})
    if path == "intraday_coef.json":
        return frozenset({CORE})
    if path == "intraday_rich.json":
        return frozenset({RICH})
    if path == "gridfc_intraday/rich.py":
        return frozenset({RICH, R3})  # r3 builds on the rich features
    if path.startswith("gridfc_intraday/r3") or path == "gridfc_intraday/live_r3.py":
        return frozenset({R3})
    if path.startswith("gridfc_intraday/"):
        return frozenset({CORE, RICH, R3})  # live.py runs core and rich (live_r3.py imports it), all import core.py
    raise ValueError(f"{path} is not a frozen path")


def frozen_paths(root: Path) -> list[str]:
    """Every frozen file present on disk, tracked or not, as sorted POSIX paths relative to root."""
    out = [p.name for p in root.glob(PREREG_GLOB) if p.is_file()]
    out += [name for name in DATA_FILES if (root / name).is_file()]
    for d in CODE_DIRS:
        for dirpath, dirnames, filenames in os.walk(root / d):
            dirnames[:] = [n for n in dirnames if n != "__pycache__"]
            rel = Path(dirpath).relative_to(root)
            out += [(rel / f).as_posix() for f in filenames if not f.endswith(".pyc")]
    return sorted(out)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot(root: Path) -> dict[str, str]:
    return {p: sha256(root / p) for p in frozen_paths(root)}


def _assignments(source: str) -> dict[str, ast.Assign]:
    tree = ast.parse(source)
    return {
        t.id: node
        for node in tree.body
        if isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name)
    }


def read_constant(root: Path, file: str, name: str) -> str | None:
    """A module-level string constant, or the first string argument of a call (pd.Timestamp("...", tz=TZ))."""
    try:
        node = _assignments((root / file).read_text()).get(name)
    except (OSError, SyntaxError):
        return None
    if node is None:
        return None
    v = node.value
    if isinstance(v, ast.Call) and v.args:
        v = v.args[0]
    return v.value if isinstance(v, ast.Constant) and isinstance(v.value, str) else None


def masked_sha256(root: Path, file: str) -> str | None:
    """Hash of `file` with its count-start assignments blanked, so a change to those constants alone can be told
    apart from a change to the code around them (gridfc_intraday/live.py holds both intraday starts)."""
    names = {e.constant for e in EXPERIMENTS if e.file == file}
    try:
        source = (root / file).read_text()
        nodes = [n for k, n in _assignments(source).items() if k in names]
    except (OSError, SyntaxError):
        return None
    lines = source.splitlines(keepends=True)
    for n in nodes:
        end = n.end_lineno or n.lineno
        lines[n.lineno - 1 : end] = [""] * (end - n.lineno + 1)
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def start_time(value: str) -> datetime:
    return datetime.fromisoformat(value)


def now_local() -> datetime:
    return datetime.now(TZ).replace(tzinfo=None)


# ------------------------------------------------------------------ lock


@dataclass(frozen=True)
class Lock:
    files: dict[str, str]
    masked: dict[str, str]
    experiments: dict[str, dict[str, str]]  # name -> {"prereg": file, "start": constant value}


def load_lock(root: Path) -> Lock:
    f = root / LOCK
    if not f.is_file():
        raise Refusal(f"{LOCK} is missing. Restore it: git checkout -- {LOCK}")
    try:
        j = json.loads(f.read_text())
        lock = Lock(files=dict(j["files"]), masked=dict(j["masked"]), experiments=dict(j["experiments"]))
    except (ValueError, KeyError, TypeError) as e:
        raise Refusal(f"{LOCK} is malformed ({e}). Restore it: git checkout -- {LOCK}") from e
    names = {e.name for e in EXPERIMENTS}
    if j.get("version") != LOCK_VERSION or not set(BOOTSTRAP) <= set(lock.experiments) <= names:
        raise Refusal(f"{LOCK} has an unexpected version or experiment list. Restore it: git checkout -- {LOCK}")
    return lock


def render_lock(root: Path, experiments: dict[str, dict[str, str]]) -> str:
    masked = {e.file: masked_sha256(root, e.file) for e in EXPERIMENTS}
    j = {
        "version": LOCK_VERSION,
        "experiments": experiments,
        "masked": {k: v for k, v in masked.items() if v is not None},
        "files": snapshot(root),
    }
    return json.dumps(j, indent=2, sort_keys=True) + "\n"


def init(root: Path) -> str:
    """Bootstrap: only when no lock exists on disk or in HEAD, so deleting the lock cannot reopen this door."""
    if (root / LOCK).exists():
        raise Refusal(f"{LOCK} already exists; the lock changes only through `update --prereg <new PREREG file>`")
    if _git(root, "cat-file", "-e", f"HEAD:{LOCK}").returncode == 0:
        raise Refusal(f"{LOCK} is committed in HEAD; restore it with `git checkout -- {LOCK}` instead of init")
    experiments = {}
    for e in EXPERIMENTS:
        if e.name not in BOOTSTRAP:  # added after the bootstrap: enters the lock through `update`
            continue
        prereg, start = BOOTSTRAP[e.name], read_constant(root, e.file, e.constant)
        if not (root / prereg).is_file() or start is None:
            raise Refusal(f"cannot bootstrap {e.name}: {prereg} or {e.file}:{e.constant} is missing")
        experiments[e.name] = {"prereg": prereg, "start": start}
    (root / LOCK).write_text(render_lock(root, experiments))
    return f"wrote {LOCK}: " + ", ".join(f"{k} from {v['start']} ({v['prereg']})" for k, v in experiments.items())


def changed_paths(lock: Lock, current: dict[str, str]) -> list[str]:
    return sorted(p for p in set(lock.files) | set(current) if lock.files.get(p) != current.get(p))


def update(root: Path, prereg: str, now: datetime | None = None) -> str:
    """Rewrite the lock for the current tree, authorized by `prereg`, a new preregistration file at the root."""
    lock = load_lock(root)
    now = now or now_local()
    p = Path(prereg)
    name = p.name
    if (p.is_absolute() and p.parent.resolve() != root.resolve()) or (not p.is_absolute() and str(p.parent) != "."):
        raise Refusal(f"{prereg}: a preregistration lives at the repository root")
    if not is_prereg(name) or not (root / name).is_file():
        raise Refusal(f"{name}: not an existing file matching {PREREG_GLOB} at the repository root")
    if name in lock.files:
        raise Refusal(
            f"{name} is already locked: an existing preregistration cannot authorize a new state. "
            "Write a new PREREG-<N>.md and pass that one."
        )
    current = snapshot(root)
    broken = [f for f in sorted(lock.files) if is_prereg(f) and current.get(f) != lock.files[f]]
    if broken:
        raise Refusal(
            f"locked preregistrations changed or missing: {', '.join(broken)}. They are never edited or deleted; "
            f"amendments go in a new file. Restore them: git checkout -- {' '.join(map(shlex.quote, broken))}"
        )
    extra = [f for f in current if is_prereg(f) and f not in lock.files and f != name]
    if extra:
        raise Refusal(f"other unlocked preregistrations present ({', '.join(extra)}); lock one per update")

    changed = [f for f in changed_paths(lock, current) if not is_prereg(f)]
    values = {e.name: read_constant(root, e.file, e.constant) for e in EXPERIMENTS}
    locked = {k: v["start"] for k, v in lock.experiments.items()}
    affected: dict[str, list[str]] = {}
    for e in new_experiments(lock, values):  # in the code, not in the lock yet: enters it with this preregistration
        affected[e.name] = [f"new experiment, {e.constant} in {e.file}"]
    for f in changed:
        if f in lock.masked and masked_sha256(root, f) == lock.masked[f]:
            exps = {
                e.name for e in EXPERIMENTS if e.file == f and e.name in locked and values[e.name] != locked[e.name]
            }
        else:
            exps = set(experiments_of(f)) & (set(locked) | set(affected))
        for x in exps - RETIRED:
            affected.setdefault(x, []).append(f)

    problems = []
    for e in EXPERIMENTS:
        if e.name not in affected:
            continue
        old, new = locked.get(e.name), values[e.name]
        why = f"{e.name} changed ({', '.join(affected[e.name])})"
        if new is None:
            problems.append(f"{why}, but {e.constant} cannot be read from {e.file}")
        elif old is not None and start_time(new) <= start_time(old):
            problems.append(
                f"{why}, so its count restarts: set {e.constant} in {e.file} later than {old} (it is {new})"
            )
        elif start_time(new) + e.issue_offset <= now:
            problems.append(
                f"{why}: {e.constant} = {new} counts issues from {start_time(new) + e.issue_offset:%Y-%m-%d %H:%M}, "
                f"already past ({now:%Y-%m-%d %H:%M} Europe/Madrid); a new count starts with a future issue"
            )
    if problems:
        raise Refusal("refused:\n  " + "\n  ".join(problems))

    experiments = {
        e.name: {"prereg": name, "start": str(values[e.name])} if e.name in affected else lock.experiments[e.name]
        for e in EXPERIMENTS
        if e.name in affected or e.name in lock.experiments
    }
    (root / LOCK).write_text(render_lock(root, experiments))
    if not affected:
        return f"locked {name}; it authorizes no change to frozen files"
    return f"locked {name} for " + ", ".join(f"{x} from {values[x]}" for x in affected)


def new_experiments(lock: Lock, values: dict[str, str | None]) -> list[Experiment]:
    """Experiments whose count-start constant exists in the code but that the lock does not know yet."""
    return [e for e in EXPERIMENTS if e.name not in lock.experiments and values[e.name] is not None]


# ------------------------------------------------------------------ verify


def verify(root: Path) -> list[Finding]:
    try:
        lock = load_lock(root)
    except Refusal as e:
        return [Finding("lock", LOCK, str(e))]
    current = snapshot(root)
    out = []
    for f in changed_paths(lock, current):
        kind = "added" if f not in lock.files else "removed" if f not in current else "changed"
        out.append(Finding(kind, f, frozen_by(f, lock)))
    for e in EXPERIMENTS:
        value = read_constant(root, e.file, e.constant)
        if e.name not in lock.experiments:
            if value is not None:
                detail = f"{e.constant} = {value!r} starts a new experiment ({e.name}) the lock does not know yet"
                out.append(Finding("constant", e.file, detail))
            continue
        locked = lock.experiments[e.name]
        if value != locked["start"]:
            detail = f"{e.constant} is {value!r}, the lock says {locked['start']!r} ({locked['prereg']})"
            out.append(Finding("constant", e.file, detail))
    return out


def frozen_by(path: str, lock: Lock) -> str:
    if is_prereg(path):
        if path in lock.files:
            return "a preregistration: never edited or deleted"
        return "a new preregistration, not in the lock yet"
    by = "; ".join(
        f"{lock.experiments[x]['prereg']} ({x})"
        if x in lock.experiments
        else f"the new experiment {x} (not locked yet)"
        for x in sorted(experiments_of(path))
    )
    hint = f"; rewritten by `{REWRITTEN_BY[path]}`" if path in REWRITTEN_BY else ""
    return f"frozen by {by}{hint}"


def report(findings: list[Finding]) -> str:
    if any(f.kind == "lock" for f in findings):
        return "\n".join(f.detail for f in findings)
    files = [f for f in findings if f.kind != "constant"]
    width = max((len(f.path) for f in findings), default=0)
    lines = [f"{LOCK}: {len(files)} frozen file(s) differ from the preregistered state"]
    lines += [f"  {f.kind:<8} {f.path:<{width}}  {f.detail}" for f in findings]
    restore = [f.path for f in files if f.kind != "added"]
    new = [f.path for f in files if f.kind == "added" and not is_prereg(f.path)]
    new_prereg = [f.path for f in files if f.kind == "added" and is_prereg(f.path)]
    preregs = [f.path for f in files if is_prereg(f.path) and f.kind != "added"]
    exps = sorted({x for f in files for x in experiments_of(f.path)})
    lines.append("")
    if preregs:
        lines.append("Locked preregistrations are immutable: restore them; amendments go in a new PREREG-<N>.md.")
    lines.append("Undo (the usual fix; if already committed, restore from the base branch: git checkout <base> -- …):")
    if restore:
        lines.append("  git checkout -- " + " ".join(map(shlex.quote, restore)))
    if new:
        lines.append("  rm " + " ".join(map(shlex.quote, new)))
    if exps or new_prereg:
        consts = [e for e in EXPERIMENTS if e.name in exps and e.name not in RETIRED]
        bump = ", ".join(f"{e.constant} in {e.file}" for e in consts) or "the count-start constant"
        lines.append("Or, to start a new experiment on purpose (its day count restarts):")
        lines.append("  1. write a NEW PREREG-<N>.md saying what changes and why; never edit an existing PREREG file")
        lines.append(f"  2. set {bump} to the first issue made with the new state")
        lines.append(
            "  3. uv run python -m tools.frozen update --prereg PREREG-<N>.md and commit the lock with the change"
        )
    return "\n".join(lines)


# ------------------------------------------------------------------ git checks


def _git(root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)


def is_shallow(root: Path) -> bool:
    return _git(root, "rev-parse", "--is-shallow-repository").stdout.strip() == "true"


def append_only(root: Path) -> CheckResult:
    """Issued forecasts are never modified or deleted after the commit that added them."""
    if is_shallow(root):
        return CheckResult("skip", ("append-only: skipped, shallow clone (history incomplete; fetch with depth 0)",))
    r = _git(root, "log", "--no-renames", "--diff-filter=MD", "--format=commit %h %s", "--name-status", "--", "live/")
    if r.returncode:
        return CheckResult("fail", (f"append-only: git log failed: {r.stderr.strip()}",))
    bad, commit = [], ""
    for line in r.stdout.splitlines():
        if line.startswith("commit "):
            commit = line[len("commit ") :]
        elif "\t" in line:
            status, path = line.split("\t", 1)
            if ISSUED.match(path):
                bad.append(f"  {status} {path}  in commit {commit}")
    w = _git(root, "diff", "HEAD", "--no-renames", "--name-status", "--", "live/")
    for line in w.stdout.splitlines():
        status, _, path = line.partition("\t")
        if status in ("M", "D", "T") and ISSUED.match(path):
            bad.append(f"  {status} {path}  in the working tree (git checkout -- {shlex.quote(path)})")
    if not bad:
        return CheckResult("ok", ())
    head = "append-only: issued forecasts (live/D.csv, live/weather/D.csv, live/esios/D.csv) were modified or deleted:"
    tail = (
        "An issued forecast is never rewritten: a missing or wrong day is lost, not refilled. Undo working-tree "
        "changes with git checkout; a commit that did this must be reverted (git revert <commit>) before merging."
    )
    return CheckResult("fail", (head, *bad, tail))


def _prereg_changes(lines: list[str]) -> tuple[list[str], list[str]]:
    """(added, modified-or-deleted) root-level preregistrations in `git ... --name-status` output lines."""
    added, touched = [], []
    for line in lines:
        status, _, path = line.partition("\t")
        if is_prereg(path):
            (added if status == "A" else touched).append(path)
    return added, touched


def lock_history(root: Path) -> CheckResult:
    """After the commit that added it, every commit that changes the lock adds a new preregistration in the same
    commit and touches no existing one; so does the working tree."""
    if is_shallow(root):
        return CheckResult("skip", ("lock-history: skipped, shallow clone (history incomplete; fetch with depth 0)",))
    # -c: a merge lists only paths that differ from every parent, so a lock taken unchanged from one side is
    # attributed to the commit on that side (checked there), and a lock edited while resolving the merge shows up.
    r = _git(
        root,
        "log",
        "--full-history",
        "--reverse",
        "-c",
        "--no-renames",
        "--format=commit %h %p",
        "--name-status",
        "--",
        LOCK,
    )
    if r.returncode:
        return CheckResult("fail", (f"lock-history: git log failed: {r.stderr.strip()}",))
    bad, added_once = [], False
    for block in r.stdout.split("commit ")[1:]:
        head, *rest = block.splitlines()
        status = next((line.split("\t", 1)[0] for line in rest if "\t" in line), None)
        if status is None:
            continue
        sha, *parents = head.split()
        if len(parents) > 1:
            bad.append(f"  {sha}: {LOCK} edited while resolving a merge")
            continue
        if status == "A" and not added_once:
            added_once = True
            continue
        if status == "D":
            bad.append(f"  {sha}: {LOCK} deleted")
            continue
        diff = _git(root, "diff-tree", "--root", "--no-commit-id", "-r", "--no-renames", "--name-status", sha)
        added, touched = _prereg_changes(diff.stdout.splitlines())
        if touched:
            bad.append(f"  {sha}: {LOCK} changed together with an existing preregistration ({', '.join(touched)})")
        elif not added:
            bad.append(f"  {sha}: {LOCK} changed without adding a new PREREG*.md in the same commit")
    if (
        _git(root, "cat-file", "-e", f"HEAD:{LOCK}").returncode == 0
        and _git(root, "diff", "HEAD", "--quiet", "--", LOCK).returncode
    ):
        in_head = set(_git(root, "ls-tree", "--name-only", "HEAD").stdout.split())
        on_disk = {p.name for p in root.glob(PREREG_GLOB) if p.is_file()}
        _, touched = _prereg_changes(_git(root, "diff", "HEAD", "--no-renames", "--name-status").stdout.splitlines())
        if touched:
            bad.append(
                f"  working tree: {LOCK} changed together with an existing preregistration ({', '.join(touched)})"
            )
        elif not on_disk - in_head:
            bad.append(f"  working tree: {LOCK} changed without a new PREREG*.md")
    if not bad:
        return CheckResult("ok", ())
    tail = (
        f"The lock changes only through `uv run python -m tools.frozen update --prereg PREREG-<N>.md`, committed with "
        f"that new file. Otherwise undo it: git checkout -- {LOCK} (working tree); a commit listed above must be "
        "dropped from the unmerged branch (a revert is one more lock change and fails too)."
    )
    return CheckResult(
        "fail", ("lock-history: tools/frozen.lock was changed outside a new preregistration:", *bad, tail)
    )


def branches(root: Path) -> CheckResult:
    """The branches the live jobs push to exist, locally or on origin."""
    r = _git(root, "for-each-ref", "--format=%(refname)", "refs/heads", "refs/remotes/origin")
    refs = set(r.stdout.split())
    missing = []
    for file, name in BRANCH_CONSTANTS:
        b = read_constant(root, file, name)
        if b is None:
            missing.append(f"  {file}:{name} cannot be read")
        elif f"refs/heads/{b}" not in refs and f"refs/remotes/origin/{b}" not in refs:
            missing.append(f"  {file}:{name} = {b!r}: no local branch or origin/{b}")
    if not missing:
        return CheckResult("ok", ())
    if not any(x.startswith("refs/remotes/origin/") for x in refs):
        return CheckResult("skip", ("branch: skipped, no refs/remotes/origin/* in this checkout (git fetch origin)",))
    tail = "The live job would fail to push. Point the constant at an existing branch (a frozen-file change)."
    return CheckResult("fail", ("branch: live branch constants name branches that do not exist:", *missing, tail))


# ------------------------------------------------------------------ CLI


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    ap = argparse.ArgumentParser(prog="python -m tools.frozen", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("verify")
    sub.add_parser("init")
    up = sub.add_parser("update")
    up.add_argument("--prereg", required=True, help="the NEW PREREG-<N>.md that authorizes the current state")
    sub.add_parser("append-only")
    sub.add_parser("branch")
    sub.add_parser("lock-history")
    sub.add_parser("all")
    a = ap.parse_args(argv)
    cmd = a.cmd or "verify"
    try:
        if cmd == "init":
            print(init(root))
            return 0
        if cmd == "update":
            print(update(root, a.prereg))
            return 0
    except Refusal as e:
        print(f"{cmd}: {e}", file=sys.stderr)
        return 1
    status = 0
    if cmd in ("verify", "all"):
        findings = verify(root)
        if findings:
            print(report(findings), file=sys.stderr)
            status = 1
        else:
            print(f"frozen: OK, {LOCK} matches")
    checks = {
        "append-only": [append_only],
        "branch": [branches],
        "lock-history": [lock_history],
        "all": [append_only, lock_history, branches],
    }.get(cmd, [])
    for check in checks:
        res = check(root)
        if res.lines:
            print("\n".join(res.lines), file=sys.stderr)
        status |= res.status == "fail"
    return status


if __name__ == "__main__":
    sys.exit(main())
