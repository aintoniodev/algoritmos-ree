"""tools/frozen.py: the preregistered state cannot change unnoticed.  Hermetic: temp trees and temp git repos."""

from __future__ import annotations

import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import pytest

from tools import frozen

NOW = datetime(2026, 12, 15, 12, 0)
LIVE_PY = 'BRANCH = "main"\nCOUNT_FROM = "2026-12-16"     # PREREG-3.md\n\n\ndef issue():\n    return 1\n'
INTRADAY_LIVE_PY = (
    "import pandas as pd\n"
    'TZ = "Europe/Madrid"\n'
    'BRANCH = "live/intraday"\n'
    'START = pd.Timestamp("2026-12-15 00:00", tz=TZ)\n'
    'RICH_BRANCH = "live/intraday-rich"\n'
    'RICH_START = pd.Timestamp("2026-12-22 00:00", tz=TZ)  # first issue\n'
    "                                                     # whose lags are live\n"
)
MIDNIGHT_LIVE_PY = 'MIDNIGHT_BRANCH = "live/midnight"\nMIDNIGHT_START = "2027-01-01"\n'
R3_START = 'R3_START = pd.Timestamp("2027-01-11 00:00", tz=TZ)  # PREREG-4\n'

TREE = {
    "PREREG.md": "# prereg 1\n",
    "PREREG-2.md": "# prereg 2\n",
    "PREREG-3.md": "# prereg 3\n",
    "PREREG-intraday.md": "# intraday\n",
    "PREREG-intraday-rich.md": "# rich\n",
    "uv.lock": "version = 1\n",
    "intraday_coef.json": '{"coef": {}}\n',
    "intraday_rich.json": '{"coef": {}}\n',
    "esios_scale.csv": "local_hour,factor\n0,1.06\n",
    "gridfc/__init__.py": "",
    "gridfc/features.py": "def f():\n    return 1\n",
    "gridfc/live.py": LIVE_PY,
    "gridfc_intraday/__init__.py": "",
    "gridfc_intraday/core.py": "HORIZONS = range(1, 7)\n",
    "gridfc_intraday/rich.py": "ALPHA = 10\n",
    "gridfc_intraday/live.py": INTRADAY_LIVE_PY,
    "gridfc_intraday/live_r3.py": 'R3_BRANCH = "live/intraday-r3"\n',
    "README.txt": "not frozen\n",
}


@pytest.fixture
def tree(tmp_path: Path) -> Path:
    for rel, text in TREE.items():
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    (tmp_path / "tools").mkdir()
    frozen.init(tmp_path)
    return tmp_path


def edit(root: Path, rel: str, old: str, new: str) -> None:
    f = root / rel
    text = f.read_text()
    assert old in text
    f.write_text(text.replace(old, new, 1))


def flip_byte(root: Path, rel: str) -> None:
    f = root / rel
    b = bytearray(f.read_bytes())
    b[-2] ^= 1
    f.write_bytes(bytes(b))


def findings(root: Path) -> list[tuple[str, str]]:
    return [(f.kind, f.path) for f in frozen.verify(root)]


# ------------------------------------------------------------------ verify


def test_clean_tree_passes(tree: Path) -> None:
    assert frozen.verify(tree) == []
    assert frozen.main(["verify"], root=tree) == 0


def test_lock_is_deterministic_and_sorted(tree: Path) -> None:
    text = (tree / frozen.LOCK).read_text()
    assert text == frozen.render_lock(tree, frozen.load_lock(tree).experiments)
    lock = frozen.load_lock(tree)
    assert list(lock.files) == sorted(lock.files)
    assert "README.txt" not in lock.files
    assert lock.experiments[frozen.DAY_AHEAD] == {"prereg": "PREREG-3.md", "start": "2026-12-16"}
    assert lock.experiments[frozen.RICH] == {"prereg": "PREREG-intraday-rich.md", "start": "2026-12-22 00:00"}


@pytest.mark.parametrize(
    "rel",
    ["gridfc/features.py", "PREREG-intraday.md", "uv.lock", "intraday_coef.json", "intraday_rich.json"],
)
def test_one_byte_edit_fails_and_names_the_file(tree: Path, rel: str, capsys: pytest.CaptureFixture[str]) -> None:
    flip_byte(tree, rel)
    assert findings(tree) == [("changed", rel)]
    assert frozen.main([], root=tree) == 1
    err = capsys.readouterr().err
    assert rel in err and f"git checkout -- {rel}" in err


def test_new_untracked_module_fails(tree: Path) -> None:
    (tree / "gridfc" / "new.py").write_text("x = 1\n")
    (tree / "gridfc" / "__pycache__").mkdir()
    (tree / "gridfc" / "__pycache__" / "live.cpython-312.pyc").write_bytes(b"\0")
    (tree / "gridfc" / "stray.pyc").write_bytes(b"\0")
    assert findings(tree) == [("added", "gridfc/new.py")]
    assert "rm gridfc/new.py" in frozen.report(frozen.verify(tree))


def test_deleted_frozen_file_fails(tree: Path) -> None:
    (tree / "gridfc_intraday" / "core.py").unlink()
    assert findings(tree) == [("removed", "gridfc_intraday/core.py")]


def test_report_names_the_prereg_and_the_constant_to_bump(tree: Path) -> None:
    flip_byte(tree, "intraday_coef.json")
    flip_byte(tree, "intraday_rich.json")
    flip_byte(tree, "PREREG-2.md")
    text = frozen.report(frozen.verify(tree))
    assert "frozen by PREREG-intraday.md (intraday-core)" in text
    assert "gridfc_intraday.backtest" in text
    assert any("PREREG-2.md" in line and "a preregistration: never edited" in line for line in text.splitlines())
    assert "set RICH_START in gridfc_intraday/live.py" in text
    assert "START in gridfc_intraday/live.py, " not in text and "set START" not in text  # core is retired: no count
    assert "update --prereg PREREG-<N>.md" in text


def test_constant_drift_is_reported(tree: Path) -> None:
    edit(tree, "gridfc/live.py", "2026-12-16", "2026-12-20")
    assert set(findings(tree)) == {("changed", "gridfc/live.py"), ("constant", "gridfc/live.py")}


def test_missing_or_bad_lock_fails(tree: Path) -> None:
    (tree / frozen.LOCK).write_text("{")
    assert findings(tree) == [("lock", frozen.LOCK)]
    (tree / frozen.LOCK).unlink()
    assert findings(tree) == [("lock", frozen.LOCK)]
    assert frozen.main(["verify"], root=tree) == 1


def test_init_refuses_when_a_lock_exists(tree: Path) -> None:
    with pytest.raises(frozen.Refusal, match="already exists"):
        frozen.init(tree)


# ------------------------------------------------------------------ update


def new_prereg(root: Path, name: str = "PREREG-4.md") -> str:
    (root / name).write_text("# prereg 4: the day-ahead count restarts\n")
    return name


def test_update_with_an_already_locked_prereg_refuses(tree: Path) -> None:
    edit(tree, "gridfc/live.py", "2026-12-16", "2027-01-10")
    with pytest.raises(frozen.Refusal, match="already locked"):
        frozen.update(tree, "PREREG-3.md", now=NOW)


def test_update_after_editing_a_locked_prereg_refuses(tree: Path) -> None:
    edit(tree, "PREREG-3.md", "prereg 3", "prereg 3, amended")
    with pytest.raises(frozen.Refusal, match="PREREG-3.md"):
        frozen.update(tree, new_prereg(tree), now=NOW)
    (tree / "PREREG-3.md").unlink()
    with pytest.raises(frozen.Refusal, match="changed or missing"):
        frozen.update(tree, "PREREG-4.md", now=NOW)


def test_update_with_new_prereg_and_bumped_count_succeeds(tree: Path) -> None:
    flip_byte(tree, "gridfc/features.py")
    edit(tree, "gridfc/live.py", "2026-12-16", "2027-01-10")
    assert frozen.main(["verify"], root=tree) == 1
    frozen.update(tree, new_prereg(tree), now=NOW)
    assert frozen.verify(tree) == []
    lock = frozen.load_lock(tree)
    assert lock.experiments[frozen.DAY_AHEAD] == {"prereg": "PREREG-4.md", "start": "2027-01-10"}
    assert lock.experiments[frozen.CORE]["prereg"] == "PREREG-intraday.md"
    with pytest.raises(frozen.Refusal, match="already locked"):
        frozen.update(tree, "PREREG-4.md", now=NOW)


def test_update_without_bumped_count_refuses(tree: Path) -> None:
    flip_byte(tree, "gridfc/features.py")
    with pytest.raises(frozen.Refusal, match="COUNT_FROM in gridfc/live.py later than 2026-12-16"):
        frozen.update(tree, new_prereg(tree), now=NOW)
    edit(tree, "gridfc/live.py", "2026-12-16", "2026-12-01")
    with pytest.raises(frozen.Refusal, match="later than 2026-12-16"):
        frozen.update(tree, "PREREG-4.md", now=NOW)


def test_update_refuses_a_count_start_already_past(tree: Path) -> None:
    flip_byte(tree, "gridfc/features.py")
    edit(tree, "gridfc/live.py", "2026-12-16", "2026-12-20")
    with pytest.raises(frozen.Refusal, match="already past"):
        frozen.update(tree, new_prereg(tree), now=datetime(2026, 12, 19, 10, 0))
    frozen.update(tree, "PREREG-4.md", now=datetime(2026, 12, 19, 9, 0))


def test_dependency_lock_restarts_every_count(tree: Path) -> None:
    flip_byte(tree, "uv.lock")
    edit(tree, "gridfc/live.py", "2026-12-16", "2027-01-10")
    with pytest.raises(frozen.Refusal) as e:
        frozen.update(tree, new_prereg(tree), now=NOW)
    assert "set RICH_START in" in str(e.value) and "intraday-core" not in str(e.value)  # core is retired


def test_rich_model_change_restarts_only_rich(tree: Path) -> None:
    flip_byte(tree, "intraday_rich.json")
    edit(tree, "gridfc_intraday/live.py", "2026-12-22 00:00", "2027-01-05 00:00")
    frozen.update(tree, new_prereg(tree), now=NOW)
    lock = frozen.load_lock(tree)
    assert lock.experiments[frozen.RICH] == {"prereg": "PREREG-4.md", "start": "2027-01-05 00:00"}
    assert lock.experiments[frozen.CORE] == {"prereg": "PREREG-intraday.md", "start": "2026-12-15 00:00"}
    assert frozen.verify(tree) == []


def test_other_intraday_code_restarts_rich_but_not_the_retired_core(tree: Path) -> None:
    flip_byte(tree, "gridfc_intraday/core.py")
    with pytest.raises(frozen.Refusal, match="intraday-rich changed"):
        frozen.update(tree, new_prereg(tree), now=NOW)
    edit(tree, "gridfc_intraday/live.py", "2026-12-22 00:00", "2027-01-05 00:00")
    frozen.update(tree, "PREREG-4.md", now=NOW)
    lock = frozen.load_lock(tree)
    assert lock.experiments[frozen.CORE] == {"prereg": "PREREG-intraday.md", "start": "2026-12-15 00:00"}
    assert frozen.verify(tree) == []


def _add_r3(tree: Path) -> None:
    (tree / "gridfc_intraday" / "r3.py").write_text("SHRINK = 0.5\n")
    f = tree / "gridfc_intraday" / "live_r3.py"
    f.write_text("import pandas as pd\nTZ = 'Europe/Madrid'\n" + f.read_text() + R3_START)


def test_a_new_experiment_fails_verify_until_a_new_prereg_locks_it(tree: Path) -> None:
    _add_r3(tree)
    assert ("constant", "gridfc_intraday/live_r3.py") in findings(tree)
    assert ("added", "gridfc_intraday/r3.py") in findings(tree)
    with pytest.raises(frozen.Refusal, match="already past"):
        frozen.update(tree, new_prereg(tree), now=datetime(2027, 1, 11, 0, 0))
    frozen.update(tree, "PREREG-4.md", now=NOW)
    lock = frozen.load_lock(tree)
    assert lock.experiments[frozen.R3] == {"prereg": "PREREG-4.md", "start": "2027-01-11 00:00"}
    assert lock.experiments[frozen.RICH]["prereg"] == "PREREG-intraday-rich.md"
    assert frozen.verify(tree) == []


def test_r3_code_change_restarts_only_r3(tree: Path) -> None:
    _add_r3(tree)
    frozen.update(tree, new_prereg(tree), now=NOW)
    flip_byte(tree, "gridfc_intraday/r3.py")
    with pytest.raises(frozen.Refusal, match="set R3_START in gridfc_intraday/live_r3.py later than 2027-01-11"):
        frozen.update(tree, new_prereg(tree, "PREREG-5.md"), now=NOW)
    edit(tree, "gridfc_intraday/live_r3.py", "2027-01-11 00:00", "2027-02-01 00:00")
    frozen.update(tree, "PREREG-5.md", now=NOW)
    lock = frozen.load_lock(tree)
    assert lock.experiments[frozen.R3]["prereg"] == "PREREG-5.md"
    assert lock.experiments[frozen.RICH]["prereg"] == "PREREG-intraday-rich.md"


def _add_midnight(root: Path) -> None:
    (root / "gridfc_midnight").mkdir()
    (root / "gridfc_midnight" / "live.py").write_text(MIDNIGHT_LIVE_PY)
    (root / "gridfc_midnight" / "cut.py").write_text('LAST_SAMPLE = "23:35"\n')


def test_midnight_code_restarts_only_the_midnight_count(tree: Path) -> None:
    before = frozen.load_lock(tree).experiments
    _add_midnight(tree)
    frozen.update(tree, new_prereg(tree), now=NOW)
    assert frozen.verify(tree) == []
    flip_byte(tree, "gridfc_midnight/cut.py")
    with pytest.raises(frozen.Refusal, match="midnight changed"):
        frozen.update(tree, new_prereg(tree, "PREREG-5.md"), now=NOW)
    edit(tree, "gridfc_midnight/live.py", "2027-01-01", "2027-02-01")
    frozen.update(tree, "PREREG-5.md", now=NOW)
    after = frozen.load_lock(tree).experiments
    assert after[frozen.MIDNIGHT] == {"prereg": "PREREG-5.md", "start": "2027-02-01"}
    assert {k: v for k, v in after.items() if k != frozen.MIDNIGHT} == before


def test_midnight_goes_on_when_the_packages_it_imports_change() -> None:
    assert frozen.experiments_of("gridfc_midnight/kalman.py") == {frozen.MIDNIGHT}
    for path in ("gridfc/kalman.py", "gridfc_intraday/r3.py", "esios_scale.csv", "intraday_rich.json"):
        assert frozen.MIDNIGHT not in frozen.experiments_of(path)
    assert frozen.MIDNIGHT in frozen.experiments_of("uv.lock")


def test_update_refuses_a_second_unlocked_prereg(tree: Path) -> None:
    new_prereg(tree, "PREREG-5.md")
    with pytest.raises(frozen.Refusal, match="PREREG-5.md"):
        frozen.update(tree, new_prereg(tree), now=NOW)


def test_update_refuses_a_prereg_outside_the_root(tree: Path) -> None:
    (tree / "gridfc" / "PREREG-9.md").write_text("x\n")
    with pytest.raises(frozen.Refusal, match="root"):
        frozen.update(tree, "gridfc/PREREG-9.md", now=NOW)


# ------------------------------------------------------------------ git checks


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for k, v in {"NAME": "t", "EMAIL": "t@example.invalid"}.items():
        monkeypatch.setenv(f"GIT_AUTHOR_{k}", v)
        monkeypatch.setenv(f"GIT_COMMITTER_{k}", v)
    git(tmp_path, "init", "-q", "-b", "main")
    for rel in ("live/2026-12-14.csv", "live/weather/2026-12-14.csv", "live/esios/2026-12-14.csv"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("a\n")
    (tmp_path / "live/SCORE.md").write_text("score\n")
    (tmp_path / "live/dry-run").mkdir()
    (tmp_path / "live/dry-run/2026-12-13.csv").write_text("dry\n")
    for rel, text in TREE.items():
        if rel.endswith(("live.py", "live_r3.py")):
            (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / rel).write_text(text)
    _add_midnight(tmp_path)
    git(tmp_path, "add", "-A")
    git(tmp_path, "commit", "-q", "-m", "issue")
    return tmp_path


def commit_all(root: Path, msg: str) -> None:
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", msg)


def test_append_only_clean_history_passes(repo: Path) -> None:
    (repo / "live/2026-12-15.csv").write_text("b\n")
    (repo / "live/SCORE.md").write_text("score 2\n")
    (repo / "live/dry-run/2026-12-13.csv").write_text("dry 2\n")
    commit_all(repo, "next day, rescore, dry run")
    (repo / "live/SCORE.md").unlink()
    assert frozen.append_only(repo).status == "ok"


@pytest.mark.parametrize("rel", ["live/2026-12-14.csv", "live/weather/2026-12-14.csv", "live/esios/2026-12-14.csv"])
def test_append_only_committed_modification_fails(repo: Path, rel: str) -> None:
    (repo / rel).write_text("rewritten\n")
    commit_all(repo, "rewrite")
    res = frozen.append_only(repo)
    assert res.status == "fail" and any(rel in line and "rewrite" in line for line in res.lines)


def test_append_only_committed_deletion_and_rename_fail(repo: Path) -> None:
    git(repo, "mv", "live/2026-12-14.csv", "live/2026-12-20.csv")
    git(repo, "commit", "-q", "-m", "rename")
    res = frozen.append_only(repo)
    assert res.status == "fail" and any("D live/2026-12-14.csv" in line for line in res.lines)


def test_append_only_working_tree_changes_fail(repo: Path) -> None:
    (repo / "live/weather/2026-12-14.csv").write_text("edited\n")
    (repo / "live/esios/2026-12-14.csv").unlink()
    res = frozen.append_only(repo)
    assert res.status == "fail"
    text = "\n".join(res.lines)
    assert "M live/weather/2026-12-14.csv" in text and "D live/esios/2026-12-14.csv" in text
    assert frozen.main(["append-only"], root=repo) == 1


def test_branch_found_locally(repo: Path) -> None:
    for name in ("live/intraday", "live/intraday-rich", "live/intraday-r3", "live/midnight"):
        git(repo, "branch", name)
    assert frozen.branches(repo).status == "ok"


def test_branch_missing_fails_when_remote_refs_exist(repo: Path) -> None:
    git(repo, "update-ref", "refs/remotes/origin/live/intraday", "HEAD")
    git(repo, "update-ref", "refs/remotes/origin/live/intraday-rich", "HEAD")
    git(repo, "update-ref", "refs/remotes/origin/live/intraday-r3", "HEAD")
    git(repo, "update-ref", "refs/remotes/origin/live/midnight", "HEAD")
    edit(repo, "gridfc/live.py", '"main"', '"feat/grid-forecast"')
    res = frozen.branches(repo)
    assert res.status == "fail" and any("feat/grid-forecast" in line for line in res.lines)


def test_branch_check_skips_without_remote_refs(repo: Path) -> None:
    assert frozen.branches(repo).status == "skip"


# ------------------------------------------------------------------ lock history


@pytest.fixture
def locked(repo: Path) -> Path:
    (repo / "PREREG-3.md").write_text("# prereg 3\n")
    (repo / "tools").mkdir()
    (repo / frozen.LOCK).write_text('{"state": 1}\n')
    commit_all(repo, "bootstrap the lock")
    return repo


def relock(root: Path, state: int, prereg: str | None = None) -> None:
    (root / frozen.LOCK).parent.mkdir(exist_ok=True)
    (root / frozen.LOCK).write_text(f'{{"state": {state}}}\n')
    if prereg:
        (root / prereg).parent.mkdir(parents=True, exist_ok=True)
        (root / prereg).write_text(f"# {prereg}\n")


def history(root: Path) -> tuple[str, str]:
    res = frozen.lock_history(root)
    return res.status, "\n".join(res.lines)


def test_lock_history_bootstrap_and_legit_update_pass(locked: Path) -> None:
    assert history(locked) == ("ok", "")
    relock(locked, 2, "PREREG-4.md")
    commit_all(locked, "PREREG-4")
    assert history(locked) == ("ok", "")
    assert frozen.main(["lock-history"], root=locked) == 0


def test_lock_not_yet_committed_passes(repo: Path) -> None:
    (repo / "tools").mkdir()
    (repo / frozen.LOCK).write_text("{}\n")
    assert history(repo) == ("ok", "")


def test_lock_edit_without_new_prereg_fails(locked: Path, capsys: pytest.CaptureFixture[str]) -> None:
    relock(locked, 2)
    commit_all(locked, "hand edit")
    status, text = history(locked)
    assert status == "fail" and "without adding a new PREREG*.md" in text
    assert frozen.main(["all"], root=locked) == 1
    assert "update --prereg" in capsys.readouterr().err


def test_lock_edit_with_prereg_outside_root_fails(locked: Path) -> None:
    relock(locked, 2, "docs/PREREG-4.md")
    commit_all(locked, "prereg in a subdirectory")
    assert history(locked)[0] == "fail"


def test_lock_edit_that_also_edits_an_existing_prereg_fails(locked: Path) -> None:
    relock(locked, 2, "PREREG-4.md")
    (locked / "PREREG-3.md").write_text("# prereg 3, amended\n")
    commit_all(locked, "amend in place")
    status, text = history(locked)
    assert status == "fail" and "existing preregistration (PREREG-3.md)" in text


def test_lock_delete_and_rebootstrap_fail(locked: Path) -> None:
    git(locked, "rm", "-q", frozen.LOCK)
    git(locked, "commit", "-q", "-m", "drop lock")
    status, text = history(locked)
    assert status == "fail" and "deleted" in text
    relock(locked, 9)
    commit_all(locked, "init again")
    status, text = history(locked)
    assert "deleted" in text and "without adding a new PREREG*.md" in text


def side_branch(root: Path, prereg: str | None) -> None:
    git(root, "checkout", "-q", "-b", "side")
    relock(root, 2, prereg)
    commit_all(root, "side: relock")
    git(root, "checkout", "-q", "main")
    (root / "live/2026-12-15.csv").write_text("b\n")
    commit_all(root, "main: next day")
    git(root, "merge", "-q", "--no-ff", "--no-edit", "side")


def test_merge_of_a_legit_lock_change_passes(locked: Path) -> None:
    side_branch(locked, "PREREG-4.md")
    merges = frozen._git(locked, "rev-list", "--merges", "HEAD").stdout.split()
    assert len(merges) == 1
    assert history(locked) == ("ok", "")


def test_merge_of_a_bad_lock_change_fails(locked: Path) -> None:
    side_branch(locked, None)
    status, text = history(locked)
    assert status == "fail" and "without adding" in text


def test_lock_edited_while_resolving_a_merge_fails(locked: Path) -> None:
    git(locked, "checkout", "-q", "-b", "side")
    (locked / "live/2026-12-15.csv").write_text("b\n")
    commit_all(locked, "side: next day")
    git(locked, "checkout", "-q", "main")
    (locked / "live/2026-12-16.csv").write_text("c\n")
    commit_all(locked, "main: next day")
    git(locked, "merge", "-q", "--no-ff", "--no-commit", "side")
    relock(locked, 7)
    commit_all(locked, "merge side")
    status, text = history(locked)
    assert status == "fail" and "while resolving a merge" in text


def test_lock_working_tree(locked: Path) -> None:
    relock(locked, 2)
    status, text = history(locked)
    assert status == "fail" and "working tree" in text
    relock(locked, 2, "PREREG-4.md")
    assert history(locked) == ("ok", "")
    git(locked, "add", "-A")
    assert history(locked) == ("ok", "")
    (locked / "PREREG-3.md").write_text("# prereg 3, amended\n")
    status, text = history(locked)
    assert status == "fail" and "PREREG-3.md" in text


def test_lock_history_skips_on_a_shallow_clone(locked: Path, tmp_path_factory: pytest.TempPathFactory) -> None:
    relock(locked, 2, "PREREG-4.md")
    commit_all(locked, "PREREG-4")
    dst = tmp_path_factory.mktemp("shallow") / "clone"
    git(locked, "clone", "-q", "--depth", "1", f"file://{locked}", str(dst))
    res = frozen.lock_history(dst)
    assert res.status == "skip" and "shallow" in res.lines[0]
    assert frozen.append_only(dst).status == "skip"


# ------------------------------------------------------------------ the real repository


def test_real_repo_matches_the_lock() -> None:
    found = frozen.verify(frozen.ROOT)
    assert found == [], frozen.report(found)


def test_real_repo_lock_was_not_hand_edited() -> None:
    lock = frozen.load_lock(frozen.ROOT)
    assert (frozen.ROOT / frozen.LOCK).read_text() == frozen.render_lock(frozen.ROOT, lock.experiments)


def test_real_repo_issued_forecasts_are_append_only() -> None:
    if shutil.which("git") is None or frozen.is_shallow(frozen.ROOT):
        pytest.skip("needs full git history: shallow clone (fetch with depth 0)")
    res = frozen.append_only(frozen.ROOT)
    assert res.status == "ok", "\n".join(res.lines)


def test_real_repo_lock_changed_only_with_new_preregs() -> None:
    if shutil.which("git") is None or frozen.is_shallow(frozen.ROOT):
        pytest.skip("needs full git history: shallow clone (fetch with depth 0)")
    res = frozen.lock_history(frozen.ROOT)
    assert res.status == "ok", "\n".join(res.lines)


def test_real_repo_live_branches_exist() -> None:
    res = frozen.branches(frozen.ROOT)
    if res.status == "skip":
        pytest.skip("no refs/remotes/origin/* in this checkout, so branch existence cannot be checked")
    assert res.status == "ok", "\n".join(res.lines)
