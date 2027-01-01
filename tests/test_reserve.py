import datetime as dt
import subprocess

import pytest

from tools.ops import live_run, reserve, watch


def git(cwd, *a):
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=cwd, check=True, capture_output=True)


@pytest.fixture()
def checkouts(tmp_path, monkeypatch):
    """origin, the computer's checkout and another clone (GitHub's) that can publish."""
    git(tmp_path, "init", "-q", "--bare", "-b", "main", "origin")
    for name in ("cloud", "pc"):
        git(tmp_path, "clone", "-q", (tmp_path / "origin").as_uri(), name)
        if name == "cloud":
            git(tmp_path / name, "commit", "-q", "--allow-empty", "-m", "start")
            git(tmp_path / name, "push", "-q", "origin", "HEAD:main")
    monkeypatch.setattr(live_run, "ROOT", tmp_path / "pc")
    ran = []
    monkeypatch.setattr(live_run, "main", lambda argv: ran.append(argv) or 0)
    return tmp_path, ran


def publish(clone):
    day = dt.datetime.now(live_run.TZ).date() + dt.timedelta(days=1)
    (clone / "live").mkdir()
    (clone / "live" / f"{day}.csv").write_text("x")
    git(clone, "add", "-A")
    git(clone, "commit", "-q", "-m", "cloud: dayahead")
    git(clone, "push", "-q", "origin", "HEAD:main")
    return day


def test_the_reserve_does_nothing_if_github_has_issued(checkouts):
    root, ran = checkouts
    day = publish(root / "cloud")
    assert reserve.main([]) == 0
    assert ran == [] and (root / "pc" / "live" / f"{day}.csv").exists()


def test_the_reserve_issues_if_the_forecast_is_missing(checkouts):
    _, ran = checkouts
    assert reserve.main([]) == 0
    assert ran == [[]]


def test_the_reserve_issues_if_origin_cannot_be_read(checkouts):
    root, ran = checkouts
    (root / "origin").rename(root / "gone")
    reserve.main([])
    assert ran == [[]]


def test_the_preparation_always_runs(checkouts):
    root, ran = checkouts
    publish(root / "cloud")
    reserve.main(["--prepare"])
    assert ran == [["--prepare"]]


def files(hourly="2027-01-02/1050.csv", midnight="2027-01-02.csv", main="live/2027-01-03.csv"):
    return {"main": [main], "live/midnight": [midnight], "live/intraday-r3": [hourly], "live/intraday-rich": [hourly]}


@pytest.mark.parametrize(
    ("now", "kw", "count"),
    [
        ("2027-01-02T11:17", {}, 0),
        ("2027-01-02T13:00", {}, 0),
        ("2027-01-02T13:17", {}, 2),  # two hourly issues in a row are missing, of r3 and of rich
        ("2027-01-02T11:17", {"midnight": "2027-01-01.csv"}, 1),
        ("2027-01-02T11:17", {"main": "live/2027-01-02.csv"}, 1),
        ("2027-01-02T09:17", {"main": "live/2027-01-02.csv", "hourly": "2027-01-02/0850.csv"}, 0),
        ("2027-01-02T00:17", {"main": "live/2027-01-02.csv", "hourly": "2027-01-01/2350.csv"}, 0),
    ],
)
def test_watch(now, kw, count):
    at = dt.datetime.fromisoformat(now).replace(tzinfo=watch.TZ)
    assert len(watch.problems(files(**kw), at)) == count


def test_watch_does_not_cut_the_history(checkouts, monkeypatch):
    root, _ = checkouts
    publish(root / "cloud")
    monkeypatch.chdir(root / "pc")
    assert any(f.startswith("live/") for f in watch.listing("main"))
    assert not (root / "pc" / ".git" / "shallow").exists()
