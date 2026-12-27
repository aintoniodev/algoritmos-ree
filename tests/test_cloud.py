"""tools/cloud.py and cron/: what each part of the state holds, when a run is on time, and that the shadow cannot reach
the real branches.  Hermetic: git runs against temporary repositories."""

from __future__ import annotations

import datetime as dt
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from tools import cloud


def madrid(text: str) -> dt.datetime:
    return dt.datetime.fromisoformat(text).replace(tzinfo=cloud.TZ)


def git(*args, cwd: Path) -> str:
    who = ["-c", "user.name=t", "-c", "user.email=t@invalid"]
    return subprocess.run(
        ["git", *who, *map(str, args)], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


def test_a_part_leaves_the_research_files_out(tmp_path: Path) -> None:
    for f in (
        "dayahead.parquet",
        "backtest-production.parquet",
        "models/ridge/2026-12.pkl",
        "models-research/ridge/2026-12.pkl",
    ):
        p = tmp_path / "intraday_r3" / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    assert cloud.part_files("r3", tmp_path) == ["intraday_r3/dayahead.parquet", "intraday_r3/models"]
    with pytest.raises(RuntimeError):
        cloud.part_files("midnight", tmp_path)


@pytest.mark.parametrize(
    ("job", "now", "expected"),
    [
        ("dayahead", "2026-12-28T09:21", "2026-12-28T09:50"),
        ("dayahead", "2026-12-28T09:58", "2026-12-28T09:50"),  # late, but it can still be issued before 10:00
        ("dayahead", "2026-12-28T10:30", None),
        ("midnight", "2026-12-28T23:12", "2026-12-28T23:50"),
        ("intraday", "2026-12-28T10:43", "2026-12-28T10:50"),
    ],
)
def test_issue_time(job: str, now: str, expected: str | None) -> None:
    if expected is None:
        with pytest.raises(SystemExit):
            cloud.issue_time(job, madrid(now))
    else:
        assert cloud.issue_time(job, madrid(now)) == madrid(expected)


def test_deadlines() -> None:
    assert cloud.deadline("dayahead", "2026-12-29.csv") == madrid("2026-12-28T10:00")
    assert cloud.deadline("midnight", "2026-12-29.csv") == madrid("2026-12-29T00:00")
    assert cloud.deadline("r3", "2026-12-28/0950.csv") == madrid("2026-12-28T09:59:59")


def test_compare_file() -> None:
    a = "# issued_at: x\nh,mw\n1,100\n2,200\n"
    assert cloud.compare_file(a, a.replace("200", "206"), "mw") == (3.0, 6.0)
    assert cloud.compare_file(a, "h,mw\n1,100\n", "mw")[1] == float("inf")


def test_the_shadow_pushes_nowhere_and_drops_the_issue_of_the_computer(tmp_path: Path, monkeypatch) -> None:
    real, root = tmp_path / "real.git", tmp_path / "root"
    git("init", "-q", "--bare", "-b", "main", real, cwd=tmp_path)
    git("clone", "-q", real, root, cwd=tmp_path)
    git("checkout", "-q", "-b", "main", cwd=root)
    (root / "2026-12-28").mkdir()
    (root / "2026-12-28" / "0950.csv").write_text("theirs")
    git("add", "-A", cwd=root)
    git("commit", "-q", "-m", "x", cwd=root)
    for branch in ("main", *cloud.OUTS.values()):
        git("push", "-q", "origin", f"HEAD:{branch}", cwd=root)
    monkeypatch.setattr(cloud, "ROOT", root)
    monkeypatch.setattr(cloud, "WORK", tmp_path / "work")
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    for k in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{k}_NAME", "t")
        monkeypatch.setenv(f"GIT_{k}_EMAIL", "t@invalid")
    (tmp_path / "work").mkdir()
    env = cloud.shadow_setup()

    before = git("for-each-ref", cwd=real)
    tree = Path(env["GRIDFC_INTRADAY_R3_OUT"])
    cloud.drop_issued("r3", madrid("2026-12-28T09:50"))
    assert not (tree / "2026-12-28" / "0950.csv").exists()
    since = git("rev-parse", "HEAD", cwd=tree)
    (tree / "2026-12-28").mkdir()
    (tree / "2026-12-28" / "0950.csv").write_text("ours")
    git("add", "-A", cwd=tree)
    git("commit", "-q", "-m", "y", cwd=tree)
    git("push", "-q", "origin", "HEAD:live/intraday-r3", cwd=tree)
    assert git("for-each-ref", cwd=real) == before
    assert cloud.new_files(tree, since) == ["2026-12-28/0950.csv"]


def test_exec_logs_refused_requests_without_their_query(monkeypatch, capsys, tmp_path: Path) -> None:
    import sys

    import requests

    class Refused:
        status_code = 429

    monkeypatch.setattr(requests.Session, "request", lambda *a, **k: Refused())
    monkeypatch.setattr(sys, "argv", ["x"])
    (tmp_path / "a_job.py").write_text(
        "import sys, requests\nrequests.get('https://x.test/a?key=secret')\nprint(sys.argv[1:])\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    cloud.main(["exec", "a_job", "--model", "rich"])
    out = capsys.readouterr()
    assert "http 429" in out.err and "https://x.test/a" in out.err and "secret" not in out.err
    assert out.out == "['--model', 'rich']\n"


@pytest.mark.parametrize("reuse", [True, False])
def test_the_issue_reuses_the_weather_of_the_preparation_only_if_there_is_no_answer(
    reuse: bool, monkeypatch, capsys, tmp_path: Path
) -> None:
    import sys

    import requests

    def answer(body: bytes | None):
        def send(self, method, url, **kw):
            if body is None:
                raise requests.ConnectTimeout
            r = requests.Response()
            r.status_code, r._content = 200, body
            return r

        monkeypatch.setattr(requests.Session, "request", send)

    def job(params: str) -> str:
        monkeypatch.setattr(sys, "argv", ["x"])
        code = f"import requests\nprint(requests.get('https://api.open-meteo.com/x', params={params}, timeout=90).json())\n"
        (tmp_path / "a_job.py").write_text(code)
        cloud.main(["exec", "a_job"])
        return capsys.readouterr().out.strip()

    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.setattr(cloud, "WORK", tmp_path / "work")
    answer(b"[1]")
    assert job("{'day': 1}") == "[1]"
    if reuse:
        monkeypatch.setenv("GRIDFC_CLOUD_REUSE", "1")
    answer(b"[2]")
    assert job("{'day': 1}") == "[2]"  # a fresh answer always wins
    answer(None)
    if reuse:
        assert job("{'day': 1}") == "[2]"
    with pytest.raises(requests.ConnectTimeout):
        job("{'day': 2}" if reuse else "{'day': 1}")


def test_run_refuses_to_work_on_a_computer(monkeypatch) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.delenv("GRIDFC_CLOUD_WORK", raising=False)
    with pytest.raises(SystemExit):
        cloud.shadow_setup()


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_the_cron_starts_each_job_at_its_time_in_madrid_all_year(tmp_path: Path) -> None:
    (tmp_path / "schedule.mjs").write_text((cloud.ROOT / "cron" / "src" / "schedule.js").read_text())
    (tmp_path / "run.mjs").write_text(
        "import { jobAt, nextTick } from './schedule.mjs';\nconst out = [];\n"
        "for (let t = nextTick(Date.UTC(2026, 11, 31)); t < Date.UTC(2027, 11, 31); t = nextTick(t)) {\n"
        "  const j = jobAt(t); if (j) out.push([t, j]); }\n"
        "console.log(JSON.stringify(out));\n"
    )
    out = subprocess.run(["node", "run.mjs"], cwd=tmp_path, check=True, capture_output=True, text=True).stdout
    when: dict[str, list[dt.datetime]] = {}
    for ms, job in json.loads(out):
        when.setdefault(job, []).append(dt.datetime.fromtimestamp(ms / 1000, cloud.TZ))
    assert {f"{t:%H:%M}" for t in when["dayahead"]} == {"09:20"} and len(when["dayahead"]) == 365
    assert {f"{t:%H:%M}" for t in when["midnight"]} == {"23:10"} and len(when["midnight"]) == 365
    assert {f"{t:%d %H:%M}" for t in when["monthly"]} == {"01 00:10"} and len(when["monthly"]) == 12
    assert len(when["intraday"]) == 365 * 23 and all(t.minute == 42 and t.hour != 23 for t in when["intraday"])
    snaps = [cloud.snap_time(t + dt.timedelta(minutes=1)) for t in when["snap"]]
    assert {t.minute for t in snaps if t.hour != 9} == {7, 22, 37, 52}
    assert {f"{t:%M}" for t in snaps if t.hour == 9} == {"07", "22", "37", "45", "52"} and len(snaps) == 365 * 97
    assert len(when["web"]) == 365 * 24 and {f"{t:%H:%M}" for t in when["report"]} == {"10:15", "20:15"}
    assert len(when["price"]) == 365 * 24
    assert set(when) == {*cloud.JOBS, "price"}  # price is a workflow of its own


def test_live_publishes_on_the_real_branches_and_never_replaces_a_forecast(monkeypatch, tmp_path: Path) -> None:
    real = tmp_path / "real.git"
    git("init", "-q", "--bare", real, cwd=tmp_path)
    seed = tmp_path / "seed"
    git("clone", "-q", real, seed, cwd=tmp_path)
    (seed / "live").mkdir()
    (seed / "live" / "2026-12-28.csv").write_text("issued")
    git("add", "-A", cwd=seed)
    git("commit", "-q", "-m", "x", cwd=seed)
    for b in ("main", "live/web", "live/cloud"):
        git("push", "-q", "origin", f"HEAD:refs/heads/{b}", cwd=seed)
    run = cloud.sh

    def local(*cmd, **kw):
        return run(*(real if str(c).startswith("https://github.com/") else c for c in cmd), **kw)

    monkeypatch.setattr(cloud, "sh", local)
    monkeypatch.setattr(cloud, "WORK", tmp_path)
    for k in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{k}_NAME", "t")
        monkeypatch.setenv(f"GIT_{k}_EMAIL", "t@invalid")
    new = tmp_path / "new"
    new.write_text("cloud")
    show = lambda ref: git("show", ref, cwd=real)  # noqa: E731

    monkeypatch.delenv("GRIDFC_CLOUD_LIVE", raising=False)
    cloud.publish("dayahead", [(new, "dayahead/2026-12-29.csv")])
    assert show("live/cloud:dayahead/2026-12-29.csv") == "cloud"
    monkeypatch.setenv("GRIDFC_CLOUD_LIVE", "1")
    before = git("rev-parse", "main", cwd=real)
    cloud.publish("dayahead", [(new, "dayahead/2026-12-28.csv")])
    cloud.publish("dayahead", [(new, "trial/dayahead/2026-12-29.csv")])
    assert git("rev-parse", "main", cwd=real) == before and show("main:live/2026-12-28.csv") == "issued"
    cloud.publish("dayahead", [(new, "dayahead/2026-12-29.csv"), (new, "dayahead/series/2026-12-29.csv")])
    assert show("main:live/series/2026-12-29.csv") == "cloud"
    for text in ("one", "two"):
        new.write_text(text)
        cloud.publish("web", [(new, "web/datos.json")])
        assert show("live/web:datos.json") == text
