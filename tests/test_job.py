import datetime as dt
import subprocess
import sys

import pandas as pd
import pytest

from gridfc import data
from tools.ops import job, live_run


@pytest.fixture()
def asked(monkeypatch):
    """The months asked to REE, which answers 502 (an error here) for a month that has not begun."""
    seen = []

    def fetch(first, last):
        seen.append((first, last))
        if first > job.today():
            raise RuntimeError("too many retries")
        t = pd.date_range(first, periods=12, freq="5min", tz="UTC")
        return pd.DataFrame({"Real": 30000.0, "Prevista": 1.0, "Programada": 2.0}, index=t)

    monkeypatch.setattr(data, "fetch_ree_month", fetch)
    monkeypatch.setattr(data, "DEMAND_START", "2026-11-01")
    monkeypatch.setattr(job, "today", lambda: dt.date(2026, 12, 31))
    return seen


def test_the_first_of_a_month_needs_no_data_of_that_month(asked):
    end = dt.date(2027, 1, 1)
    with pytest.raises(RuntimeError, match="too many retries"):
        data.load_ree_5min(end)
    known = data.load_ree_5min(dt.date(2026, 12, 31))
    asked.clear()
    job.skip_months_not_begun()
    pd.testing.assert_frame_equal(data.load_ree_5min(end), known)
    assert [first for first, _ in asked] == [dt.date(2026, 11, 1), dt.date(2026, 12, 1)]


def test_a_month_that_has_begun_is_asked_as_always(asked, monkeypatch):
    monkeypatch.setattr(job, "today", lambda: dt.date(2027, 1, 1))
    job.skip_months_not_begun()
    job.skip_months_not_begun()  # twice changes nothing
    data.load_ree_5min(dt.date(2027, 1, 2))
    assert asked[-1] == (dt.date(2027, 1, 1), dt.date(2027, 1, 2)) and len(asked) == 3


def test_the_module_gets_its_arguments_as_main():
    r = subprocess.run(
        [sys.executable, "-m", "tools.ops.job", "gridfc_midnight.live", "--help"],
        cwd=live_run.ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--prepare" in r.stdout and "gridfc_midnight" in r.stdout
    assert "RuntimeWarning" not in r.stderr


def test_the_0950_job_goes_through_it(monkeypatch):
    got = []
    monkeypatch.setattr(live_run, "run", lambda root, job, *a: got.append(job) or 0)
    live_run.main(["--prepare"])
    assert got[0][1:] == ["-m", "tools.ops.job", "gridfc.live", "--prepare"]
