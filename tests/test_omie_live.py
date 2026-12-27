"""Hermetic tests for omie.live: refusals, deadline, git plumbing, score label and replay."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from omie import backtest as bt
from omie import data as od
from omie import dataset as ds
from omie import live


def _git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)
    return r.stdout.strip()


def test_refusal_to_overwrite_existing_issue_output(tmp_path):
    origin = pd.Timestamp("2026-12-20")
    out = tmp_path / "live" / "omie"
    out.mkdir(parents=True)
    (out / "2026-12-20.csv").write_text("old\n")
    with pytest.raises(FileExistsError):
        live._write_issue_outputs(out, origin, b"new\n", b"{}\n")
    assert (out / "2026-12-20.csv").read_text() == "old\n"
    assert not (out / "2026-12-20.inputs.json").exists()
    (out / "2026-12-20.csv").unlink()
    (out / "2026-12-20.inputs.json").write_text("{}\n")
    with pytest.raises(FileExistsError):
        live._write_issue_outputs(out, origin, b"new\n", b"{}\n")
    assert (out / "2026-12-20.inputs.json").read_text() == "{}\n"


def test_refusal_after_deadline_with_injected_clock():
    origin = pd.Timestamp("2026-12-20")
    live.check_deadline(origin, pd.Timestamp("2026-12-20 11:58:00", tz=od.TZ))
    with pytest.raises(live.DeadlineError):
        live.check_deadline(origin, pd.Timestamp("2026-12-20 12:00:00", tz=od.TZ))
    with pytest.raises(live.DeadlineError):
        live.issue_live("2026-12-20", now=pd.Timestamp("2026-12-20 12:05:00", tz=od.TZ))


def test_plumbing_commit_leaves_head_and_worktree_untouched(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.name", "Test User")
    _git(repo, "config", "user.email", "test@example.com")
    (repo / "README.md").write_text("hello\n")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "initial")
    (repo / "untracked.txt").write_text("keep me\n")
    head_before = _git(repo, "rev-parse", "HEAD")
    status_before = _git(repo, "status", "--porcelain")

    sha1 = live.commit_live_files(
        repo,
        {
            "live/omie/2026-12-20.csv": b"time_utc,ours\n2026-12-21T00:00:00Z,1\n",
            "live/omie/2026-12-20.inputs.json": b'{"a": 1}\n',
        },
        branch="live/omie",
        message="live: test issue",
    )
    assert _git(repo, "rev-parse", "HEAD") == head_before
    assert _git(repo, "status", "--porcelain") == status_before
    assert not (repo / "live").exists()
    assert _git(repo, "rev-parse", "refs/heads/live/omie") == sha1
    assert _git(repo, "rev-list", "--count", sha1) == "1"  # empty root, no parent
    tree = _git(repo, "ls-tree", "-r", "--name-only", sha1).splitlines()
    assert tree == ["live/omie/2026-12-20.csv", "live/omie/2026-12-20.inputs.json"]

    sha2 = live.commit_live_files(
        repo,
        {"live/omie/SCORE.md": b"# score\n"},
        branch="live/omie",
        message="overwrite score only",
    )
    assert _git(repo, "rev-parse", "HEAD") == head_before
    assert _git(repo, "status", "--porcelain") == status_before
    assert _git(repo, "rev-parse", f"{sha2}^") == sha1
    tree2 = set(_git(repo, "ls-tree", "-r", "--name-only", sha2).splitlines())
    assert tree2 == {"live/omie/2026-12-20.csv", "live/omie/2026-12-20.inputs.json", "live/omie/SCORE.md"}
    blob = _git(repo, "show", f"{sha2}:live/omie/2026-12-20.csv")
    assert blob == "time_utc,ours\n2026-12-21T00:00:00Z,1"


def _synthetic_prices() -> pd.Series:
    idx = pd.date_range("2024-12-01", "2025-02-01", freq="h", tz=od.TZ).tz_convert("UTC")
    local = idx.tz_convert(od.TZ)
    vals = 80 + 20 * np.sin(2 * np.pi * (local.hour.to_numpy() + 6) / 24) + 3 * np.cos(local.day_of_week.to_numpy())
    return pd.Series(vals, index=idx, name="price")


def _write_issue_csv(live_dir: Path, origin: pd.Timestamp, base: float) -> None:
    rows = []
    for k in range(1, 8):
        day = origin + pd.Timedelta(days=k)
        times = pd.date_range(pd.Timestamp(day.date(), tz=od.TZ), periods=24, freq="h").tz_convert("UTC")
        local = times.tz_convert(od.TZ)
        for i, t in enumerate(times):
            rows.append(
                {
                    "time_utc": t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "local_time": local[i].strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "local_date": str(day.date()),
                    "lead": k,
                    "combo": base + i * 0.1 + k + 0.1,
                    "combo_lo80": base + i * 0.1 + k - 9.9,
                    "combo_hi80": base + i * 0.1 + k + 10.1,
                    "ours": base + i * 0.1 + k,
                    "ours_lo80": base + i * 0.1 + k - 10,
                    "ours_hi80": base + i * 0.1 + k + 10,
                    "lear": base + i * 0.1 + k + 0.5,
                    "dnn": base + i * 0.1 + k - 0.3,
                    "omip_weekly": 100.0,
                    "p_cheap": 0.25 if pd.Timestamp(day).day_of_week < 5 else np.nan,
                    "pick": str((origin + pd.Timedelta(days=2)).date()),
                }
            )
    pd.DataFrame(rows).to_csv(live_dir / f"{origin.date()}.csv", index=False)


def test_score_label_no_concluyente_below_12_weeks(tmp_path):
    live_dir = tmp_path / "live" / "omie"
    live_dir.mkdir(parents=True)
    prices = _synthetic_prices()
    origins = [pd.Timestamp("2025-01-05"), pd.Timestamp("2025-01-12")]
    for i, o in enumerate(origins):
        _write_issue_csv(live_dir, o, 90.0 + i)
    res = live.score_live(
        live_dir=live_dir,
        prices=prices,
        omip=None,
        now=pd.Timestamp("2025-01-20 14:00", tz=od.TZ),
        n_boot=20,
        write=True,
        commit=False,
        refresh=False,
    )
    md = res["markdown"]
    assert res["n_weeks"] == 2
    assert "no concluyente" in md.splitlines()[0]
    assert "2 semanas" in md.splitlines()[0]
    assert "Hourly MAE" in md
    assert "Weekly Diebold-Mariano" in md
    assert (live_dir / "SCORE.md").read_text() == md


def test_replay_2026_12_06_equals_ours_parquet(tmp_path):
    origin = pd.Timestamp("2026-12-06")
    needed = [
        bt.CACHE / "2026-12-06.npz",
        od.DATA / "prices.parquet",
        od.DATA / "weather.parquet",
        od.DATA / "omip.parquet",
        od.DATA / "forecasts" / "ours.parquet",
    ]
    if not all(p.exists() for p in needed):
        pytest.skip("cached inputs/candidates absent")
    prices = ds.load_prices()
    prices = prices[live._local_day_index(prices.index) <= origin]
    weather = ds.load_weather()
    omip = ds.load_omip()
    res = live.compute_ours(
        origin,
        prices,
        weather,
        omip,
        live_dir=tmp_path / "empty",
        cache_read=bt.CACHE,
        cache_write=tmp_path / "cache",
    )
    cur = res["frame"]
    ref = pd.read_parquet(od.DATA / "forecasts" / "ours.parquet")
    ref = ref[pd.to_datetime(ref["origin"]).dt.date == origin.date()].reset_index(drop=True)
    assert len(cur) == len(ref) == 168
    merged = cur.merge(ref, on=["lead", "time"], suffixes=("_live", "_ref"))
    assert len(merged) == len(ref)
    for col in ("yhat", "lo", "hi"):
        np.testing.assert_allclose(
            merged[f"{col}_live"].to_numpy(dtype=float),
            merged[f"{col}_ref"].to_numpy(dtype=float),
            rtol=0.0,
            atol=1e-9,
        )


def test_combination_uses_only_earlier_issues_and_keeps_our_weekly_mean():
    from omie import combo

    rng = np.random.default_rng(0)
    times = pd.date_range("2025-01-06", periods=24 * 7 * 12, freq="h", tz="UTC")
    actual = pd.Series(100 + rng.normal(0, 10, len(times)), index=times)
    origin = np.repeat(pd.date_range("2025-01-05", periods=12, freq="7D"), 24 * 7)
    base = pd.DataFrame({"origin": origin, "time": times, "lead": np.tile(np.repeat(np.arange(1, 8), 24), 12)})
    base["ours"] = actual.to_numpy() + rng.normal(0, 1, len(times))
    base["lear"] = actual.to_numpy() + rng.normal(0, 20, len(times))
    base["dnn"] = actual.to_numpy() + rng.normal(0, 20, len(times))
    res = combo.combo_frame(base, actual)
    first = res[res["origin"] == res["origin"].min()]
    assert np.allclose(first[["w_ours", "w_lear", "w_dnn"]].iloc[0], 1 / 3)
    last = res[res["origin"] == res["origin"].max()]
    assert last["w_ours"].iloc[0] > 0.8
    assert last["yhat"].mean() == pytest.approx(base[base["origin"] == base["origin"].max()]["ours"].mean())
    # Corrupting outcomes of the last issue cannot change its own combination.
    corrupt = actual.copy()
    corrupt[last["time"].to_numpy()] = 1e6
    res2 = combo.combo_frame(base, corrupt)
    assert np.array_equal(res2[res2["origin"] == res2["origin"].max()]["yhat"].to_numpy(), last["yhat"].to_numpy())


def test_refresh_prices_for_score_with_no_issues(tmp_path, monkeypatch):
    idx = pd.date_range("2026-12-01", periods=48, freq="h", tz="UTC")
    pd.DataFrame({"price": np.arange(48.0)}, index=idx).to_parquet(tmp_path / "prices.parquet")
    monkeypatch.setattr(live, "DATA", tmp_path)
    monkeypatch.setattr(od, "fetch_omie_day", lambda day: (None, None))
    s, missing = live._refresh_prices_for_score(tmp_path / "live", now=pd.Timestamp("2026-12-03 14:00", tz=live.TZ))
    assert len(s) == 48
    assert missing == []


def test_score_v2_section_counts_only_weeks_with_combo_v2(tmp_path):
    live_dir = tmp_path / "live" / "omie"
    live_dir.mkdir(parents=True)
    prices = _synthetic_prices()
    origins = [pd.Timestamp("2025-01-05"), pd.Timestamp("2025-01-12"), pd.Timestamp("2025-01-19")]
    for i, o in enumerate(origins):
        _write_issue_csv(live_dir, o, 90.0 + i)
    for o in origins[1:]:
        p = live_dir / f"{o.date()}.csv"
        f = pd.read_csv(p)
        f["combo_v2"] = f["combo"] - 0.2
        p.unlink()
        f.to_csv(p, index=False)
    v1_only = tmp_path / "v1"
    v1_only.mkdir()
    for o in origins:
        g = pd.read_csv(live_dir / f"{o.date()}.csv").drop(columns=["combo_v2"], errors="ignore")
        g.to_csv(v1_only / f"{o.date()}.csv", index=False)
    kw = dict(prices=prices, omip=None, now=pd.Timestamp("2025-01-27 14:00", tz=od.TZ), n_boot=20, commit=False)
    md = live.score_live(live_dir=live_dir, write=False, refresh=False, **kw)["markdown"]
    md1 = live.score_live(live_dir=v1_only, write=False, refresh=False, **kw)["markdown"]
    assert "Semanas puntuadas con v2: 2; sin v2: 1 (2025-01-05)" in md
    v2_md = md.split("## Retador v2")[1]
    assert "Meta v2: **no concluyente**" in v2_md or "Goal check unavailable" in v2_md
    # the v1 part of the score does not depend on the v2 columns
    assert md.split("## Retador v2")[0] == md1.split("## Retador v2")[0]


def test_weeks_issued_after_the_base_file_are_recovered(tmp_path):
    def table(rows):
        idx = pd.DatetimeIndex([m for m, _ in rows], name="monday")
        return pd.DataFrame({"settle": [v for _, v in rows], "session": "2026-01-02", "volume": 0.0}, index=idx)

    base = table([("2026-01-05", 50.0), ("2026-01-12", 60.0)]).assign(session=pd.Timestamp("2026-01-02"))
    for day, rows in {
        "2026-01-11": [("2026-01-05", 50.0), ("2026-01-12", 99.0)],
        "2026-01-18": [("2026-01-12", 60.0), ("2026-01-19", 70.0)],
        "2026-01-25": [("2026-01-26", 80.0)],
    }.items():
        (tmp_path / day).mkdir()
        table(rows).to_parquet(tmp_path / day / "omip.parquet")
    out = live._with_issued_omip(base, pd.Timestamp("2026-01-25"), tmp_path)
    assert out["settle"].to_dict() == {
        pd.Timestamp("2026-01-05"): 50.0,
        pd.Timestamp("2026-01-12"): 60.0,
        pd.Timestamp("2026-01-19"): 70.0,
    }
    assert pd.api.types.is_datetime64_any_dtype(out["session"])
