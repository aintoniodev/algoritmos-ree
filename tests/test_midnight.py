"""The midnight forecast (gridfc_midnight, PREREG-medianoche.md): the 23:50 cut, the Kalman state and the fallbacks.

Hermetic.  `World` is about 14 months of invented demand and weather behind gridfc's loaders, so `run.prepare` and
`run.issue` run as they do every night.  The cut test corrupts everything the 23:50 issue may not know and requires a
bit-identical forecast; its control corrupts the last sample it may know and requires a different one."""

from __future__ import annotations

import contextlib
import copy
import datetime as dt
import json
import shutil
import subprocess
from collections.abc import Iterator

import numpy as np
import pandas as pd
import pytest

from gridfc import data as gd
from gridfc import dataset as gds
from gridfc import esios
from gridfc.data import CITIES, EXTRA_MODELS, EXTRA_VARS, TZ, WEATHER_MODEL, WEATHER_VARS
from gridfc.dataset import LeakError
from gridfc_midnight import cut, design, kalman, layers, live, run, store, weather

CITY = [c[0] for c in CITIES]
TARGETS = ("2025-10-26", "2026-03-29", "2026-12-16")  # both clock changes, and a working day
JMA_VARS = ["temperature_2m_previous_day2", "temperature_2m"]


def after(s, t, inclusive=False):
    """Corrupt a series or frame from t on (after t, unless inclusive)."""
    k = (s.index >= t) if inclusive else (s.index > t)
    out = s.copy()
    out[k] = out[k] * 1.7 + 999
    return out


class World:
    """Raw inputs from `days` before the target to 3 days after it, as if everything had already been published."""

    def __init__(self, target: str, days: int = 430):
        self.target, rng = target, np.random.default_rng(7)
        D = pd.Timestamp(target)
        a, b = cut.at(D - pd.Timedelta(days=days), "00:00"), cut.at(D + pd.Timedelta(days=3), "00:00")
        idx = pd.date_range(a, b, freq="1h", inclusive="left")
        n = len(idx)
        loc = idx.tz_convert(TZ)
        hour, doy = loc.hour.to_numpy(), loc.dayofyear.to_numpy()
        noise = lambda k, sd: np.convolve(rng.normal(0, sd, n + k), np.ones(k) / np.sqrt(k), "valid")[:n]  # noqa: E731
        t = 15 - 9 * np.cos(2 * np.pi * (doy - 20) / 365) + 5 * np.sin(2 * np.pi * (hour - 9) / 24) + noise(72, 2.0)
        sun = np.clip(np.sin(np.pi * (hour - 6) / 13), 0, None) * 700
        level = 26000 + 4500 * np.sin(np.pi * np.clip(hour - 5, 0, 18) / 18) - 2500 * (loc.dayofweek >= 5)
        y = level + 160 * np.abs(t - 18) + noise(24, 250)
        self.hourly = pd.Series(y, index=idx)
        i5 = pd.date_range(a, b, freq="5min", inclusive="left")
        x5 = np.interp(np.arange(len(i5)) / 12, np.arange(n) + 0.5, y) + rng.normal(0, 40, len(i5))
        self.ree5 = pd.DataFrame({"Real": x5, "Prevista": x5 * 1.01, "Programada": x5 * 0.99}, index=i5)
        base = {
            "temperature_2m": t,
            "shortwave_radiation": sun,
            "cloud_cover": np.clip(50 + noise(24, 25), 0, 100),
            "relative_humidity_2m": np.clip(60 + noise(24, 15), 5, 100),
            "wind_speed_10m": np.clip(10 + noise(24, 5), 0, None),
            "precipitation": np.clip(noise(12, 1), 0, None),
            "surface_pressure": 1000 + noise(48, 6),
        }
        frame = lambda keys: pd.DataFrame(  # noqa: E731
            {k: base[k[-1]] + rng.normal(0, 1, n) for k in keys}, index=idx, columns=pd.MultiIndex.from_tuples(keys)
        )
        self.w48 = frame([(c, v) for c in CITY for v in WEATHER_VARS if v in base])
        self.extra = frame([(m, c, v) for m in EXTRA_MODELS for c in CITY for v in EXTRA_VARS])
        self.g0 = frame([(c, v) for c in CITY for v in weather.VARS])
        w24 = frame([(m, c, v) for m in (WEATHER_MODEL, *EXTRA_MODELS) for c in CITY for v in weather.VARS])
        self.w24 = w24.set_axis(["|".join(k) for k in w24.columns], axis=1)
        self.e1775 = pd.Series(y / 1.06 + noise(24, 200), index=idx)
        self.esios_real = pd.Series(y / 1.06 + rng.normal(0, 30, n), index=idx)
        self.base = pd.DataFrame({k: y + noise(24, 500) for k in ("k2", "mlp", "gbm")}, index=idx)

    def corrupted(self) -> World:
        """Everything not published at D-1 23:50 replaced by nonsense."""
        w, D = copy.copy(self), self.target
        c, h23, end = cut.sample_cut(D), cut.at(cut.eve(D), "23:00"), cut.day_end(D)
        w.ree5 = after(self.ree5, c)
        w.esios_real = after(self.esios_real, h23, inclusive=True)
        w.g0 = after(self.g0, cut.at(cut.eve(D), "15:35"))
        for f in ("w48", "extra", "e1775", "base"):
            setattr(w, f, after(getattr(self, f), end, inclusive=True))
        # 24 h-lead values at T come from the newest 6-hourly run started by T - 24 h: the 18Z of D-1 is not out yet
        started = self.w24.index.floor("6h") - pd.Timedelta(hours=24)
        k = started >= pd.Timestamp(cut.eve(D), tz="UTC") + pd.Timedelta(hours=18)
        w.w24 = self.w24.copy()
        w.w24[k] = -77.0
        return w

    def last_sample_moved(self) -> World:
        w = copy.copy(self)
        w.ree5 = self.ree5.copy()
        w.ree5.loc[cut.sample_cut(self.target), "Real"] += 500
        return w

    def install(self, mp: pytest.MonkeyPatch, folder) -> None:
        till = lambda d, end: d if end is None else d[d.index < cut.day_end(end)]  # noqa: E731
        empty = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
        jma = pd.DataFrame(
            np.nan, index=self.w48.index[:1], columns=pd.MultiIndex.from_product([CITY, JMA_VARS]), dtype=float
        )
        mp.setattr(store, "DATA", folder)
        mp.setattr(gd, "legacy_calibrated_5min", lambda: empty)
        mp.setattr(gd, "load_ree_5min", lambda end=None: till(self.ree5, end))
        for mod in (gd, gds):
            mp.setattr(mod, "load_weather", lambda end=None: till(self.w48, end))
            mp.setattr(mod, "load_weather_extra", lambda end=None: till(self.extra, end))
            mp.setattr(mod, "load_weather_gfs_day0", lambda end=None: till(self.g0, end))
            mp.setattr(mod, "load_weather_jma", lambda: jma)
        mp.setattr(weather, "load", lambda end, start=None: (till(self.w24, end), []))
        mp.setattr(store, "esios_hourly", lambda end: (till(self.e1775, end), self.esios_real))
        gds.load_dataset.cache_clear()


def fake_month(target: str) -> dict:
    """Corrections with random coefficients and fixed weights: every path of the forecast is exercised."""
    rng = np.random.default_rng(1)
    days = pd.date_range("2026-01-01", periods=30)
    s = pd.Series(1.0, index=pd.date_range("2026-01-01", periods=30 * 24, freq="1h", tz="UTC"))
    names = layers.error_features(
        layers.matrix(s).reindex(days).fillna(1.0), s, pd.Series(1.0, days), pd.Series(1.0, days)
    )[2]
    k = len(names)
    c = {
        n: layers.Correction(rng.normal(0, 0.05, (24, k)), np.ones((24, k)), np.zeros((24, k)), np.zeros(24))
        for n in layers.CORRECTED
    }
    w = {p: {b: dict.fromkeys(ms, 1 / len(ms)) for b in layers.BLOCKS} for p, ms in layers.POOLS.items()}
    mix = {p: dict.fromkeys(range(1, 7), 0.5) for p in layers.POOLS}
    return {"month": target[:7], "corrections": c, "weights": w, "mix": mix, "ree": True}


def start_state(world: World) -> kalman.State:
    """A Kalman state labelled 12 days before the target, from the clean data of its own past."""
    until = pd.Timestamp(world.target) - pd.Timedelta(days=12)
    ds = gds.load_dataset(end=until.date())
    n = cut.night_pair(world.ree5["Real"][: cut.day_end(until)])
    P, _, scale = design.packed(ds, *n, filled=True)
    k = len(P["cols"])
    rng = np.random.default_rng(3)
    mu = np.nan_to_num(np.nanmean(P["M"].astype(float), axis=0))
    sd = np.nan_to_num(np.nanstd(P["M"].astype(float), axis=0))
    p = kalman._basis(P, np.arange(2), mu, np.where(sd > 0, sd, 1.0))[0].shape[1]
    assert p >= k
    day = np.datetime64(until.date(), "D")
    theta = np.tile(np.r_[1.0, rng.normal(0, 1e-4, p - 1)], (24, 1))
    cov = np.tile(np.eye(p) * 1e-5, (24, 1, 1))
    return kalman.State(theta, cov, np.repeat(day, 24), day, day, mu, np.where(sd > 0, sd, 1.0), list(P["cols"]), scale)


def seed(w: World, S: kalman.State, folder) -> None:
    """What earlier nights leave behind: the state, the forecasts up to its label and the month's fits."""
    store.save_state(S)
    last = cut.day_end(str(S.day)) - pd.Timedelta(hours=1)
    store.write_parquet(pd.DataFrame({"kf": [1.0]}, index=pd.DatetimeIndex([last])), folder / "kf.parquet")
    store.save_month(w.target[:7], fake_month(w.target))


@pytest.fixture(params=TARGETS)
def world(request, tmp_path, monkeypatch) -> Iterator[World]:
    w = World(request.param)
    w.install(monkeypatch, tmp_path)
    seed(w, start_state(w), tmp_path)
    yield w
    shutil.rmtree(tmp_path / "state")


def forecast(w: World, folder, seed_from) -> tuple[pd.DataFrame, dict, dict]:
    """prepare at 23:20 and issue at 23:50 on this world, each world with its own copy of the state."""
    with pytest.MonkeyPatch.context() as mp:
        folder.mkdir()
        for name in ("state", "months"):
            (folder / name).mkdir()
            for f in (seed_from / name).iterdir():
                (folder / name / f.name).write_bytes(f.read_bytes())
        (folder / "kf.parquet").write_bytes((seed_from / "kf.parquet").read_bytes())
        w.install(mp, folder)
        pack = run.prepare(w.target, cut.at(cut.eve(w.target), "23:20"))
        out, meta = run.issue(pack, w.ree5["Real"], w.base[w.base.index < cut.day_end(w.target)])
    shutil.rmtree(folder)  # 50 MB of states
    return out, meta, pack


# ------------------------------------------------------------------ the cut
def test_nothing_after_the_cut_moves_the_forecast(world, tmp_path):
    clean, meta, pack = forecast(world, tmp_path / "a", tmp_path)
    assert meta["published"] == "MID" and meta["notes"] == [] and clean.notna().all().all()
    assert len(clean) == {"2025-10-26": 25, "2026-03-29": 23}.get(world.target, 24)
    bad = world.corrupted()
    dirty, meta2, pack2 = forecast(bad, tmp_path / "b", tmp_path)
    assert meta2 == meta
    pd.testing.assert_frame_equal(clean, dirty, check_exact=True)
    np.testing.assert_array_equal(pack["state"].theta, pack2["state"].theta)
    # control: the last sample that may be read reaches every member and every candidate
    moved = run.issue(pack, world.last_sample_moved().ree5["Real"], world.base[: clean.index[-1]])[0]
    for c in ("kf", "k2", "mlp", "gbm", "ree", "simple", "mid", "midree"):
        assert not np.array_equal(clean[c], moved[c]), c
    np.testing.assert_array_equal(clean["k2_raw"], moved["k2_raw"])


def test_late_hours_are_those_of_the_18z_run():
    for day in ("2026-07-15", "2026-12-15"):
        idx = pd.date_range(cut.at(day, "00:00"), cut.day_end(day), freq="1h", inclusive="left")
        run_of = idx.floor("6h") - pd.Timedelta(hours=24)
        unpublished = run_of >= pd.Timestamp(cut.eve(day), tz="UTC") + pd.Timedelta(hours=18)
        np.testing.assert_array_equal(cut.late(idx), unpublished)


@pytest.fixture
def audited(tmp_path, monkeypatch):
    w = World("2026-12-16", days=60)
    w.install(monkeypatch, tmp_path)
    D = w.target
    real5 = w.ree5["Real"][: cut.sample_cut(D)]
    ds = gds.load_dataset(end=pd.Timestamp(D).date(), asof=cut.sample_cut(D))
    return w, dict(ds=ds, target=D, real5=real5, weather48=ds.weather, series={"k2": w.base.k2[: ds.index[-1]]})


def test_audit_passes_on_the_allowed_data(audited):
    cut.audit(**audited[1])


@pytest.mark.parametrize("what", ["real5", "hour 23", "m9", "obs", "rows", "weather", "series"])
def test_audit_refuses_each_kind_of_later_data(audited, what):
    w, kw = audited
    D, ds = w.target, copy.copy(kw["ds"])
    h23 = cut.at(cut.eve(D), "23:00")
    kw["ds"] = ds
    if what == "real5":
        kw["real5"] = w.ree5["Real"][: cut.at(cut.eve(D), "23:40")]
    elif what == "hour 23":
        ds.y_raw = ds.y_raw.copy()
        ds.y_raw[h23] = 27000.0
    elif what == "m9":
        ds.m9 = pd.concat([ds.m9, pd.Series([27000.0], index=[pd.Timestamp(D)])])
    elif what == "obs":
        ds.obs = ds.obs.copy()
        ds.obs.loc[h23, "t"] = 10.0
    elif what == "rows":
        kw["target"] = str((pd.Timestamp(D) - pd.Timedelta(days=1)).date())
    elif what == "weather":
        ds.weather = ds.weather + 1.0
    else:
        kw["series"] = {"k2": w.base.k2}
    with pytest.raises(LeakError):
        cut.audit(**kw)


# ------------------------------------------------------------------ Kalman state
def test_night_by_night_equals_one_walk(tmp_path, monkeypatch):
    w = World("2026-12-16")
    w.install(monkeypatch, tmp_path)
    S = start_state(w)
    ds = gds.load_dataset(end=pd.Timestamp("2026-12-15").date())
    P, term, _ = design.packed(ds, *cut.night_pair(w.ree5["Real"]), filled=True, scale=S.scale)
    whole, one = S.copy(), S.copy()
    f1 = kalman.advance(whole, P, term, "2026-12-14")
    parts = []
    for d in pd.date_range("2026-12-05", "2026-12-14"):
        parts.append(kalman.advance(one, P, term, d))
        one.save(tmp_path / "s.npz")
        one = kalman.State.load(tmp_path / "s.npz")
    pd.testing.assert_series_equal(f1, pd.concat(parts), check_exact=True)
    np.testing.assert_array_equal(whole.theta, one.theta)
    np.testing.assert_array_equal(whole.cov, one.cov)
    (tmp_path / "s.npz").unlink()
    assert whole.day == one.day == np.datetime64("2026-12-14")
    one.cols = one.cols[::-1]
    with pytest.raises(ValueError, match="another design"):
        kalman.forecast(one, P, term)


# ------------------------------------------------------------------ monthly fits
def test_monthly_fits_read_nothing_after_two_days_before_the_month():
    idx = pd.date_range("2024-01-01", "2025-08-31 23:00", freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    y = pd.Series(28000 + 3000 * np.sin(2 * np.pi * idx.hour / 24) + rng.normal(0, 300, len(idx)), index=idx)
    p = y * (1 + pd.Series(rng.normal(0, 0.02, len(idx)), index=idx).rolling(24, min_periods=1).mean())
    r5 = y.resample("5min").ffill()
    month, end = pd.Period("2025-06", "M"), cut.at("2025-05-31", "00:00")  # last day read: 30 May

    def fits(y, p, r5):
        P = layers.matrix(p)
        A, R, _ = layers.error_features(P, y, *cut.night_pair(r5))
        c = layers.fit_correction(A, R, P.index, month)
        r3 = pd.DataFrame({"r3": p * 0.5 + y * 0.5, "h": idx.tz_convert(TZ).hour + 1})
        return c, layers.fit_mix(p, r3[r3.h <= 6], y, month)

    c, m = fits(y, p, r5)
    c2, m2 = fits(after(y, end, True), after(p, end, True), after(r5, end, True))
    assert m == m2 and any(m.values())
    for k, v in vars(c).items():
        np.testing.assert_array_equal(v, getattr(c2, k))
    early = end - pd.Timedelta(hours=1)
    c3, _ = fits(after(y, early, True), p, r5)
    assert not np.array_equal(c.beta, c3.beta)


def test_month_file_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "DATA", tmp_path)
    m = fake_month("2026-12-16")
    store.save_month("2026-12", m)
    r = store.load_month("2026-12")
    assert r["weights"] == m["weights"] and r["mix"] == m["mix"]
    np.testing.assert_array_equal(r["corrections"]["k2"].beta, m["corrections"]["k2"].beta)
    assert store.load_month("2027-01") is None


# ------------------------------------------------------------------ fallbacks
@pytest.fixture(scope="module")
def night(tmp_path_factory):
    """One prepared night, shared: (world, pack, morning forecasts)."""
    root = tmp_path_factory.mktemp("night")
    w = World("2026-12-16")
    with pytest.MonkeyPatch.context() as mp:
        w.install(mp, root)
        seed(w, start_state(w), root)
        pack = run.prepare(w.target, cut.at(cut.eve(w.target), "23:20"))
        shutil.rmtree(root / "state")
    return w, pack, w.base[w.base.index < cut.day_end(w.target)]


def _r3(target) -> pd.DataFrame:
    idx = pd.date_range(cut.at(target, "00:00"), periods=6, freq="1h")
    return pd.DataFrame({"r3": 20000.0, "h": range(1, 7)}, index=idx)


def test_r3_moves_only_the_first_six_hours(night):
    w, pack, base = night
    out, meta = run.issue(pack, w.ree5["Real"], base)
    mixed, m = run.add_r3(out, _r3(w.target), pack, meta)
    assert m["r3"] == "used"
    np.testing.assert_allclose(mixed["mid"].iloc[:6], (out["mid"].iloc[:6] + 20000) / 2)
    pd.testing.assert_series_equal(mixed["mid"].iloc[6:], out["mid"].iloc[6:])
    pd.testing.assert_series_equal(mixed["simple"], out["simple"])
    alone, m = run.add_r3(out, None, pack, meta)
    assert m["r3"] == "missing" and "r3" in " ".join(m["notes"])
    pd.testing.assert_series_equal(alone["mid"], out["mid"])


def test_without_kalman_simple_is_published(night):
    w, pack, base = night
    out, meta = run.issue(dict(pack, state=None), w.ree5["Real"], base)
    assert meta["published"] == "SIMPLE" and "kalman" in meta["notes"][0]
    pd.testing.assert_series_equal(out["mid"], out["simple"], check_names=False)
    pd.testing.assert_series_equal(out["midree"], out["simple"], check_names=False)
    mixed, _ = run.add_r3(out, _r3(w.target), pack, meta)
    pd.testing.assert_series_equal(mixed["mid"], out["simple"], check_names=False)


def test_without_1775_only_midree_changes(night):
    w, pack, base = night
    full, _ = run.issue(pack, w.ree5["Real"], base)
    out, meta = run.issue(dict(pack, ree=None), w.ree5["Real"], base)
    assert meta["published"] == "MID" and "1775" in meta["notes"][0]
    pd.testing.assert_series_equal(out["mid"], full["mid"])
    np.testing.assert_allclose(out["midree"], 0.8 * out["mid"] + 0.2 * out["kf"])


def test_without_24h_weather_the_48h_forecast_stays(night, tmp_path, monkeypatch):
    w, pack, base = night
    w.install(monkeypatch, tmp_path)
    ds = weather.apply(pack["ds"], pd.DataFrame(index=pack["ds"].index), w.extra)
    assert set(weather.coverage(pd.DataFrame(index=w.w24.index), w.target).values()) == {0.0}
    late = ds.weather.loc[cut.late(ds.index)]
    pd.testing.assert_frame_equal(late, pack["weather48"].loc[cut.late(ds.index)])
    cover = dict.fromkeys(pack["coverage24"], 0.0)
    _, meta = run.issue(dict(pack, coverage24=cover), w.ree5["Real"], base)
    assert meta["published"] == "MID" and any("48h in its place" in n for n in meta["notes"])


def test_missing_member_or_k2(night):
    w, pack, base = night
    k = base.index >= cut.at(w.target, "00:00")
    out, meta = run.issue(pack, w.ree5["Real"], base.assign(gbm=base["gbm"].mask(k)))
    assert meta["published"] == "SIMPLE" and out["mid"].notna().all()
    with pytest.raises(RuntimeError, match="no 09:50 forecast"):
        run.issue(pack, w.ree5["Real"], base.assign(k2=base["k2"].mask(k)))


def test_a_full_disk_does_not_cost_the_kalman_ridge(tmp_path, monkeypatch):
    w = World("2026-12-16")
    w.install(monkeypatch, tmp_path)
    seed(w, start_state(w), tmp_path)

    def full(*a):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(store, "save_state", full)
    pack = run.prepare(w.target, cut.at(cut.eve(w.target), "23:20"))
    assert pack["state"].day == np.datetime64("2026-12-14") and "not saved" in pack["notes"][0]
    shutil.rmtree(tmp_path / "state")


def test_a_state_newer_than_the_stored_forecasts_is_not_used(tmp_path, monkeypatch):
    """It would leave days without a Kalman forecast in the history the monthly weights are fitted on."""
    monkeypatch.setattr(store, "DATA", tmp_path)
    assert store.kf_end() == dt.date.min
    last = cut.at("2026-12-10", "23:00")
    store.write_parquet(pd.DataFrame({"kf": [1.0]}, index=pd.DatetimeIndex([last])), tmp_path / "kf.parquet")
    assert store.kf_end() == dt.date(2026, 12, 10)
    one = np.zeros(1)
    for d in ("2026-12-10", "2026-12-12"):
        day = np.datetime64(d)
        store.save_state(kalman.State(one, one, np.array([day]), day, day, one, one, ["a"], 1.0))
    assert store.newest_state(dt.date(2026, 12, 14), dt.date(2026, 11, 1)).day == np.datetime64("2026-12-12")
    used = store.newest_state(min(dt.date(2026, 12, 14), store.kf_end()), dt.date(2026, 11, 1))
    assert used.day == np.datetime64("2026-12-10")


def test_replay_refuses_the_production_folder(monkeypatch):
    monkeypatch.delenv("GRIDFC_MIDNIGHT_DATA", raising=False)
    with pytest.raises(SystemExit):
        run.main(["replay", "2026-12-16"])


# ------------------------------------------------------------------ the job
@pytest.fixture
def job(night, tmp_path, monkeypatch):
    """The live job on the shared night, with a clock, r3's folder and a morning forecast under tmp_path."""
    w, pack, base = night
    eve = cut.eve(w.target)
    clock = [cut.issue_time(w.target)]
    monkeypatch.setattr(live, "now_utc", lambda: clock[0])
    monkeypatch.setattr(live.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + pd.Timedelta(seconds=s)))
    monkeypatch.setattr(live, "fetch_5min", lambda a, b: w.ree5[["Real"]][: clock[0] - pd.Timedelta(minutes=15)])
    monkeypatch.setattr(live, "OUT", tmp_path / "out")
    monkeypatch.setattr(store, "R3_LIVE", tmp_path / "r3")
    monkeypatch.setattr(store, "LIVE_DA", tmp_path / "live")
    monkeypatch.setattr(store, "load_pack", lambda target: pack)
    monkeypatch.setattr(store, "base", lambda until: base)
    monkeypatch.setattr(store, "issued_day", lambda day: base[base.index >= cut.at(w.target, "00:00")])
    monkeypatch.setattr(live, "ROOT", tmp_path / "code")
    git = lambda *a: subprocess.run(["git", *a], check=True, capture_output=True)  # noqa: E731
    for k, v in {"NAME": "t", "EMAIL": "t@example.invalid"}.items():
        monkeypatch.setenv(f"GIT_AUTHOR_{k}", v)
        monkeypatch.setenv(f"GIT_COMMITTER_{k}", v)
    git("init", "-q", "--bare", str(tmp_path / "origin.git"))
    for d in ("code", "out"):
        git("init", "-q", str(tmp_path / d))
        git("-C", str(tmp_path / d), "commit", "-q", "--allow-empty", "-m", "start")
    git("-C", str(tmp_path / "out"), "remote", "add", "origin", str(tmp_path / "origin.git"))
    r3 = tmp_path / "r3" / str(eve) / "2350.csv"
    r3.parent.mkdir(parents=True)
    f = _r3(w.target)
    f.index.name = "target_utc"
    f.rename(columns={"r3": "intradia_mw"}).reset_index().to_csv(r3, index=False)
    return w, clock, r3, tmp_path / "out"


def _header(f) -> dict:
    lines = [x[2:].split(": ", 1) for x in f.read_text().splitlines() if x.startswith("# ")]
    return {x[0]: x[1] for x in lines if len(x) == 2}


def test_issue_is_written_committed_and_never_rewritten(job):
    w, _, _, out = job
    live.main([])
    f = out / f"{w.target}.csv"
    h = _header(f)
    assert h["late"] == "False" and h["published"] == "MID" and h["r3"] == "used" and h["notes"] == "none"
    d = pd.read_csv(f, comment="#")
    assert len(d) == 24 and list(d.columns[2:]) == list(live.COLUMNS.values()) and d["mid_mw"].notna().all()
    assert (out / "weather" / f"{w.target}.csv").exists() and (out / "weights" / "2026-12.csv").exists()
    git = lambda *a: subprocess.run(["git", "-C", str(out), *a], check=True, capture_output=True, text=True)  # noqa: E731
    assert git("log", "-1", "--format=%s").stdout.strip() == f"midnight: forecast for {w.target}"
    assert git("ls-remote", "origin", live.MIDNIGHT_BRANCH).stdout.split()[0] == git("rev-parse", "HEAD").stdout.strip()
    with pytest.raises(FileExistsError):
        live.main([])


def test_without_r3_the_issue_leaves_at_2354(job):
    w, clock, r3, out = job
    r3.unlink()
    live.main([])
    h = _header(out / f"{w.target}.csv")
    assert h["r3"] == "missing" and h["late"] == "False"
    assert clock[0] == cut.at(cut.eve(w.target), live.WAIT_R3_UNTIL)


def test_an_issue_after_midnight_is_kept_and_marked_late(job):
    w, clock, _, out = job
    clock[0] = cut.deadline(w.target) + pd.Timedelta(minutes=2)
    live.main([])
    assert _header(out / f"{w.target}.csv")["late"] == "True"


def test_no_k2_no_issue(job, monkeypatch):
    w, _, _, out = job
    monkeypatch.setattr(store, "issued_day", lambda day: pd.DataFrame({"k2": []}, dtype=float))
    with pytest.raises(RuntimeError, match="nothing issued"):
        live.main([])
    assert not (out / f"{w.target}.csv").exists()


def test_a_past_day_is_never_issued(job):
    with pytest.raises(SystemExit):
        live.main(["--target", "2026-12-01"])


def test_dry_run_leaves_the_branch_alone(job, tmp_path):
    w, _, _, out = job
    live.main(["--dry-run", str(tmp_path / "dry")])
    assert (tmp_path / "dry" / f"{w.target}.csv").exists() and not (out / f"{w.target}.csv").exists()


def test_default_target():
    t = lambda s: pd.Timestamp(s, tz=TZ).tz_convert("UTC")  # noqa: E731
    assert str(live.default_target(t("2026-12-31 23:50"))) == "2027-01-01"
    assert str(live.default_target(t("2027-01-01 00:03"))) == "2027-01-01"


def test_own_cache_never_writes_where_the_0950_job_reads():
    before = gd.CACHE, esios.CACHE
    with store.own_cache():
        assert gd.CACHE == esios.CACHE == store.DATA / "cache" != before[0]
    assert (gd.CACHE, esios.CACHE) == before
    with contextlib.suppress(json.JSONDecodeError):
        assert store.DATA != store.PROD
