"""The Kalman-filtered ridge of PREREG-5 (gridfc.kalman) and its place in the day-ahead stack.

Causality is tested the usual way: corrupt everything dated D-1 or later except day D's own inputs (its targets
included) and require day D's forecast to stay bit-identical, on days before and after 2024-01-01 (unfilled and
obs-filled designs).  The hermetic tests use a synthetic packed design; the `data` test uses the real ones."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from gridfc import kalman, regridge, stack
from gridfc.data import TZ
from gridfc.nested import base_tasks

DAYS_PRE = ("2020-02-10", "2021-06-15", "2023-03-20")
DAYS_POST = ("2024-03-15", "2025-12-28", "2026-02-10")


def _hours(a, b):
    return pd.date_range(pd.Timestamp(a, tz=TZ), pd.Timestamp(b, tz=TZ) + pd.Timedelta(hours=23), freq="1h").tz_convert(
        "UTC"
    )


def _design(a="2018-06-01", b="2026-03-31", seed=3):
    """Packed design whose demand follows a drifting coefficient, radiation columns and the 2025-12-11 regime."""
    rng = np.random.default_rng(seed)
    idx = _hours(a, b)
    loc = idx.tz_convert(TZ)
    n = len(idx)
    t = np.arange(n) / n
    Z = pd.DataFrame(
        {"a": rng.normal(size=n), "b": rng.normal(size=n), "sw": rng.uniform(0, 1, n), "sw_x_s1": rng.uniform(0, 1, n)},
        index=idx,
    )
    ref = 30000.0 * (1 + 0.05 * np.sin(2 * np.pi * loc.dayofyear / 365))
    y = ref * (1 + (0.01 + 0.04 * t) * Z["a"] - 0.005 * Z["b"] + 0.02 * Z["sw"] + rng.normal(0, 0.003, n))
    X = pd.DataFrame(
        {
            "date": loc.date,
            "ref": ref,
            "y": y,
            "hour": loc.hour,
            "valid": True,
            "lag_48": 1.0,
            "regime": (idx >= pd.Timestamp("2025-12-11", tz=TZ)).astype(float),
        },
        index=idx,
    )
    P = regridge.pack(X, Z, "float32")
    return P, pd.Series(np.where(idx < pd.Timestamp("2025-12-11", tz=TZ), 50.0, 0.0), index=idx)


def _segment(day):
    return ("2019-11", "2023-12-31") if day < "2024-01-01" else ("2024-01", None)


def _corrupt(P, day):
    """Everything dated >= D-1 is garbage except day D's inputs: its targets are garbage too."""
    D = np.datetime64(day, "D")
    dv = P["dvals"].astype("datetime64[D]")
    late, other = dv >= D - np.timedelta64(1, "D"), (dv >= D - np.timedelta64(1, "D")) & (dv != D)
    bad = dict(P)
    bad["y"] = np.where(late, P["y"] + 99999.0, P["y"])
    bad["M"] = np.where(other[:, None], P["M"] - 77777.0, P["M"]).astype(P["M"].dtype)
    bad["ref"] = np.where(other, 1.0, P["ref"])
    bad["base_ok"] = np.where(other, ~P["base_ok"], P["base_ok"])
    bad["reg"] = np.where(other, 1.0 - P["reg"], P["reg"])
    return bad


def _on(s, day):
    return s[pd.DatetimeIndex(s.index).tz_convert(TZ).strftime("%Y-%m-%d") == day]


@pytest.fixture(scope="module")
def synth():
    P, term = _design()
    return (
        P,
        term,
        {seg: kalman.walk(P, term, seg[0], end=seg[1], **kalman.PARAMS) for seg in map(_segment, ("2020", "2025"))},
    )


@pytest.mark.parametrize("day", DAYS_PRE + DAYS_POST)
def test_forecast_of_a_day_ignores_everything_from_d_minus_1_on(synth, day):
    P, term, clean = synth
    seg = _segment(day)
    bad = kalman.walk(_corrupt(P, day), term, seg[0], end=seg[1], **kalman.PARAMS)
    a, b = _on(clean[seg], day), _on(bad, day)
    assert len(a) == 24 and np.isfinite(a.values).all()
    assert np.array_equal(a.values, b.reindex(a.index).values), day
    later = pd.Timestamp(day, tz=TZ) + pd.Timedelta(days=2)
    assert not np.allclose(clean[seg][clean[seg].index >= later].values[:48], bad[bad.index >= later].values[:48])


def test_walk_stopped_at_a_day_equals_the_long_walk(synth):
    """Why one walk per dataset serves every month (gridfc.kalman.walked) and the live issue: the walk is causal."""
    P, term, clean = synth
    for day in ("2022-07-31", "2025-01-09"):
        seg = _segment(day)
        short = kalman.walk(P, term, seg[0], end=day, **kalman.PARAMS)
        assert np.array_equal(short.values, clean[seg].reindex(short.index).values)


def test_filter_follows_a_drifting_coefficient_better_than_its_frozen_prior(synth):
    P, term, clean = synth
    frozen = kalman.walk(P, term, "2024-01", **{**kalman.PARAMS, "q_other": 0.0, "q_int": 0.0, "q_sol": 0.0})
    y = pd.Series(P["y"] - term.values, index=P["index"])
    late = clean[("2024-01", None)].index >= pd.Timestamp("2025-06-01", tz=TZ)
    err_kf = (clean[("2024-01", None)][late] - y.reindex(clean[("2024-01", None)].index[late])).abs().mean()
    err_frozen = (frozen[late] - y.reindex(frozen.index[late])).abs().mean()
    assert err_kf < err_frozen


# ------------------------------------------------------------------ stack wiring
def test_kalman_is_the_fourth_blend_member_and_not_a_post_member():
    assert stack.P5_POOL == ["r3_ridge", "f1_mlp", "gbm_reg", "r3_kalman"]
    assert stack.P4_POOL == ["r3_ridge", "f1_mlp", "gbm_reg"]
    assert stack.POOL[-1] == "k2_kalman" and stack.POST_MEMBERS == stack.POOL[:-1]
    tasks = {n for n, _ in base_tasks(["r3_kalman"], [pd.Period("2023-12", "M"), pd.Period("2026-12", "M")])}
    assert tasks == set(), "nothing to fit: the walk runs in the issuing process"


def test_issued_forecast_ignores_the_kalman_column():
    idx = _hours("2025-01-01", "2025-03-31")
    rng = np.random.default_rng(0)
    y = pd.Series(30000 + rng.normal(0, 400, len(idx)), index=idx)
    C = pd.DataFrame(
        {k: y + rng.normal(b, 300, len(idx)) for k, b in zip(stack.POST_MEMBERS, (100, -200, 300), strict=True)}
    )
    p = C.mean(axis=1)

    class _DS:
        y_raw, valid = y, pd.Series(True, index=idx)

    a = stack.issued(p, C, _DS)
    b = stack.issued(p, C.assign(k2_kalman=1e9, r3_kalman=1e9, r3_ridge=1e9), _DS)
    assert np.array_equal(a.values, b.values)


# ------------------------------------------------------------------ real designs
@pytest.mark.data
@pytest.mark.parametrize("day", ("2021-06-15", "2023-03-20", "2024-08-20", "2025-12-28", "2026-09-23"))
def test_real_member_of_a_day_ignores_everything_from_d_minus_1_on(day):
    from gridfc.dataset import load_dataset

    ds = load_dataset()
    post = day >= "2024-01-01"
    P, term = regridge.packed(ds, kalman.SLOPE, post, "float32")
    clean = _on(kalman.walked(ds, post), day)
    start = kalman.POST_START if post else kalman.PRE_START
    end = str((pd.Timestamp(day) + pd.Timedelta(days=3)).date())
    bad = _on(kalman.walk(_corrupt(P, day), term, start, end=end, **kalman.PARAMS), day)
    assert len(clean) == 24 and np.array_equal(clean.values, bad.reindex(clean.index).values), day
