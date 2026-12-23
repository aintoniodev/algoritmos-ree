"""Residual load as price features: what thermal and hydro plants must cover once wind and sun have produced."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from omie_v4 import gen

warnings.filterwarnings("ignore")


def load_forecast(t, act: dict, dates) -> np.ndarray:
    """Demand by lead and hour: ridge on calendar, temperature and the recent demand known two days before."""
    n = len(dates)
    out = np.full((n, 7, 24), np.nan)
    Y = act["load"]
    past = np.stack([np.r_[np.full((j, 24), np.nan), Y[: n - j]] for j in range(gen.LAST_KNOWN, gen.LAST_KNOWN + 7)])
    m7 = np.nanmean(past, 0)
    H = np.eye(24)
    cal = ("sat", "sun", "mon", "is_hol", "pre_hol", "post_hol", "xmas", "doy_s", "doy_c")
    for k in range(1, 8):
        T = np.nan_to_num(t["w_temperature_es"][:, k - 1], nan=15.0)
        wk = np.stack([np.nan_to_num(Y[np.maximum(np.arange(n) + k - 7 * w, 0)]) for w in (2, 3)], -1)
        wk = np.where((np.arange(n) + k - 14 >= 0)[:, None, None], wk, np.nan)
        x = [m7[..., None], wk, np.maximum(T - 20, 0)[..., None] / 5, np.maximum(15 - T, 0)[..., None] / 5]
        c = np.stack([t[f][:, k - 1] for f in cal], -1)
        big = np.concatenate([*x, c], -1)
        # calendar and temperature effects get their own hourly profile through three-hour blocks
        B = (H.reshape(24, 8, 3)).sum(-1)
        inter = (big[..., None] * B[None, :, None, :]).reshape(n, 24, -1)
        out[:, k - 1] = gen.walk(inter, Y, k, gen.HL["load"], gen.ALPHA["load"])
    return out


def add(t, fc: dict, act: dict, prefix="g") -> list[str]:
    """Append hourly and daily forecasts of wind, sun, demand and residual load, and the residual load of past days."""
    n = len(t.O)
    fc = dict(fc)
    fc["rl"] = fc["load"] - fc["wind"] - fc["solar"]
    act = {k: v for k, v in act.items()}
    act["rl"] = act["load"] - act["wind"] - act["solar"]
    f = {}
    shape = (n, 7, 24)
    for c in ("wind", "solar", "load", "rl"):
        x, a = fc[c], act[c]
        dm = np.nanmean(x, 2, keepdims=True)
        f[f"{prefix}_{c}"] = x
        f[f"{prefix}d_{c}"] = np.broadcast_to(dm, shape)
        past = {j: np.r_[np.full((j, 24), np.nan), a[: n - j]] for j in range(1, 29)}
        for j in (1, 2, 7):
            f[f"{prefix}lm{j}_{c}"] = np.broadcast_to(np.nanmean(past[j], 1)[:, None, None], shape)
        for w in (7, 28):
            m = np.nanmean(np.stack([past[j] for j in range(1, w + 1)]), (0, 2))
            f[f"{prefix}m{w}_{c}"] = np.broadcast_to(m[:, None, None], shape)
    # today's own weather: its price is known, its generation is not, so the forecast made for it is used
    r = fc["rl"][:, 0]
    f[f"{prefix}l0_rl"] = np.broadcast_to(np.nanmean(np.r_[np.full((1, 24), np.nan), r[:-1]], 1)[:, None, None], shape)
    f[f"{prefix}min_rl"] = np.broadcast_to(np.nanmin(fc["rl"], 2, keepdims=True), shape)
    t.X = np.concatenate([t.X, np.stack([v.astype("float32") for v in f.values()], -1)], -1)
    t.F = t.F + list(f)
    t.ix = {c: i for i, c in enumerate(t.F)}
    return list(f)


def build(t, weather: pd.DataFrame, only=None, weights=None, generation=None, **kw) -> tuple[list[str], dict]:
    mem = gen.members(weather, t.O, **kw)
    act = gen.actual(t.O, generation)
    fc = gen.forecast(mem, act, only, weights)
    fc["load"] = load_forecast(t, act, t.O)
    return add(t, fc, act), fc
