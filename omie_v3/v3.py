"""v3 forecaster (challenger): ridges that see past weather, with exponential memory and a weather-aware weekly level.

``forecast(t, origins)`` -> {origin: (7, 24)}: half the mean of six ridges per (lead, hour) (half-lives 120, 200, 400
days; target shifted by 0 or 0.5 x OMIP; alpha 100) and half the mean of three gradient-boosted tree models on prices
relative to their level, moved half-way to the weekly level of `week.fit`.
Every choice was made on the 2024 issues only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from omie import combo, v2
from omie import dataset as ds
from omie import model
from omie_v3 import fast, gram, lab
from omie_v3 import week as wk

HALF_LIVES = (120.0, 200.0, 400.0)
OMIP_SHIFTS = (0.0, 0.5)
ALPHA = 100
ANCHOR = 0.5
TREE_WEIGHT = 0.5
TREE_SEEDS = (0, 1, 2)
TREES = {"mode": "ratio", "frac": 1 / 7, "n": 150, "lr": 0.1, "mc": 30, "hl": 300}
WEEK_ALPHA, WEEK_HL = 1, 200
WEEK_COLS = ("omip", "pm", "f_", "d0_", "d1_", "m7_", "m28_")


def features(t: fast.T) -> list[str]:
    """All features except hourly past weather: past days enter as daily means."""
    return [
        c for c in t.F if not c.startswith(("w7_", "w28_")) and not (c.startswith("wl") and not c.startswith("wlm"))
    ]


def weekly(t: fast.T, origins) -> dict:
    d, y = wk.table(t)
    X = np.stack([d[c] for c in d if c.startswith(WEEK_COLS)], 1)
    return {o: float(wk.fit(X, y, t.pos(o), 10**6, WEEK_ALPHA, WEEK_HL, d["omip"])) for o in origins}


def forecast(t: fast.T, origins) -> dict:
    C, parts = features(t), []
    Ct = [c for c in C if not c.startswith("w_") or c.endswith("_es")]
    for hl in HALF_LIVES:
        g, out = gram.Gram(t, hl=hl), {}
        for o in origins:
            g.advance(o)
            out[o] = np.mean([g.solve(C, (ALPHA,), w)[ALPHA] for w in OMIP_SHIFTS], 0)
        parts.append(out)
    level = weekly(t, origins)
    res = {}
    for o in origins:
        trees = np.mean([fast.gbm(t, o, Ct, 1095, seed=q, **TREES) for q in TREE_SEEDS], 0)
        a = (1 - TREE_WEIGHT) * np.mean([p[o] for p in parts], 0) + TREE_WEIGHT * trees
        res[o] = a + ANCHOR * (level[o] - a.mean())
    return res


def table(prices, weather, omip, end) -> fast.T:
    return fast.T(lab.build(prices, weather, omip, pd.date_range(model.TRAIN_START, end, freq="D")))


def to_frame(P: dict) -> pd.DataFrame:
    f = pd.concat([model.arrays_to_forecast(o, {k + 1: v[k] for k in range(7)}) for o, v in P.items()])
    f["origin"] = pd.to_datetime(f["origin"])
    f["time"] = pd.to_datetime(f["time"], utc=True)
    return f.reset_index(drop=True)


def combine(ours: pd.DataFrame, lear: pd.DataFrame, dnn: pd.DataFrame, prices: pd.Series) -> pd.DataFrame:
    """The PREREG-precio combination and the v2 zero-mean hourly bias correction, with v3 as `ours`."""
    df = ours.rename(columns={"yhat": "ours"})[["origin", "time", "lead", "ours"]]
    for n, f in (("lear", lear), ("dnn", dnn)):
        df = df.merge(f[["origin", "time", "yhat"]].rename(columns={"yhat": n}), on=["origin", "time"])
    return v2.hourly_bias(combo.combo_frame(df, prices), prices)


def inputs():
    return ds.load_prices(), ds.load_weather(), ds.load_omip()
