"""v4 forecaster (challenger): v3 plus the wind, sun, demand and residual load forecast from several weather models.

``forecast(t, new, origins)`` -> {origin: (7, 24)}. The structure is v3's (six ridges, trees, weekly level) and only
the features change. Every choice was made on the 52 issues of 2024.
"""

from __future__ import annotations

import numpy as np

from omie_v3 import fast, gram, v3
from omie_v4 import feats, gen

HUB = ("ecmwf_ifs025", "icon_seamless", "gem_seamless")  # members that also bring turbine-height wind
WEIGHTS = gen.blend


def table(prices, weather, omip, end, **live) -> tuple[fast.T, list[str]]:
    """v3's table with the generation features appended, and their names. ``live``: recent `generation` and `load`."""
    t = v3.table(prices, weather, omip, end)
    new, _ = feats.build(t, weather, hub=HUB, weights=WEIGHTS, **live)
    return t, new


def forecast(t: fast.T, new: list[str], origins, seeds=v3.TREE_SEEDS) -> dict:
    base = [c for c in v3.features(t) if c not in new]
    C = base + new
    Ct = [c for c in base if not c.startswith("w_") or c.endswith("_es")] + new
    parts = []
    for hl in v3.HALF_LIVES:
        g, out = gram.Gram(t, hl=hl), {}
        for o in origins:
            g.advance(o)
            out[o] = np.mean([g.solve(C, (v3.ALPHA,), w)[v3.ALPHA] for w in v3.OMIP_SHIFTS], 0)
        parts.append(out)
    level = v3.weekly(t, origins)
    res = {}
    for o in origins:
        trees = np.mean([fast.gbm(t, o, Ct, 1095, seed=q, **v3.TREES) for q in seeds], 0)
        a = (1 - v3.TREE_WEIGHT) * np.mean([p[o] for p in parts], 0) + v3.TREE_WEIGHT * trees
        res[o] = a + v3.ANCHOR * (level[o] - a.mean())
    return res
