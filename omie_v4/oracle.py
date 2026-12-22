"""Ceiling (observing system simulation experiment): v3's ridges and weekly level with the REAL wind, sun and load.

Not a forecast. 2024 issues only."""

import sys
import warnings

import numpy as np
import pandas as pd

from omie import dataset as ds
from omie_v3 import fast, gram, lab, v3
from omie_v3 import week as wk

warnings.filterwarnings("ignore")


def gen_days(cols=("wind", "solar", "load")):
    g = pd.read_parquet("data/omie_v3/gen_hourly.parquet")
    return {c: ds.to_days(g[c]) / 1000 for c in cols}


def add(t, name, days):
    """Target-day values (hourly and daily mean) plus the past ones, as `lab.build` does with weather."""
    n = len(t.O)
    get = lambda when: days.reindex(when).to_numpy(float)  # noqa: E731
    tgt = np.stack([get(t.O + pd.Timedelta(days=k)) for k in range(1, 8)], 1)
    past = {j: get(t.O - pd.Timedelta(days=j)) for j in range(1, 29)}  # from yesterday back
    f = {f"g_{name}": tgt, f"gd_{name}": np.broadcast_to(np.nanmean(tgt, 2, keepdims=True), tgt.shape)}
    for j in (1, 2, 7):
        f[f"glm{j}_{name}"] = np.broadcast_to(np.nanmean(past[j], 1)[:, None, None], tgt.shape)
    for w in (7, 28):
        m = np.nanmean(np.stack([past[j] for j in range(1, w + 1)]), (0, 2))
        f[f"gm{w}_{name}"] = np.broadcast_to(m[:, None, None], tgt.shape)
    t.X = np.concatenate([t.X, np.stack([v.astype("float32") for v in f.values()], -1)], -1)
    t.F = t.F + list(f)
    t.ix = {c: i for i, c in enumerate(t.F)}
    assert t.X.shape[0] == n
    return list(f)


if __name__ == "__main__":
    t = v3.table(*v3.inputs(), "2024-12-31")
    C = v3.features(t)
    N = {k: add(t, k, d) for k, d in gen_days().items()}
    sets = {"v3": C, "+viento": C + N["wind"], "+viento+sol": C + N["wind"] + N["solar"],
            "+viento+sol+demanda": C + sum(N.values(), [])}  # fmt: skip
    d, y = wk.table(t)
    rows = [t.pos(o) for o in lab.DEV]
    base = [c for c in d if c.startswith(v3.WEEK_COLS)]
    for c in sum(N.values(), []):
        d[c] = np.nanmean(t[c], (1, 2))
    for nm, S in sets.items():
        X = np.stack([d[c] for c in base + [c for c in S if c.startswith(("gd_", "glm1", "gm"))]], 1)
        lv = {o: wk.fit(X, y, i, 10**6, 1, 200, d["omip"]) for o, i in zip(lab.DEV, rows, strict=True)}
        R = [gram.run(t, lab.DEV, {"a": S}, (100,), hl=h, omw=w)[("a", 100)] for h in (120, 400) for w in (0, 0.5)]
        P = {o: np.mean([r[o] for r in R], 0) for o in lab.DEV}
        P = {o: a + 0.5 * (lv[o] - a.mean()) for o, a in P.items()}
        e = np.mean([abs(lv[o] - y[i]) for o, i in zip(lab.DEV, rows, strict=True)])
        print(f"nivel semanal {e:.2f}", end=" | ")
        fast.score(t, P, "TECHO " + nm)
        sys.stdout.flush()
