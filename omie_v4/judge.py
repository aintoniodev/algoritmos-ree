"""The ladder: every variant is scored on the 52 issues of 2024 against v3 and written to the log.

Bar fixed on 2026-12-22, before any variant: MAE <= 16.21 with the hourly bias correction, and t < -2 against v3.
"""

import datetime as dt
import glob
import warnings
from pathlib import Path

import numpy as np

from omie import dataset as ds
from omie import v2
from omie_v3 import lab, v3

warnings.filterwarnings("ignore")
D = "data/omie_v4/dev/"
LOG = Path(D + "ladder.csv")


def read(pattern):
    out = {}
    for f in glob.glob(D + pattern):
        z = np.load(f)
        out |= {k: z[k] for k in z}
    return out


def biased(P, prices):
    f = v3.to_frame(P)
    f = v2.hourly_bias(f.assign(lo=f.yhat, hi=f.yhat), prices)
    f["e"] = (f.yhat - prices.reindex(f.time).to_numpy()).abs()
    return f.groupby("origin").e.mean().to_numpy(), f


def judge(name, P, ref, prices, t):
    e, f = biased(P, prices)
    r, _ = biased(ref, prices)
    raw = np.mean([np.nanmean(np.abs(P[o] - t.y[t.pos(o)])) for o in lab.DEV])
    wk = np.mean([abs(np.mean(P[o]) - np.nanmean(t.y[t.pos(o)])) for o in lab.DEV])
    d = e - r
    tt = d.mean() / d.std(ddof=1) * len(d) ** 0.5 if d.any() else 0.0
    leads = [
        round(float(np.mean([np.nanmean(np.abs(P[o][k] - t.y[t.pos(o)][k])) for o in lab.DEV])), 1) for k in range(7)
    ]
    print(f"{name:28s} MAE {raw:.3f} con sesgo {e.mean():.3f} | semanal {wk:.2f} | {d.mean():+.3f} t {tt:.2f} mejores {(d < 0).sum()}/{len(d)}"
          f" trim {[round(float(x.mean()), 2) for x in np.array_split(d, 4)]} {leads} {'PASA' if e.mean() <= 16.21 and tt < -2 else ''}")  # fmt: skip
    new = not LOG.exists()
    with LOG.open("a") as g:
        if new:
            g.write("cuando,variante,mae,mae_sesgo,semanal,dif,t\n")
        g.write(f"{dt.datetime.now():%F %T},{name},{raw:.4f},{e.mean():.4f},{wk:.3f},{d.mean():.4f},{tt:.3f}\n")


def mix(R, T, level=None):
    out = {}
    for o in lab.DEV:
        k = str(o.date())
        a = (R[k] + T[k]) / 2
        out[o] = a if level is None else a + 0.5 * (level[o] - a.mean())
    return out


def prices():
    return ds.load_prices()
