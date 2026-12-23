"""python -m omie_v4.evaluate   scores the 101 issues of 2025-26 (opened once) against every other forecaster."""

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from omie import combo
from omie import dataset as ds
from omie import metrics as M
from omie_v3 import lab, v3

warnings.filterwarnings("ignore")
P = {}
for i in range(len(list(Path("data/omie_v4/test_final").glob("shard_*.npz")))):
    z = np.load(f"data/omie_v4/test_final/shard_{i}.npz")
    P |= {pd.Timestamp(k): z[k] for k in z}
assert sorted(P) == lab.TEST
pr, om = ds.load_prices(), ds.load_omip()
F = {n: combo._load(n) for n in ("lear", "dnn", "combo", "combo_v2", "ours_v3", "combo_v3")}
F["ours_v4"] = v3.to_frame(dict(sorted(P.items())))
F["combo_v4"] = v3.combine(F["ours_v4"], F["lear"], F["dnn"], pr)
for n in ("ours_v4", "combo_v4"):
    F[n].to_parquet(f"{combo.FORECASTS}/{n}.parquet", index=False)
A, W = {}, {}
for n, f in F.items():
    assert np.isfinite(f.yhat).all() and f.origin.nunique() == 101, n
    e = f.yhat.to_numpy() - pr.reindex(pd.to_datetime(f.time, utc=True)).to_numpy()
    o = pd.to_datetime(f.origin).to_numpy()
    A[n], W[n] = pd.Series(abs(e)).groupby(o).mean(), pd.Series(e).groupby(o).mean().abs()
    leads = pd.Series(abs(e)).groupby(f.lead.to_numpy()).mean().round(1).tolist()
    print(f"{n:9s} MAE {abs(e).mean():.3f} semanal {W[n].mean():.3f} dias {leads}")
g = M.goal({n: F[n] for n in ("combo_v4", "lear", "dnn")}, pr, om, candidate="combo_v4")
print(json.dumps(g, default=str))
f = F["combo_v4"]
y = pr.reindex(f.time).to_numpy()
print("cobertura", round(((y >= f.lo) & (y <= f.hi)).mean(), 4), "ancho", round((f.hi - f.lo).mean(), 1))
for a, b in (("combo_v4", "combo_v3"), ("ours_v4", "ours_v3"), ("combo_v4", "combo_v2")):
    d = A[a] - A[b]
    q = d.groupby(d.index.to_period("Q")).mean().round(2)
    print(f"{a} - {b}: {d.mean():+.3f} t {d.mean() / d.std(ddof=1) * len(d) ** 0.5:.2f} mejor en {(d < 0).sum()}/{len(d)}",
          {str(k): v for k, v in q.items()})  # fmt: skip
