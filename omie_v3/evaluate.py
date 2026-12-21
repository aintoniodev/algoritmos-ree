"""Scores: `dev` = 2024 vs v1; `test` = 2025-26 vs LEAR, DNN, OMIP and the v1/v2 combinations (opened once)."""

import glob
import json
import sys
import warnings

import numpy as np
import pandas as pd

from omie import combo, v2
from omie import dataset as ds
from omie import metrics as M
from omie_v3 import v3

warnings.filterwarnings("ignore")
split = sys.argv[1]
P = {}
for f in sorted(glob.glob(f"data/omie_v3/{split}/shard_*.npz")):
    z = np.load(f)
    P.update({pd.Timestamp(k): z[k] for k in z})
P = dict(sorted(P.items()))
pr = ds.load_prices()
F = {"v3": v3.to_frame(P)}
if split == "dev":
    w = combo._load("ours_warmup")
    F["v3+sesgo"] = v2.hourly_bias(F["v3"].assign(lo=0.0, hi=0.0), pr)
    F["v1"] = w
else:
    F.update({n: combo._load(n) for n in ("lear", "dnn", "ours", "combo", "ours_v2", "combo_v2")})
    F["combo_v3"] = v3.combine(F["v3"], F["lear"], F["dnn"], pr)
    F["combo_v3"].to_parquet(combo.FORECASTS + "/combo_v3.parquet", index=False)
    F["v3"].to_parquet(combo.FORECASTS + "/ours_v3.parquet", index=False)
for n, f in F.items():
    assert np.isfinite(f.yhat).all(), n
    y = pr.reindex(pd.to_datetime(f.time, utc=True)).to_numpy()
    e = f.yhat.to_numpy() - y
    g = pd.Series(e).groupby(f.origin.to_numpy())
    print(
        f"{n:9s} n={g.ngroups} MAE {abs(e).mean():.3f} weekly {g.mean().abs().mean():.3f} leads",
        pd.Series(abs(e)).groupby(f.lead.to_numpy()).mean().round(1).tolist(),
    )
if split == "test":
    for c in ("combo_v3", "v3"):
        print(
            c,
            json.dumps(
                M.goal({c: F[c], "lear": F["lear"], "dnn": F["dnn"]}, pr, ds.load_omip(), candidate=c), default=str
            ),
        )
    f = F["combo_v3"]
    y = pr.reindex(f.time).to_numpy()
    print("cobertura", ((y >= f.lo) & (y <= f.hi)).mean().round(4), "ancho", (f.hi - f.lo).mean().round(1))
    print("pesos ultimos", f.iloc[-1].filter(like="w_").to_dict())

    def a(n):
        return (
            F[n]
            .assign(e=(F[n].yhat.to_numpy() - pr.reindex(F[n].time).to_numpy()))
            .groupby("origin")
            .e.apply(lambda s: s.abs().mean())
        )

    q = a("combo_v3") - a("combo_v2")
    print("semanas mejores que v2", (q < 0).sum(), "/", len(q))
    print("por semestre v3-v2", q.groupby(q.index.to_period("Q")).mean().round(2).to_dict())
