"""Backtest shards: python -m omie_v3.shard dev|test i n   (writes data/omie_v3/<split>/shard_i.npz)"""
import sys, warnings, os
from pathlib import Path
import numpy as np, pandas as pd
from omie_v3 import fast, lab, v3
warnings.filterwarnings("ignore")
split,i,n=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); O=lab.DEV if split=="dev" else lab.TEST
O=[list(x) for x in np.array_split(np.array(O,dtype=object),n)][i]; O=[pd.Timestamp(o) for o in O]
f=Path(f"data/omie_v3/v3table_{split}_{i}of{n}.parquet"); t=v3.table(*v3.inputs(),O[-1])
P=v3.forecast(t,O); d=Path(f"data/omie_v3/{split}"); d.mkdir(exist_ok=True,parents=True); np.savez(d/f"shard_{i}.npz",**{str(o.date()):v for o,v in P.items()})
if split=="dev": fast.score(t,P,f"dev shard {i}")
