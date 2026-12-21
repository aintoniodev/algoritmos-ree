"""Backtest shards: python -m omie_v3.shard dev|test i n   (writes data/omie_v3/<split>/shard_i.npz)"""

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from omie_v3 import fast, lab, v3

warnings.filterwarnings("ignore")
split, i, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
issues = lab.DEV if split == "dev" else lab.TEST
issues = [list(x) for x in np.array_split(np.array(issues, dtype=object), n)][i]
issues = [pd.Timestamp(o) for o in issues]
f = Path(f"data/omie_v3/v3table_{split}_{i}of{n}.parquet")
t = v3.table(*v3.inputs(), issues[-1])
P = v3.forecast(t, issues)
d = Path(f"data/omie_v3/{split}")
d.mkdir(exist_ok=True, parents=True)
np.savez(d / f"shard_{i}.npz", **{str(o.date()): v for o, v in P.items()})
if split == "dev":
    fast.score(t, P, f"dev shard {i}")
