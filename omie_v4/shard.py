"""Backtest: python -m omie_v4.shard dev|test table   then   python -m omie_v4.shard dev|test i n   (one shard)."""

import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from omie_v3 import lab, v3
from omie_v4 import v4

warnings.filterwarnings("ignore")
split = sys.argv[1]
issues = lab.DEV if split == "dev" else lab.TEST
d = Path(f"data/omie_v4/{split}_final")
d.mkdir(exist_ok=True, parents=True)
if sys.argv[2] == "table":
    with (d / "table.pkl").open("wb") as f:
        pickle.dump(v4.table(*v3.inputs(), issues[-1]), f)
    raise SystemExit
i, n = int(sys.argv[2]), int(sys.argv[3])
with (d / "table.pkl").open("rb") as f:
    t, new = pickle.load(f)
mine = [pd.Timestamp(o) for o in np.array_split(np.array(issues, dtype=object), n)[i]]
np.savez(d / f"shard_{i}.npz", **{str(o.date()): v for o, v in v4.forecast(t, new, mine).items()})
