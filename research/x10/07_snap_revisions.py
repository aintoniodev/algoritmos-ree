"""When does REE publish and revise its forecasts?  Reads the 15-minute ESIOS snapshots (data/esios/snaps/, written by
the gridfc-esios-snap timer) and prints, per indicator and target day, how many values each snapshot held and how
much they moved since the previous snapshot.
    uv run python research/x10/07_snap_revisions.py [snapshot dir]"""

import glob
import sys

import pandas as pd

from lab import DATA, TZ

src = sys.argv[1] if len(sys.argv) > 1 else str(DATA / "esios" / "snaps")
S = {}
for f in sorted(glob.glob(src + "/*.csv")):
    d = pd.read_csv(f, comment="#")
    S[f[-14:-4]] = d.assign(t=pd.to_datetime(d.time_utc, utc=True)).set_index(["indicator", "t"]).mw
P = pd.DataFrame(S)
print(f"{P.shape[1]} snapshots, {P.columns[0]} .. {P.columns[-1]}")
for ind in (460, 1775, 1776):
    p = P.loc[ind]
    day = p.index.tz_convert(TZ).date
    moved = p.diff(axis=1).abs().groupby(day).mean().round(0)
    n = p.notna().groupby(day).sum()
    print(
        f"\nindicator {ind}: values present per target day (first / last snapshot)\n{n.iloc[:, [0, -1]].to_string()}\n"
        f"first snapshot holding any value: { ({str(dd): row[row > 0].index[0] for dd, row in n.iterrows() if (row > 0).any()}) }\n"
        f"snapshots in which the values moved, with the mean absolute move in MW:"
    )
    for dd, row in moved.iterrows():
        print(f"  {dd}: " + (", ".join(f"{c} {v:.0f}" for c, v in row.items() if v > 0) or "never"))
