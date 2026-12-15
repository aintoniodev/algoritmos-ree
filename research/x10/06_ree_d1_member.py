"""What REE's own D+1 forecast (ESIOS 1775) adds as a pool member.  NOT VALID AT 09:50: REE publishes it around
11:00-11:30 on D-1 (see 07_snap_revisions.py), so this is the score of a forecast issued after that.  Same nested
protocol (weights from earlier months).  1775 is put on the apidatos scale causally: times the ratio of the two
measured series at the same local hour on D-8..D-2.  Scored from 2022-04, so the burn-in year has 1775.
    uv run python research/x10/06_ree_d1_member.py"""

import pandas as pd

from gridfc.dataset import load_dataset
from gridfc.stats import diebold_mariano, weekly_block_bootstrap
from lab import POOL, TZ, esios, frame, nested_blend

ds, ref, f, r = load_dataset(), frame(), esios(1775), esios(1293)
y = ds.y_raw.where(ds.valid)
idx = y.index[y.index >= f.index.min() - pd.Timedelta(days=20)]
loc = idx.tz_convert(TZ).tz_localize(None)
R = pd.Series((y / r.reindex(y.index)).reindex(idx).values, index=loc)
R = R[~R.index.duplicated()]
k = pd.concat([pd.Series(R.reindex(loc - pd.Timedelta(days=d)).values, index=idx) for d in range(2, 9)], axis=1).mean(
    axis=1
)
p1775 = f.reindex(idx) * k
d = pd.DataFrame(
    {
        "gridfc": nested_blend(POOL, ds, start="2022-04"),
        "gridfc + REE D+1": nested_blend(POOL, ds, start="2022-04", extra={"ree1775": p1775}),
        "REE D+1 alone (apidatos scale)": p1775,
        "y": ref.y,
    }
).dropna()
ae = d.drop(columns="y").sub(d.y, axis=0).abs()
bs = weekly_block_bootstrap(ae)
print(f"{len(d)} common hours, 2022-04..2026-11")
for c in ae:
    print(f"{c:32s} {bs[c]['mae']:6.1f} [{bs[c]['lo']:.1f}, {bs[c]['hi']:.1f}]")
b, dm = bs["gridfc + REE D+1"], diebold_mariano(ae["gridfc + REE D+1"], ae["gridfc"])
print(
    f"with minus without: {-b['diff_vs_first']:+.1f} [{-b['diff_hi']:+.1f}, {-b['diff_lo']:+.1f}], DM {dm['dm']:+.2f}, p={dm['p']:.2g}"
)
print("by year:\n" + ae.groupby(ae.index.tz_convert(TZ).year).mean().round(0).to_string())
