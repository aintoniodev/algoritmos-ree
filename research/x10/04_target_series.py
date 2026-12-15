"""What is the target?  (a) apidatos `demanda-tiempo-real` returns the same series whatever `geo_limit` says.
(b) That series runs ~6.5 % above ESIOS 1293 (peninsular) and above the legacy peninsular feed.  (c) How much do the
two measured series disagree day to day, and is that disagreement what gridfc gets wrong?
    uv run python research/x10/04_target_series.py [--online]      (--online makes 6 small requests to apidatos)"""

import sys

import pandas as pd

from gridfc.dataset import load_dataset
from lab import TZ, esios, frame

if "--online" in sys.argv:
    import requests

    for geo in ("peninsular", "canarias", "baleares", "ceuta", "melilla", None):
        p = dict(start_date="2026-11-10T00:00", end_date="2026-11-10T23:59", time_trunc="hour")
        if geo:
            p["geo_limit"] = geo
        j = requests.get(
            "https://apidatos.ree.es/es/datos/demanda/demanda-tiempo-real",
            params=p,
            timeout=60,
            headers={"User-Agent": "research-client/0.1"},
        ).json()
        v = next(s for s in j["included"] if s["attributes"].get("title") == "Real")["attributes"]["values"]
        print(
            f"apidatos geo_limit={str(geo):10s} Real 2026-11-10: {len(v)} samples, mean {sum(x['value'] for x in v) / len(v):.1f} MW"
        )

ds, ref, r = load_dataset(), frame(), esios(1293)
x = pd.DataFrame({"y": ds.y_raw.where(ds.valid).reindex(r.index), "r": r}).dropna()
x["ratio"] = x.y / x.r
loc = x.index.tz_convert(TZ)
day = pd.to_datetime(loc.date)
print(
    f"apidatos Real / ESIOS 1293: mean {x.ratio.mean():.4f}, std {x.ratio.std():.4f}; by year "
    f"{x.ratio.groupby(loc.year).mean().round(4).to_dict()}"
)
L = pd.Series(x.ratio.values, index=loc.tz_localize(None))
L = L[~L.index.duplicated()]
k = pd.concat(
    [pd.Series(L.reindex(loc.tz_localize(None) - pd.Timedelta(days=d)).values, index=x.index) for d in range(2, 9)],
    axis=1,
).mean(axis=1)
x["disc"] = x.y - k * x.r  # apidatos minus ESIOS scaled by the ratio of the same hour on D-8..D-2
print(
    f"disagreement of the two measured series after that scaling: hourly MAE {x.disc.abs().mean():.1f} MW, "
    f"daily-mean MAE {x.disc.groupby(day).mean().abs().mean():.1f} MW; hourly MAE by year {x.disc.abs().groupby(loc.year).mean().round(0).to_dict()}"
)
d = pd.DataFrame(
    {
        "gridfc_err": (ref.gridfc - ref.y).groupby(pd.to_datetime(ref.index.tz_convert(TZ).date)).mean(),
        "disagreement": x.disc.groupby(day).mean(),
    }
).dropna()
print(
    f"daily correlation between gridfc's error and that disagreement: {d.gridfc_err.corr(d.disagreement):.2f} ({len(d)} days)"
)
