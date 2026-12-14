"""REE's own day-ahead demand forecast from ESIOS (indicator 460, "Previsión diaria de la demanda eléctrica
peninsular", 15-minute MW, rolling about 8 days ahead).

    uv run python -m gridfc.esios snap        store what 460/1775/1776 say right now for today .. today+7 (vintage study)
    uv run python -m gridfc.esios backtest    gridfc against 460 on the nested backtest frame (2021-04 .. 2026-11)

ESIOS keeps only the latest value of each quarter hour, with no issue time.  For a past day D that value may have
been revised after our cutoff (D-1 09:50), so the historical 460 is an UPPER BOUND on how good REE's forecast was
at our issue time.  The fair comparison is the prospective one: `gridfc.live` stores the 460 it sees at the moment
it issues (live/ree460/D.csv, committed with the forecast).  `snap` run hourly records how 460 moves over time.

The token is personal: read from $ESIOS_TOKEN or ~/.config/gridfc/esios-token (mode 600). It is never written to
the repository, logs or cache files.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .data import CACHE, TZ, _cached, _months

API = "https://api.esios.ree.es/indicators/{}"
IND_D1 = 460
TOKEN_FILE = Path.home() / ".config" / "gridfc" / "esios-token"
SNAPS = CACHE / "esios" / "snaps"
SCALE = CACHE.parent / "esios_scale.csv"   # committed: PREREG-2.md scores REE's D+1 with these factors


def token() -> str | None:
    t = os.environ.get("ESIOS_TOKEN")
    if not t and TOKEN_FILE.exists():
        t = TOKEN_FILE.read_text().strip()
    return t or None


def fetch(ind: int, start, end, tries=5, hourly_avg=False) -> pd.Series:
    """Native-resolution values (UTC index, MW) of indicator `ind` for local days start..end inclusive;
    `hourly_avg` asks ESIOS for hour means instead (12x smaller for 5-minute series, no completeness check)."""
    t = token()
    if not t:
        raise RuntimeError(f"no ESIOS token: set ESIOS_TOKEN or write it to {TOKEN_FILE}")
    h = {"Accept": "application/json; application/vnd.esios-api-v1+json", "x-api-key": t,
         "User-Agent": "gridfc-research/0.1"}
    params = dict(start_date=f"{pd.Timestamp(start):%Y-%m-%d}T00:00", end_date=f"{pd.Timestamp(end):%Y-%m-%d}T23:59")
    if hourly_avg:
        params.update(time_trunc="hour", time_agg="average")
    for k in range(tries):
        try:
            r = requests.get(API.format(ind), params=params, headers=h, timeout=90)
        except requests.RequestException:
            time.sleep(5 * (k + 1))
            continue
        if r.status_code == 200:
            v = [x for x in r.json()["indicator"]["values"] if x.get("geo_name", "Península") == "Península"]
            s = pd.Series([x["value"] for x in v], index=pd.to_datetime([x["datetime_utc"] for x in v], utc=True),
                          dtype=float, name=f"esios_{ind}")
            return s[~s.index.duplicated()].sort_index()
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(5 * (k + 1))
            continue
        raise RuntimeError(f"ESIOS {ind}: HTTP {r.status_code}")   # body not echoed: it could quote the header
    raise RuntimeError(f"ESIOS {ind}: too many retries")


def hourly(s: pd.Series) -> pd.Series:
    """Hour-beginning UTC means, only for complete hours (all samples of the series' own step present)."""
    if s.empty:
        return s
    step = pd.Series(s.index).diff().median()
    g = s.resample("1h")
    return g.mean().where(g.count() == max(1, int(pd.Timedelta("1h") / step)))


def load_hist(ind: int, start="2021-04", end=None) -> pd.Series:
    """Historical (latest-vintage) values of `ind` as hourly MW, cached by month."""
    parts = []
    for a, b in _months(f"{start}-01" if len(start) == 7 else start, end):
        f = CACHE / "esios" / str(ind) / f"{a:%Y-%m}.parquet"
        if _cached(f, b):
            parts.append(hourly(pd.read_parquet(f).iloc[:, 0]))
            continue
        s = fetch(ind, a, b, hourly_avg=True)
        f.parent.mkdir(parents=True, exist_ok=True)
        s.to_frame().to_parquet(f)
        parts.append(hourly(s))
        time.sleep(0.3)
    s = pd.concat(parts).sort_index()
    return s[~s.index.duplicated()]


SNAP_INDS = (IND_D1, 1775, 1776)


def snap(now: pd.Timestamp | None = None, days=7, out: Path = SNAPS) -> tuple[Path, pd.DataFrame]:
    """Store what REE's forecasts say at `now` for today .. today+days (native resolution, long format)."""
    now = (now or pd.Timestamp.now(TZ)).tz_convert(TZ)
    parts = []
    for i in SNAP_INDS:
        s = fetch(i, now.date(), (now + pd.Timedelta(days=days)).date())
        parts.append(pd.DataFrame({"indicator": i, "mw": s.values}, index=s.index.strftime("%Y-%m-%dT%H:%MZ")))
    d = pd.concat(parts)
    d.index.name = "time_utc"
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{now:%Y-%m-%dT%H%M}.csv"
    f.write_text(f"# ESIOS indicators {SNAP_INDS} as fetched at {now.isoformat()}\n" + d.to_csv())
    return f, d


# ------------------------------------------------------------------ backtest
RIVALS = {460: "ree_460", 1775: "ree_1775_d1", 1776: "ree_1776_h3", 544: "ree_544_esios"}


def backtest(verbose=True) -> str:
    """Each forecast against its OWN measured series: ours and apidatos' Prevista against apidatos Real (y), REE's
    ESIOS forecasts against ESIOS Real (1293).  Relative errors are put back in MW on the apidatos scale
    (|f - r| / r * y), so the table reads like the rest of RESULTS.md.  544 is apidatos' Prevista in ESIOS units:
    it must score like ree_prevista, which checks the conversion."""
    from .nested import OUT
    from .stats import diebold_mariano, weekly_block_bootstrap
    df = pd.read_parquet(OUT / "frame.parquet")
    end = df.index.max().tz_convert(TZ).date()
    real = load_hist(1293, "2021-04", end).reindex(df.index)
    rel = pd.DataFrame({c: (df[c] - df.y).abs() / df.y for c in ("gridfc", "ree_prevista", "openstef")})
    for i, c in RIVALS.items():
        rel[c] = (load_hist(i, "2021-04", end).reindex(df.index) - real).abs() / real
    rel = rel.where(df.y.notna())
    ae = rel.mul(df.y, axis=0)
    ae.assign(y=df.y, esios_real=real).to_parquet(OUT / "frame_esios.parquet")
    loc = ae.index.tz_convert(TZ)
    out = [f"coverage on scored hours: " + ", ".join(f"{c} {ae[c].notna().mean():.0%}" for c in ae)]
    for rival in ("ree_460", "ree_1775_d1"):
        cols = ["gridfc", rival, "ree_1776_h3", "ree_prevista", "ree_544_esios", "openstef"]
        d = ae[cols].dropna()
        bs = weekly_block_bootstrap(d)
        out += [f"\n=== {d.index.min():%Y-%m-%d} .. {d.index.max():%Y-%m-%d}: {len(d)} hours where gridfc and {rival} both exist ===",
                f"{'model':15s} {'MAE eq.':>8s} {'95% CI':>18s} {'MAPE':>6s}  gridfc minus model [95% CI]  DM, p"]
        for c in cols:
            b = bs[c]
            line = f"{c:15s} {b['mae']:8.1f} {'[%.0f, %.0f]' % (b['lo'], b['hi']):>18s} {rel.loc[d.index, c].mean() * 100:5.2f}%"
            if c != "gridfc":
                dm = diebold_mariano(d["gridfc"], d[c])
                line += f"  {-b['diff_vs_first']:+7.1f} [{-b['diff_hi']:+.1f}, {-b['diff_lo']:+.1f}]  {dm['dm']:+.2f}, p={dm['p']:.2g}"
            out.append(line)
        l = d.index.tz_convert(TZ)
        out += [f"\nMAE eq. (MW) by local hour\n{d.groupby(l.hour).mean().round(0).to_string()}",
                f"\nMAE eq. (MW) by year\n{d.groupby(l.year).mean().round(0).to_string()}"]
    d = ae[["ree_prevista", "ree_544_esios"]].dropna()
    h = d.index.tz_convert(TZ).hour
    k = (d.groupby(h).ree_prevista.mean() / d.groupby(h).ree_544_esios.mean()).rename("factor")
    k.index.name = "local_hour"
    k.round(4).to_csv(SCALE)
    out.append(f"\nconversion factor per local hour (apidatos Prevista / same forecast scored in ESIOS) -> {SCALE.name}\n"
               f"{k.round(3).to_string()}")
    txt = "\n".join(out)
    (OUT / "esios_backtest.txt").write_text(txt + "\n")
    if verbose:
        print(txt)
    return txt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["snap", "backtest"])
    a = ap.parse_args()
    if a.cmd == "snap":
        f, d = snap()
        last = d.reset_index().groupby("indicator").time_utc.max().to_dict()
        print(f"[{pd.Timestamp.now(TZ):%Y-%m-%d %H:%M}] {f.name}: last value per indicator {last}")
    else:
        backtest()


if __name__ == "__main__":
    main()
