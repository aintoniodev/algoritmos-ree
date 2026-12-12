"""Prospective test.

    uv run python -m gridfc.live              issue tomorrow's forecast, write live/YYYY-MM-DD.csv, commit and push
    uv run python -m gridfc.live --dry-run    same, but written to live/dry-run/ and not committed or pushed
    uv run python -m gridfc.live --prepare    warm the caches (downloads, past months of the candidates); writes nothing
    uv run python -m gridfc.live --score      score every issued forecast against REE's measured demand

The forecast of local day D is issued on D-1 before 10:00 Europe/Madrid.  It is produced by exactly the code of
the nested backtest (gridfc.nested) on a dataset built from what is published at that moment: the candidates are
fitted on dates <= first day of the month minus 2 days and the blend weights on earlier months.  The dataset is
audited (gridfc.dataset.audit_asof) and the run aborts if anything stamped after the issue time is in it.

Every run also stores the weather forecast it downloaded (live/weather/D.csv).  `--score` downloads the archived
forecast for the same dates later and compares the two: if they differ, the backtest weather is not the weather
that was available live.
"""
from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .data import TZ
from .dataset import emission_time, load_dataset

ROOT = Path(__file__).resolve().parent.parent
LIVE = ROOT / "live"
BRANCH = "feat/grid-forecast"
BASELINE = "openstef_xgboost_2016"
MIN_DAYS = 30                 # PREREG.md: nothing is declared before 30 scored prospective days
TARGET_MAE = 240.0
WX_TOL = 1e-6                 # live weather must equal the archive (same model run), up to float formatting
WX_SETTLE_DAYS = 4            # compare a snapshot with the archive once the archive month is at least this old


def _git(*args, check=True) -> str:
    r = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True)
    if check and r.returncode:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout.strip()


def issue(target: dt.date, asof: pd.Timestamp, with_baseline=True):
    """Forecast of local day `target` from data published at `asof` (clipped to the nominal issue time).
    Returns (hourly frame, weather snapshot, metadata)."""
    from . import eval as ev
    from .nested import nested_blend
    from .zoo import POOL
    E = emission_time(target)
    cut = min(asof, E)
    ds = load_dataset(end=target, asof=cut)          # audited: raises LeakError on anything newer than `cut`
    M = pd.Period(target, "M")
    ev.LIVE_MONTH = M
    try:
        p, W, L = nested_blend(POOL, str(M), str(M), ds, verbose=False)
        rows = (ds.date == target).values
        out = pd.DataFrame({"gridfc_mw": p.reindex(ds.index[rows])})
        if with_baseline:
            out["openstef_mw"] = ev.month_preds(BASELINE, M, ds, allow_test=True).reindex(out.index)
    finally:
        ev.LIVE_MONTH = None
    if out["gridfc_mw"].isna().any():
        raise RuntimeError(f"forecast for {target} has missing hours")
    wx = weather_snapshot(ds, target)
    meta = dict(target_day=str(target), nominal_issue=E.tz_convert(TZ).isoformat(), data_asof=cut.tz_convert(TZ).isoformat(),
                late=bool(asof > E), window_months=int(L.iloc[-1]),
                weights=";".join(f"{k}={v:.3f}" for k, v in W.iloc[-1].items() if v > 0),
                last_demand_sample=str(ds.y_raw.dropna().index.max().tz_convert(TZ)),
                m9_present=bool(pd.Timestamp(target) - pd.Timedelta(days=1) in ds.m9.index))
    return out, wx, meta


def weather_snapshot(ds, target) -> pd.DataFrame:
    """The weather inputs of the forecast for `target` as downloaded now: 48 h-lead forecast for the hours of
    `target`, and the latest-run series of the two days before the issue day (what the lag features read)."""
    rows = (ds.date == target).values
    a = ds.wx.loc[rows].add_prefix("fc48_")
    d2 = [target - dt.timedelta(days=k) for k in (2, 3)]
    b = ds.obs.loc[ds.date.isin(d2).values].add_prefix("obs_")
    return pd.concat([a, b], axis=1).sort_index()


def write_forecast(out: pd.DataFrame, wx: pd.DataFrame, meta: dict, issued_at: pd.Timestamp, dry=False) -> list:
    """Dry runs go to live/dry-run/, which is never scored."""
    base = LIVE / "dry-run" if dry else LIVE
    (base / "weather").mkdir(parents=True, exist_ok=True)
    f, g = base / f"{meta['target_day']}.csv", base / "weather" / f"{meta['target_day']}.csv"
    if f.exists() and not dry:
        raise FileExistsError(f"{f} already exists: an issued forecast is never overwritten")
    head = [f"# gridfc day-ahead forecast of Spanish peninsular demand (MW, hourly means)",
            f"# issued_at: {issued_at.tz_convert(TZ).isoformat()}",
            f"# code: {_git('rev-parse', 'HEAD', check=False)}"] + [f"# {k}: {v}" for k, v in meta.items()]
    df = out.round(1)
    df.insert(0, "time_local", df.index.tz_convert(TZ).strftime("%Y-%m-%d %H:%M%z"))
    df.index = df.index.strftime("%Y-%m-%dT%H:%MZ")
    df.index.name = "time_utc"
    f.write_text("\n".join(head) + "\n" + df.to_csv())
    wx.index = wx.index.strftime("%Y-%m-%dT%H:%MZ")
    wx.index.name = "time_utc"
    g.write_text(wx.to_csv(float_format="%.6g"))
    return [f, g]


def commit_and_push(files, target, push=True):
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    if branch != BRANCH:
        raise RuntimeError(f"live forecasts are committed on {BRANCH}; this checkout is on {branch}")
    rel = [str(Path(f).relative_to(ROOT)) for f in files]
    _git("add", "--", *rel)
    _git("commit", "-m", f"live: forecast for {target}", "--", *rel)
    if push:
        _git("push", "origin", f"HEAD:{BRANCH}")
    return _git("rev-parse", "HEAD")


# ------------------------------------------------------------------ scoring
def read_issued() -> pd.DataFrame:
    """All issued forecasts. Columns gridfc_mw, openstef_mw, late (bool, per forecast), index UTC hour."""
    parts = []
    for f in sorted(LIVE.glob("20??-??-??.csv")):
        txt = f.read_text()
        meta = dict(line[2:].split(": ", 1) for line in txt.splitlines() if line.startswith("# ") and ": " in line)
        d = pd.read_csv(f, comment="#", index_col="time_utc")
        d.index = pd.to_datetime(d.index, utc=True)
        nominal = pd.Timestamp(meta["nominal_issue"])
        d["late"] = pd.Timestamp(meta["issued_at"]) > nominal
        d["commit_late"] = _commit_time(f) > nominal if _commit_time(f) is not None else True
        parts.append(d.drop(columns="time_local"))
    return pd.concat(parts) if parts else pd.DataFrame()


def _commit_time(f: Path):
    """Committer date of the commit that added the file (the remote's copy of it is the public proof)."""
    s = _git("log", "--diff-filter=A", "--format=%cI", "--", str(f.relative_to(ROOT)), check=False)
    return pd.Timestamp(s.splitlines()[-1]) if s else None


def score(verbose=True) -> dict:
    from .stats import diebold_mariano, weekly_block_bootstrap
    fc = read_issued()
    if fc.empty:
        print("no issued forecasts in live/")
        return {}
    last = fc.index.max().tz_convert(TZ).date()
    ds = load_dataset(end=last)                                  # measured demand + REE Prevista, as published now
    df = fc.join(pd.DataFrame({"y": ds.y_raw.where(ds.valid), "ree_prevista_mw": ds.demand["prevista"]}))
    day = pd.Series(df.index.tz_convert(TZ).date, index=df.index)
    full = df["y"].notna().groupby(day).transform("all") & df["ree_prevista_mw"].notna().groupby(day).transform("all")
    on_time = ~(df["late"] | df["commit_late"])
    d = df[full & on_time]
    n_days = int(day[d.index].nunique())
    lines = [f"# Prueba prospectiva: puntuación a {pd.Timestamp.now(TZ):%Y-%m-%d %H:%M}", "",
             f"Previsiones emitidas: {day.nunique()} días. Con demanda real completa y emitidas a tiempo: **{n_days}**. "
             f"Fuera de plazo (excluidas): {int(day[~on_time].nunique())}. Pendientes de dato real: {int(day[~full].nunique())}.", ""]
    res = dict(n_days=n_days)
    if n_days:
        ae = pd.DataFrame({k: (d[k + "_mw"] - d["y"]).abs() for k in ("gridfc", "openstef", "ree_prevista")})
        bs = weekly_block_bootstrap(ae) if n_days >= 14 else {c: dict(mae=float(ae[c].mean()), lo=np.nan, hi=np.nan) for c in ae}
        lines += ["| Modelo | MAE (MW) | IC 95 % | DM frente a gridfc (p) |", "|---|---|---|---|"]
        for c in ae.columns:
            dm = diebold_mariano(ae["gridfc"], ae[c]) if c != "gridfc" and n_days >= 14 else None
            lines.append(f"| {c} | {bs[c]['mae']:.1f} | [{bs[c]['lo']:.1f}, {bs[c]['hi']:.1f}] | "
                         + (f"{dm['dm']:+.2f} (p={dm['p']:.3g})" if dm else "") + " |")
            res[c] = bs[c]["mae"]
        lines.append("")
        if n_days < MIN_DAYS:
            lines.append(f"**Sin veredicto**: faltan {MIN_DAYS - n_days} días para el mínimo de {MIN_DAYS} (PREREG.md).")
        else:
            ok = res["gridfc"] <= TARGET_MAE
            lines.append(f"**Veredicto (PREREG.md)**: MAE de gridfc {res['gridfc']:.1f} MW "
                         f"{'≤' if ok else '>'} {TARGET_MAE:.0f} MW: meta {'CUMPLIDA' if ok else 'NO cumplida'}; "
                         f"frente a REE Prevista ({res['ree_prevista']:.1f} MW): "
                         f"{'gana' if res['gridfc'] < res['ree_prevista'] else 'pierde'}.")
        byday = ae.groupby(day[ae.index]).mean().round(0)
        lines += ["", "MAE por día (MW):", "", "| Día | gridfc | OpenSTEF | REE Prevista |", "|---|---|---|---|"]
        lines += [f"| {i} | {r.gridfc:.0f} | {r.openstef:.0f} | {r.ree_prevista:.0f} |" for i, r in byday.iterrows()]
        _plot(byday)
    wx = check_weather()
    lines += ["", "## Meteorología en vivo frente al archivo", "", wx["text"]]
    res["weather"] = wx
    (LIVE / "SCORE.md").write_text("\n".join(lines) + "\n")
    if verbose:
        print("\n".join(lines))
    return res


def _plot(byday):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4))
    for c, col in (("openstef", "#9aa0a6"), ("ree_prevista", "#d98200"), ("gridfc", "#1a73e8")):
        ax.plot(pd.to_datetime(byday.index), byday[c], marker="o", ms=3, lw=1.2, color=col, label=c)
    ax.axhline(TARGET_MAE, color="k", lw=0.8, ls="--", label=f"meta {TARGET_MAE:.0f} MW")
    ax.set_ylabel("MAE diario (MW)"); ax.set_title("Prueba prospectiva: error por día emitido"); ax.legend(frameon=False)
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(ROOT / "prospective.png", dpi=130); plt.close(fig)


def check_weather() -> dict:
    """Compare each stored live weather snapshot with what the archive returns now for the same hours."""
    snaps = sorted((LIVE / "weather").glob("20??-??-??.csv")) if (LIVE / "weather").exists() else []
    today = pd.Timestamp.now(TZ).date()
    old = [f for f in snaps if (today - dt.date.fromisoformat(f.stem)).days >= WX_SETTLE_DAYS]
    if not old:
        return dict(n=0, max_diff=None, ok=None,
                    text=f"{len(snaps)} instantáneas guardadas; ninguna tiene aún {WX_SETTLE_DAYS} días, no hay nada que comparar.")
    ds = load_dataset(end=dt.date.fromisoformat(old[-1].stem))
    rows = []
    for f in old:
        s = pd.read_csv(f, index_col="time_utc")
        s.index = pd.to_datetime(s.index, utc=True)
        arch = pd.concat([ds.wx.add_prefix("fc48_"), ds.obs.add_prefix("obs_")], axis=1).reindex(s.index)[s.columns]
        diff = (s - arch).abs()
        both = s.notna() & arch.notna()
        rows.append(dict(day=f.stem, max_abs_diff=float(diff.where(both).max().max()), worst=str(diff.where(both).max().idxmax()),
                         only_live=int((s.notna() & arch.isna()).sum().sum()), only_archive=int((s.isna() & arch.notna()).sum().sum()),
                         values=int(both.sum().sum())))
    t = pd.DataFrame(rows)
    t.to_csv(LIVE / "weather_check.csv", index=False)
    bad = t[(t.max_abs_diff > WX_TOL) | (t.only_archive > 0)]
    text = (f"{len(t)} días comparados, {int(t['values'].sum())} valores. Diferencia máxima: {t.max_abs_diff.max():.3g}. "
            + ("**Coinciden**: la meteorología del backtest es la que había en vivo."
               if bad.empty else f"**NO coinciden** en {len(bad)} días ({', '.join(bad.day)}): revisar el backtest."))
    return dict(n=len(t), max_diff=float(t.max_abs_diff.max()), ok=bool(bad.empty), text=text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="write the files but do not commit or push")
    ap.add_argument("--prepare", action="store_true", help="warm caches only")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--no-baseline", action="store_true")
    a = ap.parse_args()
    if a.score:
        score()
        return
    now = pd.Timestamp.now(TZ)
    target = (now + pd.Timedelta(days=1)).date()
    out, wx, meta = issue(target, now, with_baseline=not a.no_baseline)
    print(f"[{now:%Y-%m-%d %H:%M:%S}] forecast for {target}: mean {out['gridfc_mw'].mean():.0f} MW, "
          f"peak {out['gridfc_mw'].max():.0f} MW; {meta}")
    if a.prepare:
        return
    if meta["late"]:
        print(f"WARNING: issued after the nominal issue time {meta['nominal_issue']}; kept on record, excluded from the score",
              file=sys.stderr)
    files = write_forecast(out, wx, meta, pd.Timestamp.now(TZ), dry=a.dry_run)
    if a.dry_run:
        print("dry run: wrote", ", ".join(str(f.relative_to(ROOT)) for f in files), "(not committed)")
        return
    sha = commit_and_push(files, target, push=not a.no_push)
    print(f"committed {sha}" + ("" if a.no_push else f" and pushed to origin/{BRANCH}"))


if __name__ == "__main__":
    main()
