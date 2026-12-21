"""Prospective test.

    uv run python -m gridfc.live              issue tomorrow's forecast, write live/YYYY-MM-DD.csv, commit and push
    uv run python -m gridfc.live --dry-run    same, but written to live/dry-run/ and not committed or pushed
    uv run python -m gridfc.live --prepare    warm the caches (downloads, past months of the candidates); writes nothing
    uv run python -m gridfc.live --score      score every issued forecast against REE's measured demand

The forecast of local day D is issued on D-1 before 10:00 Europe/Madrid.  It is produced by exactly the code of
the backtest (gridfc.stack: nested blend of gridfc.nested, then the posts of gridfc.posts) on a dataset built from
what is published at that moment: the candidates are fitted on dates <= first day of the month minus 2 days, the
blend weights on earlier months, and the posts on targets of days <= D-2.  The dataset is audited
(gridfc.dataset.audit_asof) and the run aborts if anything stamped after the issue time is in it.

Every run also stores, hour by hour for D, the extra series the intraday models read (live/series/D.csv, same
commit, never rewritten): the PREREG-3 blend, the F1 blend and its three members, the blend before the posts, gridfc.stack.g4,
the Kalman members and the PREREG-5 and PREREG-4 forecasts (their blends with the same posts) as they would have been
issued.

Every run also stores the weather forecast it downloaded (live/weather/D.csv).  `--score` downloads the archived
forecast for the same dates later and compares the two: if they differ, the backtest weather is not the weather
that was available live.

With an ESIOS token (gridfc/esios.py) every run also stores REE's own forecasts as ESIOS shows them at issue time
(live/esios/D.csv, same commit), and `--score` compares gridfc with REE's official D+1 (ESIOS 1775) as PREREG-2.md
says.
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
BRANCH = "main"
BASELINE = "openstef_xgboost_2016"
MIN_DAYS = 30                 # PREREG.md: nothing is declared before 30 scored prospective days
COUNT_FROM = "2026-12-23"     # PREREG-5.md: first target day issued with the Kalman member; earlier days apart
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
    Returns (hourly frame, weather snapshot, metadata).  The frame's gridfc_mw is the issued forecast (gridfc.stack:
    nested blend of stack.POOL, anchor post, special posts); its other *_mw columns besides openstef_mw are the
    series kept for the intraday models (see SERIES)."""
    from . import eval as ev
    from . import stack
    from .nested import base_tasks, nested_blend
    from .zoo import POOL as OLD_POOL
    E = emission_time(target)
    cut = min(asof, E)
    warn_missing_lists(target)
    ds = load_dataset(end=target, asof=cut)          # audited: raises LeakError on anything newer than `cut`
    M = pd.Period(target, "M")
    ev.LIVE_MONTH = M
    try:
        fitted = [n for n, _ in base_tasks(stack.POOL + stack.F1_POOL + OLD_POOL, [M]) if n not in stack.INPROCESS]
        ev.prefit_live(fitted + ([BASELINE] if with_baseline else []), M, ds)
        rows = ds.index[(ds.date == target).values]
        p, W, L = stack.history_blend(stack.POOL, str(M), ds)
        C = stack.members_frame(sorted(set(stack.POOL + stack.P5_POOL)), str(M), ds)
        out = pd.DataFrame({"gridfc_mw": stack.issued(p, C, ds).reindex(rows)})
        if with_baseline:
            out["openstef_mw"] = ev.month_preds(BASELINE, M, ds, allow_test=True, days=[target]).reindex(out.index)
        old, _, _ = nested_blend(OLD_POOL, str(M), str(M), ds, verbose=False)
        f1, _, _ = stack.history_blend(stack.F1_POOL, str(M), ds)
        F1 = stack.members_frame(stack.F1_POOL, str(M), ds)
        out["r3_blend_mw"] = p.reindex(rows)
        out["r3_kalman_mw"] = C["r3_kalman"].reindex(rows)
        out["k2_kalman_mw"] = C["k2_kalman"].reindex(rows)
        for name, pool in (("prereg5_mw", stack.P5_POOL), ("prereg4_mw", stack.P4_POOL)):
            q, _, _ = stack.history_blend(pool, str(M), ds)
            out[name] = stack.issued(q, C, ds, members=stack.P4_POOL).reindex(rows)
        out["old_blend_mw"] = old.reindex(rows)
        out["f1_blend_mw"] = f1.reindex(rows)
        for k in stack.F1_POOL:
            out[f"f1_{k.removeprefix('f1_')}_mw"] = F1[k].reindex(rows)
        rv = pd.concat([ev.month_preds("ridge_v2", m, ds, allow_test=True) for m in pd.period_range(M - 3, M, freq="M")])
        out["g4_mw"] = stack.g4(rv, ds, str(target)).reindex(rows)
    finally:
        ev.LIVE_MONTH = None
        ev._PREFIT.clear()
        ev._LIVE_PREDS.clear()
    if out.isna().any().any():
        raise RuntimeError(f"forecast for {target} has missing hours: {out.columns[out.isna().any()].tolist()}")
    wx = weather_snapshot(ds, target)
    meta = dict(target_day=str(target), nominal_issue=E.tz_convert(TZ).isoformat(), data_asof=cut.tz_convert(TZ).isoformat(),
                late=bool(asof > E), window_months=int(L.iloc[-1]),
                weights=";".join(f"{k}={v:.3f}" for k, v in W.iloc[-1].items() if v > 0),
                last_demand_sample=str(ds.y_raw.dropna().index.max().tz_convert(TZ)),
                m9_present=bool(pd.Timestamp(target) - pd.Timedelta(days=1) in ds.m9.index))
    return out, wx, meta


def warn_missing_lists(target: dt.date) -> list:
    """Regions without a list of municipal holidays for the target's year: gridfc.k2 gives them share 0 and the
    forecast is issued all the same; the live log says so."""
    from .k2 import missing_lists
    missing = missing_lists(target.year)
    if missing:
        print(f"WARNING: no {target.year} municipal-holiday list for {', '.join(missing)}: their local holidays count as "
              "ordinary days in this forecast (gridfc/municipal_holidays.csv, tools/municipal_holidays.py)",
              file=sys.stderr, flush=True)
    return missing


def weather_snapshot(ds, target) -> pd.DataFrame:
    """The weather inputs of the forecast for `target` as downloaded now: 48 h-lead forecast for the hours of
    `target`, and the latest-run series of the two days before the issue day (what the lag features read)."""
    rows = (ds.date == target).values
    a = ds.wx.loc[rows].add_prefix("fc48_")
    d2 = [target - dt.timedelta(days=k) for k in (2, 3)]
    b = ds.obs.loc[ds.date.isin(d2).values].add_prefix("obs_")
    return pd.concat([a, b], axis=1).sort_index()


# Series of every issue kept for the intraday models, in live/series/D.csv (not part of the forecast file):
SERIES = {"r3_blend_mw": "nested blend of gridfc.stack.POOL before the posts",
          "old_blend_mw": "nested blend of gridfc.zoo.POOL (the PREREG-3 forecast), as issued until PREREG-4",
          "f1_blend_mw": "nested blend of gridfc.stack.F1_POOL (F1 ridge, F1 MLP, gbm_reg), no posts",
          "f1_ridge_mw": "F1 ridge member after a2post", "f1_mlp_mw": "F1 MLP member after a2post",
          "f1_gbm_reg_mw": "gbm_reg member (raw)",
          "g4_mw": "gridfc.stack.g4: regression adapter (radiation, HDD, CDD) on ridge_v2",
          "r3_kalman_mw": "Kalman ridge member of PREREG-5 (gridfc.kalman, raw)",
          "k2_kalman_mw": "Kalman ridge member with the calendar columns of gridfc.k2 (in the issued blend), from PREREG-6",
          "prereg5_mw": "PREREG-5 forecast: nested blend of gridfc.stack.P5_POOL with the same posts, from PREREG-6",
          "prereg4_mw": "PREREG-4 forecast: nested blend of gridfc.stack.P4_POOL with the same posts, from PREREG-5"}


def write_forecast(out: pd.DataFrame, wx: pd.DataFrame, meta: dict, issued_at: pd.Timestamp, dry=False) -> list:
    """Dry runs go to live/dry-run/, which is never scored.  The forecast file holds gridfc_mw (and openstef_mw);
    the columns named in SERIES go to live/series/D.csv, written once like the forecast."""
    base = LIVE / "dry-run" if dry else LIVE
    (base / "weather").mkdir(parents=True, exist_ok=True)
    f, g = base / f"{meta['target_day']}.csv", base / "weather" / f"{meta['target_day']}.csv"
    h = base / "series" / f"{meta['target_day']}.csv"
    extra = [c for c in out.columns if c in SERIES]
    if not dry and (f.exists() or (extra and h.exists())):
        raise FileExistsError(f"{f if f.exists() else h} already exists: an issued forecast is never overwritten")
    head = [f"# gridfc day-ahead forecast of Spanish peninsular demand (MW, hourly means)",
            f"# issued_at: {issued_at.tz_convert(TZ).isoformat()}",
            f"# code: {_git('rev-parse', 'HEAD', check=False)}"] + [f"# {k}: {v}" for k, v in meta.items()]
    files = []
    for path, cols, title in ((f, [c for c in out.columns if c not in SERIES], None),
                              (h, extra, "# gridfc day-ahead: extra series of this issue for the intraday models (MW)")):
        if not cols:
            continue
        df = out[cols].round(1)
        df.insert(0, "time_local", df.index.tz_convert(TZ).strftime("%Y-%m-%d %H:%M%z"))
        df.index = df.index.strftime("%Y-%m-%dT%H:%MZ")
        df.index.name = "time_utc"
        lines = head if title is None else [title, *head[1:], *(f"# {k}: {v}" for k, v in SERIES.items() if k in cols)]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines) + "\n" + df.to_csv())
        files.append(path)
    wx.index = wx.index.strftime("%Y-%m-%dT%H:%MZ")
    wx.index.name = "time_utc"
    g.write_text(wx.to_csv(float_format="%.6g"))
    return [files[0], g, *files[1:]]


def esios_snapshot(target: dt.date, dry=False) -> Path | None:
    """What REE's own forecasts for `target` say right now (ESIOS 460: rolling 15-min; 1775: D+1 hourly), stored
    next to our forecast and committed with it: the fair rival is REE's forecast as of OUR issue time, not the
    revised value ESIOS keeps afterwards.  ESIOS uses a lower demand definition than apidatos (about 6 %), so these
    are scored against ESIOS's own measured demand (1293), in relative error.  Never fatal: no token -> None."""
    from . import esios
    if not esios.token():
        print("ESIOS: no token, REE day-ahead snapshot skipped", file=sys.stderr)
        return None
    try:
        now = pd.Timestamp.now(TZ)
        cols = {f"esios_{i}_mw": esios.hourly(esios.fetch(i, target, target)) for i in (esios.IND_D1, 1775)}
    except Exception as e:                                         # noqa: BLE001 - the forecast must still be issued
        print(f"ESIOS snapshot failed: {e}", file=sys.stderr)
        return None
    d = pd.DataFrame(cols).round(1)
    d = d[d.index.tz_convert(TZ).date == target]
    base = LIVE / "dry-run" if dry else LIVE
    f = base / "esios" / f"{target}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    d.index = d.index.strftime("%Y-%m-%dT%H:%MZ")
    d.index.name = "time_utc"
    f.write_text(f"# REE forecasts for {target} as published on ESIOS at fetched_at\n# fetched_at: {now.isoformat()}\n"
                 + d.to_csv())
    return f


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
    early = day < pd.Timestamp(COUNT_FROM).date()
    d = df[full & on_time & ~early]
    n_days = int(day[d.index].nunique())
    lines = [f"# Prueba prospectiva: puntuación a {pd.Timestamp.now(TZ):%Y-%m-%d %H:%M}", "",
             f"Previsiones emitidas: {day.nunique()} días. Con demanda real completa y emitidas a tiempo: **{n_days}**. "
             f"Fuera de plazo (excluidas): {int(day[~on_time].nunique())}. Pendientes de dato real: {int(day[~full].nunique())}. "
             f"Anteriores al {COUNT_FROM}, emitidas con otro código y fuera de la cuenta (PREREG-3.md): {int(day[early].nunique())}.", ""]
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
    lines += ["", "## Frente a las previsiones propias de REE (ESIOS, PREREG-2.md)", "", (score_esios(fc[keep], ds, res) if (keep := (~early & on_time).values).any() else "Ningún día en la cuenta todavía.")]
    wx = check_weather()
    lines += ["", "## Meteorología en vivo frente al archivo", "", wx["text"]]
    res["weather"] = wx
    (LIVE / "SCORE.md").write_text("\n".join(lines) + "\n")
    if verbose:
        print("\n".join(lines))
    return res


def ree_d1_before(days) -> tuple[pd.Series, set]:
    """REE's official D+1 (ESIOS 1775) for each local day in `days`, from the last 15-minute snapshot taken before
    that day began (data/esios/snaps/).  REE publishes it after our 09:50 cutoff, so this already gives REE more
    information than gridfc.  Days without a snapshot fall back to what ESIOS returns now (returned as `fallback`)."""
    from . import esios
    snaps = sorted(esios.SNAPS.glob("*.csv")) if esios.SNAPS.exists() else []
    out, fallback = [], set()
    for day in days:
        start = pd.Timestamp(day).tz_localize(TZ)
        before = [f for f in snaps if pd.Timestamp(f.stem).tz_localize(TZ) < start]
        got = None
        for f in reversed(before[-200:]):
            d = pd.read_csv(f, comment="#", index_col="time_utc")
            d = d[d.indicator == 1775]
            d.index = pd.to_datetime(d.index, utc=True)
            d = d[d.index.tz_convert(TZ).date == day]
            if len(d):
                got = d["mw"]
                break
        if got is None:
            fallback.add(day)
            got = esios.hourly(esios.fetch(1775, day, day))
        out.append(got)
    return (pd.concat(out).sort_index() if out else pd.Series(dtype=float)), fallback


def score_esios(fc, ds, res) -> str:
    """gridfc against REE's own forecasts (PREREG-2.md): ESIOS 460 as stored at our issue time (live/esios/D.csv)
    and the official D+1, ESIOS 1775, as it stood before D began.  ESIOS measures demand ~6 % lower than apidatos,
    so each forecast is scored against its own measured series and REE's relative error is put back in MW on our
    scale (|f - r| / r * y), as in gridfc.esios.backtest."""
    from . import esios
    from .stats import diebold_mariano
    days = sorted(set(fc.index.tz_convert(TZ).date))
    files = sorted((LIVE / "esios").glob("20??-??-??.csv")) if (LIVE / "esios").exists() else []
    idx = fc.index
    rivals = pd.DataFrame(index=idx)
    if files:
        snap = pd.concat([pd.read_csv(f, comment="#", index_col="time_utc") for f in files])
        snap.index = pd.to_datetime(snap.index, utc=True)
        rivals["ree_460_at_issue"] = snap["esios_460_mw"].reindex(idx)
    d1, fallback = ree_d1_before([d for d in days if pd.Timestamp(d).tz_localize(TZ) <= pd.Timestamp.now(TZ)])
    rivals["ree_1775_d1"] = d1.reindex(idx)
    real = esios.hourly(esios.fetch(1293, days[0], days[-1])).reindex(idx)
    y = ds.y_raw.where(ds.valid).reindex(idx)
    ae = pd.DataFrame({"gridfc": (fc["gridfc_mw"] - y).abs()})
    for c in rivals:
        ae[c] = (rivals[c] - real).abs() / real * y
    k = pd.read_csv(esios.SCALE, index_col="local_hour")["factor"]       # PREREG-2.md: the rule uses this one
    ae["ree_1775_d1_corr"] = ae["ree_1775_d1"] * pd.Series(idx.tz_convert(TZ).hour, index=idx).map(k)
    day = pd.Series(idx.tz_convert(TZ).date, index=idx)
    lines = [f"D+1 de REE tomada de ESIOS en el momento de puntuar (sin instantánea previa): {', '.join(map(str, sorted(fallback)))}."
             if fallback else ""]
    for c in ae.columns.drop("gridfc"):
        d = ae[["gridfc", c]].dropna()
        dd = day[d.index]
        d = d[dd.map(dd.value_counts()) == dd.map(day.value_counts())]       # whole days only
        n = int(day[d.index].nunique())
        if not n:
            lines.append(f"- {c}: ningún día completo.")
            continue
        res[c] = float(d[c].mean())
        dm = diebold_mariano(d["gridfc"], d[c]) if n >= 14 else None
        lines.append(f"- {c}: {n} días; MAE eq. gridfc {d['gridfc'].mean():.1f} MW frente a REE {d[c].mean():.1f} MW"
                     + (f"; DM {dm['dm']:+.2f}, p={dm['p']:.3g}" if dm else "") + ".")
    return "\n".join(l for l in lines if l)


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
    ef = esios_snapshot(target, dry=a.dry_run)
    files += [ef] if ef else []
    if a.dry_run:
        print("dry run: wrote", ", ".join(str(f.relative_to(ROOT)) for f in files), "(not committed)")
        return
    sha = commit_and_push(files, target, push=not a.no_push)
    print(f"committed {sha}" + ("" if a.no_push else f" and pushed to origin/{BRANCH}"))


if __name__ == "__main__":
    main()
