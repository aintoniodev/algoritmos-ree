"""Build the JSON behind the public price page: every issued week against the prices OMIE has published.

Read-only on forecasts: issues come from the public `live/omie*` branches, prices from OMIE. It needs no local
archive and no agent, so a timer or a CI job can run it. OMIP is one weekly price, so its hourly error is that of
a flat price. This is a follow-up; the official score is still `omie.live score` (PREREG-precio.md).

    uv run --frozen python -m tools.omie_web --out precio.json [--push]

--push publishes the file on `live/web-precio`. That branch always holds one parentless commit: the page only
needs the latest file, and an hourly history would bloat the repository.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from omie import data as od

TZ = "Europe/Madrid"
MIN_WEEKS = 12
WEB_BRANCH = "live/web-precio"
# model -> (branch, folder, forecast column, pick column, band prefix)
MODELS = {
    "v1": ("live/omie", "live/omie", "combo", "pick", "combo"),
    "v2": ("live/omie", "live/omie", "combo_v2", "pick_v2", "combo_v2"),
    "v3": ("live/omie-v3", "live/omie_v3", "combo_v3", "pick_v3", "combo_v3"),
    "v4": ("live/omie-v4", "live/omie_v4", "combo_v4", "pick_v4", "combo_v4"),
    "lear": ("live/omie", "live/omie", "lear", None, None),
    "dnn": ("live/omie", "live/omie", "dnn", None, None),
}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout


def load_issues() -> dict[str, dict[str, pd.DataFrame]]:
    """{origin: {folder: issue frame}} for every issue on the live branches."""
    out: dict[str, dict[str, pd.DataFrame]] = {}
    for branch, folder in sorted({(m[0], m[1]) for m in MODELS.values()}):
        for path in _git("ls-tree", "--name-only", f"origin/{branch}", f"{folder}/").split():
            if path.endswith(".csv"):
                frame = pd.read_csv(io.StringIO(_git("show", f"origin/{branch}:{path}")))
                frame["time"] = pd.to_datetime(frame["time_utc"], utc=True)
                out.setdefault(Path(path).stem, {})[folder] = frame.sort_values("time").reset_index(drop=True)
    return out


def _r(x: float) -> float | None:
    return None if pd.isna(x) else round(float(x), 2)


def _list(values) -> list[float | None]:
    return [_r(v) for v in values]


def week_payload(origin: str, frames: dict[str, pd.DataFrame], prices: pd.Series) -> dict:
    """One issued week. Errors use only whole published days, so a day never counts by halves."""
    base = frames["live/omie"]
    y = pd.Series(prices.reindex(base["time"]).to_numpy(dtype=float))
    day = base["local_date"]
    y = y.where(y.notna().groupby(day).transform("all"))
    known = y.notna()
    actual = y.groupby(day).mean()
    weekdays = actual[[dt.date.fromisoformat(d).weekday() < 5 for d in actual.index]]
    omip = pd.Series(float(base["omip_weekly"].iloc[0]), index=base.index)
    models = {}
    for name, (_, folder, col, pick_col, band) in MODELS.items():
        frame = frames.get(folder)
        if frame is None or col not in frame:
            continue
        if not frame["time"].equals(base["time"]):
            raise ValueError(f"{origin} {name}: its hours differ from the official issue")
        err = (frame[col] - y).abs()
        m = {
            "media": _r(frame[col].mean()),
            "mae": _r(err[known].mean()),
            "dias": _list(frame[col].groupby(day).mean()),
            "mae_dias": _list(err.groupby(day).mean()),
            "horas": _list(frame[col]),
        }
        if band and f"{band}_lo80" in frame:
            lo, hi = frame[f"{band}_lo80"], frame[f"{band}_hi80"]
            m |= {"lo80": _list(lo), "hi80": _list(hi)}
            m["en_banda"] = _r(((y >= lo) & (y <= hi))[known].mean())
        if pick_col:
            pick = str(frame[pick_col].iloc[0])[:10]
            m["dia_barato"] = pick
            if weekdays.notna().all():
                saving, best = weekdays.mean() - weekdays[pick], weekdays.mean() - weekdays.min()
                m["ahorro"] = _r(saving)
                m["captura"] = _r(saving / best) if best > 0 else None
        models[name] = m
    if omip.notna().all():
        err = (omip - y).abs()
        models["omip"] = {
            "media": _r(omip.mean()),
            "mae": _r(err[known].mean()),
            "dias": _list(omip.groupby(day).mean()),
            "mae_dias": _list(err.groupby(day).mean()),
        }
    if known.all():
        for m in models.values():
            m["error_media"] = _r(abs(m["media"] - y.mean()))
    return {
        "emision": origin,
        "dias": list(actual.index),
        "completa": bool(known.all()),
        "dias_publicados": int(actual.notna().sum()),
        "real": {
            "media": _r(y.mean()),
            "dias": _list(actual),
            "horas": _list(y),
            "dia_barato": weekdays.idxmin() if weekdays.notna().all() else None,
        },
        "horas_utc": base["time_utc"].tolist(),
        "modelos": models,
    }


def summary(weeks: list[dict]) -> dict:
    """Mean over complete weeks. Each model carries its own number of weeks: v3 and v4 started later."""
    done = [w for w in weeks if w["completa"]]
    out = {}
    for name in (*MODELS, "omip"):
        ms = [w["modelos"][name] for w in done if name in w["modelos"]]
        if ms:
            out[name] = {
                "semanas": len(ms),
                "mae": _r(np.mean([m["mae"] for m in ms])),
                "error_media": _r(np.mean([m["error_media"] for m in ms])),
            }
    return {"semanas": len(done), "minimo": MIN_WEEKS, "concluyente": len(done) >= MIN_WEEKS, "modelos": out}


def fetch_prices(days: list[dt.date], workers: int = 3) -> pd.Series:
    with ThreadPoolExecutor(workers) as pool:
        got = [s for s, _ in pool.map(od.fetch_omie_day, days) if s is not None]
    if not got:
        raise RuntimeError("OMIE returned no published day")
    return pd.concat(got).sort_index()


def build(now: pd.Timestamp) -> dict:
    issues = {o: f for o, f in load_issues().items() if "live/omie" in f}
    if not issues:
        raise RuntimeError("no issue on live/omie")
    last = now.date() + dt.timedelta(days=1)
    days = sorted({dt.date.fromisoformat(d) for f in issues.values() for d in f["live/omie"]["local_date"]})
    prices = fetch_prices([d for d in days if d <= last])
    weeks = [week_payload(o, issues[o], prices) for o in sorted(issues, reverse=True)]
    return {
        "version": 1,
        "updated": now.isoformat(timespec="seconds"),
        "unidad": "EUR/MWh",
        "resumen": summary(weeks),
        "semanas": weeks,
    }


def publish(path: Path, remote: str = "origin") -> str:
    """Replace WEB_BRANCH on the remote with one commit holding precio.json; HEAD and the worktree stay as they are."""
    blob = _git("hash-object", "-w", str(path)).strip()
    tree = subprocess.run(
        ["git", "mktree"], input=f"100644 blob {blob}\tprecio.json\n", check=True, capture_output=True, text=True
    ).stdout.strip()
    commit = _git("commit-tree", tree, "-m", "live: OMIE price page data").strip()
    _git("push", "-q", "--force", remote, f"{commit}:refs/heads/{WEB_BRANCH}")
    return commit


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--push", action="store_true", help=f"publish the file on {WEB_BRANCH}")
    args = ap.parse_args(argv)
    _git(
        "fetch", "-q", "origin", *(f"+refs/heads/{b}:refs/remotes/origin/{b}" for b in {m[0] for m in MODELS.values()})
    )
    payload = build(pd.Timestamp.now(tz=TZ))
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_name(args.out.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, args.out)  # a failed run leaves the last good file
    print(f"{args.out}: {len(payload['semanas'])} weeks, {len(text) // 1024} KB")
    if args.push:
        print(f"{WEB_BRANCH}: {publish(args.out)[:7]}")


if __name__ == "__main__":
    main()
