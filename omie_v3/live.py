"""Sunday issue and weekly score of v3 (PREREG-precio-v3.md), on the branch `live/omie-v3`.

Runs after `omie.live issue`: it reads that issue (LEAR, DNN, OMIP) and the inputs archived with it, so every model
sees exactly the same data. State is read from the branches, never from untracked local files.

    uv run --frozen python -m omie_v3.live issue [--push | --dry-run] [--origin AAAA-MM-DD]
    uv run --frozen python -m omie_v3.live score [--push]
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from omie import combo, live
from omie import data as od
from omie import dataset as ds
from omie import metrics as mt
from omie_v3 import v3

BRANCH = "live/omie-v3"
DIR = "live/omie_v3"
V1_BRANCH, V1_DIR = "live/omie", "live/omie"
MIN_WEEKS = 12


def _read(branch: str, path: str) -> bytes | None:
    r = subprocess.run(
        ["git", "-C", str(live.ROOT), "show", f"refs/heads/{branch}:{path}"], capture_output=True, check=False
    )
    return r.stdout if r.returncode == 0 else None


def _issues(branch: str, folder: str) -> dict[pd.Timestamp, pd.DataFrame]:
    r = subprocess.run(
        ["git", "-C", str(live.ROOT), "ls-tree", "--name-only", f"refs/heads/{branch}", f"{folder}/"],
        capture_output=True,
        text=True,
        check=False,
    )
    out = {}
    for p in r.stdout.split() if r.returncode == 0 else []:
        if p.endswith(".csv"):
            f = pd.read_csv(io.BytesIO(_read(branch, p)))
            f["time"] = pd.to_datetime(f["time_utc"], utc=True)
            out[pd.Timestamp(Path(p).stem)] = f
    return dict(sorted(out.items()))


def archived_inputs(origin: pd.Timestamp) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """Prices, weather and OMIP exactly as archived by the PREREG-precio issue of ``origin``."""
    d = live.LIVE_RAW / str(origin.date())
    parts = []
    for group, sites, variables in (
        ("temp", live.CITIES, od.TEMP_VARS),
        ("energy", od.ENERGY_SITES, od.ENERGY_VARS),
    ):
        locs = json.loads((d / "raw" / f"weather_prev_{group}.json").read_text())
        locs = locs if isinstance(locs, list) else [locs]
        if len(locs) != len(sites):
            raise live.LiveError(f"archived weather {group}: {len(locs)} sites, expected {len(sites)}")
        for k in range(1, 7):
            frames = [
                pd.DataFrame(
                    {v: x["hourly"][f"{v}_previous_day{k + 1}"] for v in variables},
                    index=pd.to_datetime(x["hourly"]["time"], utc=True),
                    dtype="float64",
                )
                for x in locs
            ]
            parts.append(od._aggregate_sites(frames, group, "prev", lead=k))
    supp = pd.concat(parts, axis=1)
    supp = supp[supp.index > ds.load_weather().index.max()]
    weather, _ = live.combine_weather(origin, pd.read_parquet(d / "weather_live.parquet"), supp)
    return ds.load_prices(d / "prices.parquet"), weather, ds.load_omip(d / "omip.parquet")


def compute(origin: pd.Timestamp, v1: pd.DataFrame) -> pd.DataFrame:
    prices, weather, omip = archived_inputs(origin)
    last = prices.index.max().tz_convert(live.TZ).normalize().tz_localize(None)
    if last != origin:
        raise live.LiveError(f"archived prices end on {last.date()}, expected {origin.date()}")
    t = v3.table(prices, weather, omip, origin)
    i = t.pos(origin)
    for c in ("omip", "wlm0_wind_es", "wlm1_wind_es", "wd_wind_es"):
        if not np.isfinite(t[c][i]).all():
            raise live.LiveError(f"missing model input {c}")
    ours = v3.to_frame(v3.forecast(t, [origin]))
    now = {
        "ours": ours[["origin", "time", "lead", "yhat"]],
        "lear": v1.assign(origin=origin, yhat=v1["lear"])[["origin", "time", "lead", "yhat"]],
        "dnn": v1.assign(origin=origin, yhat=v1["dnn"])[["origin", "time", "lead", "yhat"]],
    }
    past = {o: f for o, f in _issues(BRANCH, DIR).items() if o < origin}
    hist = {}
    for n, file, col in (("ours", "ours_v3", "ours_v3"), ("lear", "lear", "lear"), ("dnn", "dnn", "dnn")):
        lv = [f.assign(origin=o, yhat=f[col])[["origin", "time", "lead", "yhat"]] for o, f in past.items()]
        hist[n] = pd.concat([combo._load(file)[["origin", "time", "lead", "yhat"]], *lv, now[n]], ignore_index=True)
    c = v3.combine(hist["ours"], hist["lear"], hist["dnn"], prices)
    c = c[c["origin"] == origin].rename(columns={"yhat": "combo_v3", "lo": "combo_v3_lo80", "hi": "combo_v3_hi80"})
    out = v1[["time_utc", "local_time", "local_date", "lead", "time", "lear", "dnn", "omip_weekly"]]
    out = out.merge(
        c[["time", "combo_v3", "combo_v3_lo80", "combo_v3_hi80", "w_ours", "w_lear", "w_dnn"]], on="time", how="left"
    ).merge(now["ours"].rename(columns={"yhat": "ours_v3"})[["time", "ours_v3"]], on="time", how="left")
    if len(out) != len(v1) or not np.isfinite(out.select_dtypes("number").to_numpy()).all():
        raise live.LiveError("v3 issue has gaps")
    out["pick_v3"] = live.pick_cheapest_weekday(out[["time", "lead"]].assign(yhat=out["combo_v3"]), origin)
    return out.drop(columns="time")


def issue(origin_arg: str | None, push: bool, dry_run: bool) -> pd.DataFrame:
    origin = live.resolve_origin(origin_arg, None)
    v1 = _issues(V1_BRANCH, V1_DIR).get(origin)
    if v1 is None:
        raise live.LiveError(f"no PREREG-precio issue for {origin.date()} yet; run omie.live issue first")
    path = f"{DIR}/{origin.date()}"
    if not dry_run:
        live.check_deadline(origin, live._now_local(None))
        if _read(BRANCH, path + ".csv") is not None:
            raise FileExistsError(f"{path}.csv is already issued; never overwritten")
    out = compute(origin, v1)
    if dry_run:
        return out
    raw = out.to_csv(index=False).encode()
    code = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))}
    v1_inputs = _read(V1_BRANCH, f"{V1_DIR}/{origin.date()}.inputs.json") or b""
    meta = {
        "origin": str(origin.date()),
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "v1_inputs_sha256": hashlib.sha256(v1_inputs).hexdigest(),
        "code_sha256": code,
    }
    live.check_deadline(origin, live._now_local(None))
    files = {path + ".csv": raw, path + ".inputs.json": (json.dumps(meta, indent=2) + "\n").encode()}
    print("commit", live.commit_live_files(live.ROOT, files, BRANCH, f"live: OMIE v3 issue for {origin.date()}", push))
    return out


def score(push: bool, prices: pd.Series | None = None) -> str:
    issued, v1 = _issues(BRANCH, DIR), _issues(V1_BRANCH, V1_DIR)
    md = ["# Retador v3 en vivo (PREREG-precio-v3.md)", ""]
    with tempfile.TemporaryDirectory() as td:
        for o, f in v1.items():
            f.drop(columns="time").to_csv(Path(td) / f"{o.date()}.csv", index=False)
        if prices is None:
            prices, _ = live._refresh_prices_for_score(Path(td))
        omip = live.build_live_omip_table(Path(td), ds.load_omip())
    done = live._price_days_complete(prices)
    ok = [o for o in issued if o in v1 and all(o + pd.Timedelta(days=k) in done for k in range(1, 8))]
    ended = [o for o in v1 if o >= pd.Timestamp("2026-12-27") and o not in issued]
    md += [
        f"Semanas puntuadas: {len(ok)}. Semanas de v1 sin v3: {len(ended)} ({', '.join(str(o.date()) for o in ended)})",
        "",
    ]
    if ok:
        pick = lambda f, c, o: pd.DataFrame({"origin": o, "time": f["time"], "lead": f["lead"], "yhat": f[c]})  # noqa: E731
        F = {n: pd.concat([pick(issued[o], n, o) for o in ok]) for n in ("combo_v3", "ours_v3", "lear", "dnn")}
        for n in ("combo", "combo_v2"):
            if all(np.isfinite(v1[o][n]).all() for o in ok):
                F[n] = pd.concat([pick(v1[o], n, o) for o in ok])
        res = mt.mae_metrics(F, prices)["overall"]["models"]
        md += ["| modelo | MAE €/MWh | rMAE |", "|---|---|---|"]
        md += [f"| {n} | {m['mae']:.2f} | {m['rmae']:.3f} |" for n, m in res.items()] + [""]
        try:
            g = mt.goal({n: F[n] for n in ("combo_v3", "lear", "dnn")}, prices, omip, candidate="combo_v3")
            md += [f"- {k}: {'pasa' if c['pass'] else 'no pasa'}" for k, c in g["conditions"].items()]
            label = "pasa" if g["pass"] else "no pasa"
        except (KeyError, ValueError) as exc:
            md.append(f"Meta no calculable todavía: {type(exc).__name__}: {exc}")
            label = "no calculable"
        md += ["", f"Meta v3: **{'no concluyente' if len(ok) < MIN_WEEKS else label}**", ""]
    text = "\n".join(md) + "\n"
    if push:
        live.commit_live_files(
            live.ROOT, {f"{DIR}/SCORE.md": text.encode()}, BRANCH, f"live: OMIE v3 score ({len(ok)} weeks)", True
        )
    return text


def main(argv: list[str] | None = None) -> None:
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("issue")
    a.add_argument("--origin")
    g = a.add_mutually_exclusive_group()
    g.add_argument("--push", action="store_true")
    g.add_argument("--dry-run", action="store_true")
    sub.add_parser("score").add_argument("--push", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "score":
        print(score(args.push))
        return
    out = issue(args.origin, args.push, args.dry_run)
    print(out.groupby("local_date")[["ours_v3", "combo_v3"]].mean().round(1).to_string())
    print(
        "media semanal",
        round(out["combo_v3"].mean(), 1),
        "OMIP",
        out["omip_weekly"].iloc[0],
        "pick_v3",
        out["pick_v3"].iloc[0],
    )


if __name__ == "__main__":
    main()
