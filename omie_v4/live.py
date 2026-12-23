"""Sunday issue and weekly score of v4 (PREREG-precio-v4.md), on the branch `live/omie-v4`.

Runs last on Sunday, after `omie.live issue` and `omie_v3.live issue`, so that nothing here can delay them. LEAR, DNN,
OMIP, prices and the GFS weather are the ones archived by the first of those issues.

    uv run --frozen python -m omie_v4.live issue [--push | --dry-run] [--origin AAAA-MM-DD]
    uv run --frozen python -m omie_v4.live score [--push]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from omie import combo, live
from omie import dataset as ds
from omie import metrics as mt
from omie_v3 import live as l3
from omie_v3 import v3
from omie_v4 import inputs, v4

BRANCH = "live/omie-v4"
DIR = "live/omie_v4"
COLS = ["origin", "time", "lead", "yhat"]


def compute(origin: pd.Timestamp, v1: pd.DataFrame) -> pd.DataFrame:
    prices, weather, omip = l3.archived_inputs(origin)
    last = prices.index.max().tz_convert(live.TZ).normalize().tz_localize(None)
    if last != origin:
        raise live.LiveError(f"archived prices end on {last.date()}, expected {origin.date()}")
    t, new = v4.table(prices, weather, omip, origin, **inputs.load(origin))
    inputs.check(t, [*new, "omip", "wlm0_wind_es", "wlm1_wind_es", "wd_wind_es"], origin)
    now = {"ours": v3.to_frame(v4.forecast(t, new, [origin]))[COLS]}
    now |= {n: v1.assign(origin=origin, yhat=v1[n])[COLS] for n in ("lear", "dnn")}
    past = {o: f for o, f in l3._issues(BRANCH, DIR).items() if o < origin}
    hist = {}
    for n, col in (("ours", "ours_v4"), ("lear", "lear"), ("dnn", "dnn")):
        lv = [f.assign(origin=o, yhat=f[col])[COLS] for o, f in past.items()]
        hist[n] = pd.concat([combo._load(col)[COLS], *lv, now[n]], ignore_index=True)
    c = v3.combine(hist["ours"], hist["lear"], hist["dnn"], prices)
    c = c[c["origin"] == origin].rename(columns={"yhat": "combo_v4", "lo": "combo_v4_lo80", "hi": "combo_v4_hi80"})
    out = v1[["time_utc", "local_time", "local_date", "lead", "time", "lear", "dnn", "omip_weekly"]]
    out = out.merge(
        c[["time", "combo_v4", "combo_v4_lo80", "combo_v4_hi80", "w_ours", "w_lear", "w_dnn"]], on="time", how="left"
    ).merge(now["ours"].rename(columns={"yhat": "ours_v4"})[["time", "ours_v4"]], on="time", how="left")
    if len(out) != len(v1) or not np.isfinite(out.select_dtypes("number").to_numpy()).all():
        raise live.LiveError("v4 issue has gaps")
    out["pick_v4"] = live.pick_cheapest_weekday(out[["time", "lead"]].assign(yhat=out["combo_v4"]), origin)
    return out.drop(columns="time")


def issue(origin_arg: str | None, push: bool, dry_run: bool) -> pd.DataFrame:
    origin = live.resolve_origin(origin_arg, None)
    v1 = l3._issues(l3.V1_BRANCH, l3.V1_DIR).get(origin)
    if v1 is None:
        raise live.LiveError(f"no PREREG-precio issue for {origin.date()} yet; run omie.live issue first")
    path = f"{DIR}/{origin.date()}"
    if not dry_run:
        live.check_deadline(origin, live._now_local(None))
        if l3._read(BRANCH, path + ".csv") is not None:
            raise FileExistsError(f"{path}.csv is already issued; never overwritten")
    inputs.fetch(origin)
    out = compute(origin, v1)
    if dry_run:
        return out
    code = {
        f"{p.parent.name}/{p.name}": hashlib.sha256(p.read_bytes()).hexdigest()
        for d in ("omie_v3", "omie_v4")
        for p in sorted((Path(__file__).parent.parent / d).glob("*.py"))
    }
    meta = {
        "origin": str(origin.date()),
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "v1_inputs_sha256": hashlib.sha256(
            l3._read(l3.V1_BRANCH, f"{l3.V1_DIR}/{origin.date()}.inputs.json") or b""
        ).hexdigest(),
        "v4_inputs_sha256": inputs.hashes(origin),
        "code_sha256": code,
    }
    live.check_deadline(origin, live._now_local(None))
    files = {
        path + ".csv": out.to_csv(index=False).encode(),
        path + ".inputs.json": (json.dumps(meta, indent=2) + "\n").encode(),
    }
    print("commit", live.commit_live_files(live.ROOT, files, BRANCH, f"live: OMIE v4 issue for {origin.date()}", push))
    return out


def score(push: bool, prices: pd.Series | None = None) -> str:
    issued, v1 = l3._issues(BRANCH, DIR), l3._issues(l3.V1_BRANCH, l3.V1_DIR)
    old = l3._issues(l3.BRANCH, l3.DIR)
    with tempfile.TemporaryDirectory() as td:
        for o, f in v1.items():
            f.drop(columns="time").to_csv(Path(td) / f"{o.date()}.csv", index=False)
        if prices is None:
            prices, _ = live._refresh_prices_for_score(Path(td))
        omip = live.build_live_omip_table(Path(td), ds.load_omip())
    done = live._price_days_complete(prices)
    ok = [o for o in issued if o in v1 and all(o + pd.Timedelta(days=k) in done for k in range(1, 8))]
    lost = [str(o.date()) for o in v1 if issued and o > min(issued) and o not in issued]
    md = ["# Retador v4 en vivo (PREREG-precio-v4.md)", ""]
    md += [f"Semanas puntuadas: {len(ok)}. Semanas de v1 sin v4: {len(lost)} ({', '.join(lost)})", ""]
    if ok:
        pick = lambda f, c, o: pd.DataFrame({"origin": o, "time": f["time"], "lead": f["lead"], "yhat": f[c]})  # noqa: E731
        F = {n: pd.concat([pick(issued[o], n, o) for o in ok]) for n in ("combo_v4", "ours_v4", "lear", "dnn")}
        for n, src in (("combo", v1), ("combo_v2", v1), ("combo_v3", old)):
            if all(o in src and np.isfinite(src[o][n]).all() for o in ok):
                F[n] = pd.concat([pick(src[o], n, o) for o in ok])
        res = mt.mae_metrics(F, prices)["overall"]["models"]
        md += ["| modelo | MAE €/MWh | rMAE |", "|---|---|---|"]
        md += [f"| {n} | {m['mae']:.2f} | {m['rmae']:.3f} |" for n, m in res.items()] + [""]
        try:
            g = mt.goal({n: F[n] for n in ("combo_v4", "lear", "dnn")}, prices, omip, candidate="combo_v4")
            md += [f"- {k}: {'pasa' if c['pass'] else 'no pasa'}" for k, c in g["conditions"].items()]
            label = "pasa" if g["pass"] else "no pasa"
        except (KeyError, ValueError) as exc:
            md.append(f"Meta no calculable todavía: {type(exc).__name__}: {exc}")
            label = "no calculable"
        md += ["", f"Meta v4: **{'no concluyente' if len(ok) < l3.MIN_WEEKS else label}**", ""]
    text = "\n".join(md) + "\n"
    if push:
        live.commit_live_files(
            live.ROOT, {f"{DIR}/SCORE.md": text.encode()}, BRANCH, f"live: OMIE v4 score ({len(ok)} weeks)", True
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
    print(out.groupby("local_date")[["ours_v4", "combo_v4"]].mean().round(1).to_string())
    print("media semanal", round(out["combo_v4"].mean(), 1), "OMIP", out["omip_weekly"].iloc[0], out["pick_v4"].iloc[0])


if __name__ == "__main__":
    main()
