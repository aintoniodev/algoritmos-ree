"""Challenger forecaster v2 (PREREG-precio-v2.md), issued next to the PREREG-precio combination.

Two changes to our model and one post-correction, everything else as in PREREG-precio:

1. The raw ridge target is no longer shifted one-for-one by the target week's OMIP settlement
   (``raw_offset_weight=0``): OMIP stays a feature, so its effect can differ by hour (gas sets the evening,
   solar the midday).  The asinh candidate is computed on the price minus OMIP (``asinh_anchor``).
2. ``combo_v2`` is the PREREG-precio combination (`omie.combo.combo_frame`) of ``ours_v2``, LEAR and DNN.
3. An hourly bias correction: half the mean error per local hour over the previous ``BIAS_ISSUES`` issues,
   minus its mean over the issue's hours, so the weekly mean (and the OMIP comparison) does not move.

    uv run --frozen python -m omie.v2 [--workers N]    # backtest: ours_v2.parquet, combo_v2.parquet
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from omie import backtest as bt
from omie import combo, model
from omie import dataset as ds
from omie.bands import aci_bands
from omie.data import DATA, TZ

CAND_KW = {"raw_offset_weight": 0.0, "asinh_anchor": True}
CACHE = DATA / "cache" / "ours_v2"
BIAS_ISSUES = 8
BIAS_SHRINK = 0.5


def ours_frame(workers: int = 1) -> pd.DataFrame:
    """Backtest of ours_v2 over the evaluated issues (the same nested selection and bands as ours)."""
    prices, weather, omip = ds.load_prices(), ds.load_weather(), ds.load_omip()
    panel = model.build_panel(prices, weather, omip, start=model.TRAIN_START, end=bt.EVAL_LAST)
    origins = bt.sundays(bt.CAND_START, bt.EVAL_LAST)
    cand = bt.ensure_candidates(panel, origins, cache_dir=CACHE, workers=workers, cand_kwargs=CAND_KW)
    sel = bt.walk_forward_select(
        origins, cand, panel, eval_from=pd.Timestamp(bt.WARM_START), weekly_table=bt.build_weekly_table(prices, omip)
    )
    out = [o for o in origins if o >= pd.Timestamp(bt.WARM_START)]
    f = aci_bands(
        bt.build_forecast_frames(out, sel["final_arrays"]),
        prices,
        alpha=bt.BAND_ALPHA,
        gamma=bt.BAND_GAMMA,
        span=bt.BAND_SPAN,
        min_scale=bt.BAND_MIN_SCALE,
    )
    f["origin"] = pd.to_datetime(f["origin"]).dt.normalize()
    f["time"] = pd.to_datetime(f["time"], utc=True)
    f = f[f["origin"] >= pd.Timestamp(bt.EVAL_FIRST)]
    return f[["origin", "time", "lead", "yhat", "lo", "hi"]].reset_index(drop=True)


def hourly_bias(frame: pd.DataFrame, prices: pd.Series) -> pd.DataFrame:
    """Zero-mean hourly bias correction of yhat, lo and hi, from earlier issues' errors only.

    ``frame`` has origin, time, yhat, lo, hi for every issue so far.  For issue ``o`` the correction uses the
    ``BIAS_ISSUES`` previous issues and only prices of hours before the end of Sunday ``o`` (known at 09:30).
    """
    df = frame.copy()
    df["origin"] = pd.to_datetime(df["origin"]).dt.tz_localize(None).dt.normalize()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    p = prices.copy()
    p.index = pd.to_datetime(p.index, utc=True)
    df["actual"] = p.reindex(df["time"]).to_numpy()
    df["hour"] = df["time"].dt.tz_convert(TZ).dt.hour
    origins = sorted(df["origin"].unique())
    parts = []
    for i, o in enumerate(origins):
        cur = df[df["origin"] == o].copy()
        known_until = (pd.Timestamp(o) + pd.Timedelta(days=1)).tz_localize(TZ).tz_convert("UTC")
        prev = origins[max(0, i - BIAS_ISSUES) : i]
        past = df[df["origin"].isin(prev) & (df["time"] < known_until)].dropna(subset=["actual"])
        corr = np.zeros(len(cur))
        if len(past):
            bias = (past["yhat"] - past["actual"]).groupby(past["hour"]).mean()
            corr = cur["hour"].map(bias).fillna(0.0).to_numpy(dtype=float) * BIAS_SHRINK
            corr = corr - corr.mean()
        for c in ("yhat", "lo", "hi"):
            cur[c] = cur[c].to_numpy(dtype=float) - corr
        parts.append(cur)
    return pd.concat(parts, ignore_index=True).drop(columns=["actual", "hour"])


def combo_v2_frame(base: pd.DataFrame, prices: pd.Series) -> pd.DataFrame:
    """``base`` has origin, time, lead, ours (= ours_v2), lear, dnn for every issue so far."""
    return hourly_bias(combo.combo_frame(base, prices), prices)


def backtest_base() -> pd.DataFrame:
    """Hourly ours_v2 (as column ``ours``), lear and dnn forecasts of the backtest issues."""
    names = {"ours_v2": "ours", "lear": "lear", "dnn": "dnn"}
    frames = [combo._load(n)[["origin", "time", "lead", "yhat"]].rename(columns={"yhat": c}) for n, c in names.items()]
    df = frames[0]
    for f in frames[1:]:
        df = df.merge(f, on=["origin", "time", "lead"], how="inner")
    return df


def main(argv: list[str] | None = None) -> None:
    from omie import metrics as M

    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    prices = ds.load_prices()
    ours = ours_frame(args.workers)
    ours.to_parquet(f"{combo.FORECASTS}/ours_v2.parquet", index=False)
    res = combo_v2_frame(backtest_base(), prices)
    res.to_parquet(f"{combo.FORECASTS}/combo_v2.parquet", index=False)
    F = {"combo_v2": res[["origin", "time", "lead", "yhat", "lo", "hi"]], "ours_v2": ours}
    F.update({n: combo._load(n) for n in ("combo", "ours", "lear", "dnn")})
    mae = M.mae_metrics(F, prices)["overall"]["models"]
    print({k: round(v["mae"], 3) for k, v in mae.items()})
    y = prices.reindex(pd.to_datetime(res["time"], utc=True)).to_numpy()
    print("coverage", round(float(((y >= res["lo"]) & (y <= res["hi"])).mean()), 4))
    g = M.goal(
        {"combo_v2": F["combo_v2"], "lear": F["lear"], "dnn": F["dnn"]}, prices, ds.load_omip(), candidate="combo_v2"
    )
    print({k: v["pass"] for k, v in g["conditions"].items()}, g["conditions"]["mae_vs_better_of_lear_dnn"]["dm_p"])


if __name__ == "__main__":
    main()
