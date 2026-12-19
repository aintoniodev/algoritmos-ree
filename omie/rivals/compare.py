"""Collect chunked forecasts, build ensembles and compare with paper/published forecasts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    DNN_LAYERS,
    LEAR_WINDOWS,
    PAPER_BE,
    RESULTS,
    daily_2d,
    load_published,
    load_split,
    metrics,
    pct_diff,
    published_2d,
)

TOL = 2.0


def collect(model: str, name: str, tag: str | None = None) -> pd.DataFrame | None:
    if model == "lear":
        d = RESULTS / "lear" / f"cw{name}"
    else:
        d = RESULTS / "dnn" / f"nl{name}"
        if tag:
            d = d / tag
    files = sorted(d.glob("chunk_*.csv"))
    if not files:
        return None
    frames = [pd.read_csv(f, parse_dates=["date"]) for f in files]
    df = pd.concat(frames, ignore_index=True).drop_duplicates("date").sort_values("date")
    df = df.set_index("date")
    df.columns = [f"h{k}" for k in range(24)]
    return df


def ensemble(frames: list[pd.DataFrame]) -> pd.DataFrame:
    idx = frames[0].index
    for f in frames[1:]:
        idx = idx.intersection(f.index)
    stacked = np.stack([f.loc[idx].values for f in frames])
    return pd.DataFrame(stacked.mean(axis=0), index=idx, columns=frames[0].columns)


def sample_metrics(real_full: pd.DataFrame, target_idx: pd.DatetimeIndex, pred: pd.DataFrame) -> dict:
    """MAE and rMAE (weekly naive) restricted to non-contiguous sample days.

    The naive forecast is the real price 7 days earlier, taken from the full
    price history, evaluated on the same sample days.
    """
    real = real_full.loc[target_idx]
    naive = real_full.loc[target_idx - pd.Timedelta(days=7)]
    denom = float(np.mean(np.abs(real.values - naive.values)))
    mae = float(np.mean(np.abs(real.values - pred.loc[target_idx].values)))
    return {"mae": mae, "rmae": mae / denom}


def evaluate(
    label: str,
    ours: pd.DataFrame,
    pub_col: str,
    pub_all: pd.DataFrame,
    real_all: pd.DataFrame,
    sample_dates: pd.DatetimeIndex | None,
    real_full: pd.DataFrame | None = None,
) -> dict:
    target_idx = sample_dates if sample_dates is not None else ours.index
    ours = ours.loc[target_idx]
    pub = published_2d(pub_all, pub_col).loc[target_idx]
    real = real_all.loc[target_idx]
    if sample_dates is not None:
        m_ours = sample_metrics(real_full, target_idx, ours)
        m_pub = sample_metrics(real_full, target_idx, pub)
    else:
        m_ours = metrics(real, ours)
        m_pub = metrics(real, pub)
    paper_mae = PAPER_BE[label]["mae"]
    paper_rmae = PAPER_BE[label]["rmae"]
    ref_pub_mae = m_pub["mae"]
    row = {
        "model": label,
        "days": len(target_idx),
        "paper_mae": paper_mae,
        "paper_rmae": paper_rmae,
        "pub_mae": m_pub["mae"],
        "pub_rmae": m_pub["rmae"],
        "our_mae": m_ours["mae"],
        "our_rmae": m_ours["rmae"],
        "diff_vs_paper_mae_pct": pct_diff(m_ours["mae"], paper_mae),
        "diff_vs_pub_mae_pct": pct_diff(m_ours["mae"], ref_pub_mae),
        "diff_vs_paper_rmae_pct": pct_diff(m_ours["rmae"], paper_rmae),
        "diff_vs_pub_rmae_pct": pct_diff(m_ours["rmae"], m_pub["rmae"]),
        "pass_vs_paper": abs(pct_diff(m_ours["mae"], paper_mae)) <= TOL,
        "pass_vs_pub": abs(pct_diff(m_ours["mae"], ref_pub_mae)) <= TOL,
    }
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dnn-tag", default="sample12", help="subdir under results/dnn/nl<k> (e.g. sample12 or full)")
    args = parser.parse_args()

    df_train, df_test = load_split()
    df_full = pd.concat([df_train, df_test], axis=0)
    real_full = daily_2d(df_full["Price"].values, df_full.index[::24])
    real_all = daily_2d(df_test["Price"].values, df_test.index[::24])
    pub_all = load_published()
    all_dates = real_all.index
    tag = args.dnn_tag
    sample_dates = None
    if tag.startswith("sample"):
        step = int(tag.replace("sample", ""))
        sample_dates = all_dates[::step]
    elif tag != "full":
        sample_dates = None

    rows = []
    # LEAR full period
    for w in LEAR_WINDOWS:
        f = collect("lear", str(w))
        if f is None:
            print(f"missing LEAR {w}")
            continue
        rows.append(evaluate(f"LEAR {w}", f, f"LEAR {w}", pub_all, real_all, None, real_full))
    lear_parts = [collect("lear", str(w)) for w in LEAR_WINDOWS]
    if all(p is not None for p in lear_parts):
        ens = ensemble(lear_parts)
        rows.append(evaluate("LEAR Ensemble", ens, "LEAR Ensemble", pub_all, real_all, None, real_full))

    # DNN (sample or full)
    dnn_parts = {}
    for nl in DNN_LAYERS:
        f = collect("dnn", str(nl), tag)
        if f is None:
            print(f"missing DNN {nl} ({tag})")
            continue
        dnn_parts[nl] = f
        rows.append(evaluate(f"DNN {nl}", f, f"DNN {nl}", pub_all, real_all, sample_dates, real_full))
    if len(dnn_parts) == len(DNN_LAYERS):
        ens = ensemble([dnn_parts[nl] for nl in DNN_LAYERS])
        rows.append(evaluate("DNN Ensemble", ens, "DNN Ensemble", pub_all, real_all, sample_dates, real_full))

    out = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS / f"comparison_{tag}.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(f"DNN tag: {tag}; DNN sample dates: {len(sample_dates) if sample_dates is not None else 'full'}")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
