"""Adaptive conformal inference bands (Gibbs and Candes 2021, arXiv:2106.00170) for OMIE forecasts.

The 80 % interval for an hour is yhat +/- q * scale, where the score is |error| / scale and `scale` is an
exponentially weighted mean of past absolute errors for the same lead, so it tracks rising prices.  State
(alpha, scale, score history) is kept separately per lead and is updated only with outcomes already known
at the Sunday issue: at origin o that includes every target hour of the previous target week.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import _as_prices, _local_dates, _norm_forecast, _year_quarter


def _initial_scale(prices: pd.Series, first_origin: pd.Timestamp, min_scale: float) -> float:
    """Median absolute 7-day price change using only prices known at the first issue."""
    p = prices.dropna()
    known = pd.DatetimeIndex(_local_dates(pd.DatetimeIndex(p.index))) <= pd.Timestamp(first_origin)
    p = p[known]
    if len(p) < 48:
        return max(min_scale, 1.0)
    prior = pd.Series(p.to_numpy(), index=pd.DatetimeIndex(p.index) - pd.Timedelta(days=7))
    diff = (p - prices.reindex(prior.index).set_axis(p.index)).abs().dropna()
    if len(diff) < 24:
        return max(min_scale, 1.0)
    return max(float(np.median(diff.to_numpy())), min_scale)


def _quantile(scores: list[float], alpha_t: float) -> float:
    """Conformal quantile at level 1 - alpha_t, handling alpha_t outside [0, 1] explicitly."""
    if not scores:
        return 1.2816  # normal 80 % two-sided fallback before any known score
    if alpha_t <= 0.0:
        return float(np.max(scores))
    if alpha_t >= 1.0:
        return 0.0
    return float(np.quantile(scores, 1.0 - alpha_t))


def aci_bands(
    forecast: pd.DataFrame,
    prices: pd.Series,
    alpha: float = 0.2,
    gamma: float = 0.05,
    span: float = 4.0,
    min_scale: float = 1.0,
) -> pd.DataFrame:
    """Attach 80 % ACI bands lo/hi to a forecast frame, using only outcomes known at each issue.

    `alpha` is the target miscoverage (0.2 for 80 % coverage).  `gamma` is the ACI step and `span` the
    effective memory (in issue weeks) of the error-level scale.
    """
    prices = _as_prices(prices)
    f = _norm_forecast(forecast)
    f = f.sort_values(["origin", "time"]).reset_index(drop=True)
    origins = sorted(f["origin"].unique())
    first_origin = pd.Timestamp(origins[0]) if origins else pd.Timestamp("2025-01-05")
    init = _initial_scale(prices, first_origin, min_scale)
    leads = sorted(f["lead"].unique())
    # Per-lead state.
    scale_state = {k: init for k in leads}
    alpha_state = {k: float(alpha) for k in leads}
    scores: dict[int, list[float]] = {k: [] for k in leads}
    beta = 2.0 / (span + 1.0)

    out = f.copy()
    out["lo"] = np.nan
    out["hi"] = np.nan
    out["scale"] = np.nan
    out["q"] = np.nan
    out["covered"] = False

    for o in origins:
        idx = f.index[f["origin"] == o]
        block = f.loc[idx]
        current_scale = dict(scale_state)
        current_q = {k: _quantile(scores[k], alpha_state[k]) for k in leads}
        for i in idx:
            k = int(f.at[i, "lead"])
            sc = current_scale[k]
            q = current_q[k]
            out.at[i, "scale"] = sc
            out.at[i, "q"] = q
            out.at[i, "lo"] = float(f.at[i, "yhat"]) - q * sc
            out.at[i, "hi"] = float(f.at[i, "yhat"]) + q * sc
        # Outcomes of this origin become known before the next Sunday issue; update state now.
        actual = prices.reindex(block["time"].to_numpy()).to_numpy(dtype=float)
        covered = (
            np.isfinite(actual) & (actual >= out.loc[idx, "lo"].to_numpy()) & (actual <= out.loc[idx, "hi"].to_numpy())
        )
        out.loc[idx, "covered"] = covered
        for k in leads:
            rows_k = block["lead"].to_numpy() == k
            if not rows_k.any():
                continue
            act_k = actual[rows_k]
            ok = np.isfinite(act_k)
            if not ok.any():
                continue
            err_k = np.abs(act_k[ok] - block["yhat"].to_numpy()[rows_k][ok])
            sc_k = current_scale[k]
            scores[k].extend((err_k / sc_k).tolist())
            mean_err = float(err_k.mean())
            scale_state[k] = max((1.0 - beta) * sc_k + beta * mean_err, min_scale)
            miss_rate = float(1.0 - covered[rows_k][ok].mean())
            alpha_state[k] = alpha_state[k] + gamma * (float(alpha) - miss_rate)
    return out


def band_report(
    forecast: pd.DataFrame,
    prices: pd.Series,
    alpha: float = 0.2,
    gamma: float = 0.05,
    span: float = 4.0,
    min_scale: float = 1.0,
    eval_from: str | None = None,
) -> dict:
    """Bands plus coverage by lead and quarter, 75-85 % pass/fail for both, and mean width.

    Origins before `eval_from` only warm up the band state; they are not scored."""
    b = aci_bands(forecast, prices, alpha=alpha, gamma=gamma, span=span, min_scale=min_scale)
    if eval_from is not None:
        b = b[b["origin"] >= pd.Timestamp(eval_from)]
    b = b.dropna(subset=["lo", "hi"]).copy()
    b["width"] = b["hi"] - b["lo"]
    b = b[np.isfinite(_as_prices(prices).reindex(b["time"].to_numpy()).to_numpy())]
    b["quarter"] = _year_quarter(b["time"])
    by_lead = {}
    pass_by_lead = {}
    for k in sorted(b["lead"].unique()):
        sub = b[b["lead"] == k]
        cov = float(sub["covered"].mean()) if len(sub) else float("nan")
        by_lead[int(k)] = {
            "coverage": cov,
            "mean_width": float(sub["width"].mean()),
            "n_hours": int(len(sub)),
        }
        pass_by_lead[int(k)] = bool(0.75 <= cov <= 0.85)
    by_quarter = {}
    for q, sub in b.groupby("quarter"):
        by_quarter[str(q)] = {
            "coverage": float(sub["covered"].mean()),
            "mean_width": float(sub["width"].mean()),
            "n_hours": int(len(sub)),
        }
    pass_by_quarter = {q: bool(0.75 <= v["coverage"] <= 0.85) for q, v in by_quarter.items()}
    return {
        "frame": b,
        "coverage": float(b["covered"].mean()) if len(b) else float("nan"),
        "by_lead": by_lead,
        "by_quarter": by_quarter,
        "pass_by_lead": pass_by_lead,
        "pass_by_quarter": pass_by_quarter,
        "pass_75_85": bool(pass_by_lead) and all(pass_by_lead.values()) and all(pass_by_quarter.values()),
        "mean_width": float(b["width"].mean()) if len(b) else float("nan"),
    }
