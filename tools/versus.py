"""One forecast against another: the same days for both, how much less error, and a margin that can be read every day."""

from __future__ import annotations

import math

import pandas as pd

ALPHA = 0.05
# Variance of the normal prior on the size of the effect, in units of its standard deviation.  Fixed before looking at
# any live score; it only decides at how many days the margin is narrowest, never how often it is wrong.
PRIOR = 1.0


def margin(gain: pd.Series) -> tuple[float, float] | None:
    """95% confidence sequence for the mean of `gain`; None while the days are too few for any margin.

    A confidence interval is right 95% of the times it is read once.  This page is read every day, so the interval has to
    hold on all the days at once.  It is the t-test martingale of Lai (1976) with a normal prior on the standardized
    effect (Wang and Ramdas, 2024), which by Ville's inequality crosses 1/ALPHA with probability ALPHA at most."""
    x = gain.dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 2:
        return None
    spread = 1 + n * PRIOR
    c = (math.sqrt(spread) / ALPHA) ** (2 / n)
    if c >= spread:
        return None
    half = x.std(ddof=1) / math.sqrt(n) * math.sqrt((n - 1) * (c - 1) / (1 - c / spread))
    return float(x.mean() - half), float(x.mean() + half)


def versus(ours: pd.Series, rival: pd.Series) -> dict:
    """Daily errors of two forecasts.  Only the days that both have count."""
    d = pd.concat({"ours": ours, "rival": rival}, axis=1).dropna()
    if d.empty:
        return {"days": 0, "error": None, "rival_error": None, "skill": None, "margin": None, "verdict": "sin datos"}
    error, rival_error = d["ours"].mean(), d["rival"].mean()
    m = margin(d["rival"] - d["ours"])
    verdict = "aún no se sabe"
    if m and m[0] > 0:
        verdict = "falla menos"
    elif m and m[1] < 0:
        verdict = "falla más"
    return {
        "days": len(d),
        "error": round(float(error), 1),
        "rival_error": round(float(rival_error), 1),
        "skill": round(float(1 - error / rival_error), 3) if rival_error > 0 else None,
        "margin": [round(v, 1) for v in m] if m else None,
        "verdict": verdict,
    }
