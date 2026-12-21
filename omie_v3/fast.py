"""Fast walk-forward fits: tensor (origin, lead, hour, feature) and batched ridge solves."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

ID = ("origin", "lead", "hour", "target", "y")


class T:
    def __init__(s, df):
        s.F = [c for c in df if c not in ID]
        s.O = pd.DatetimeIndex(df.origin.unique())
        n = len(s.O)
        s.X = df[s.F].to_numpy("float32").reshape(n, 7, 24, -1)
        s.y = df.y.to_numpy(float).reshape(n, 7, 24)
        s.ix = {f: i for i, f in enumerate(s.F)}

    def pos(s, o):
        return s.O.get_loc(o)

    def __getitem__(s, f):
        return s.X[..., s.ix[f]].astype(float)


def ridge(t: T, o, C, days, alphas, base=None, basew=0.0, hl=None):
    """{alpha: (7,24)}; target = y - basew*base (a (n,7,24) array)."""
    i = t.pos(o)
    ci = [t.ix[c] for c in C]
    res = {a: np.zeros((7, 24)) for a in alphas}
    y = t.y if base is None else t.y - basew * base
    for k in range(7):
        a0, a1 = max(0, i - days), i - k  # origins < i-k  -> target <= o
        X = t.X[a0:a1, k][:, :, ci].astype("float64").transpose(1, 0, 2)
        x = t.X[i, k][:, ci].astype("float64")
        Y = y[a0:a1, k].T.copy()
        w = np.ones(a1 - a0) if hl is None else 0.5 ** ((i - np.arange(a0, a1)) / hl)
        ok = np.isfinite(Y)
        W = ok * w[None]
        Y = np.where(ok, Y, 0)
        sw = W.sum(1)[:, None]
        fin = np.isfinite(X)
        mu = (np.where(fin, X, 0) * W[..., None]).sum(1) / np.maximum((fin * W[..., None]).sum(1), 1e-9)
        X = np.where(fin, X, mu[:, None])
        x = np.where(np.isfinite(x), x, mu)
        m = (X * W[..., None]).sum(1) / sw
        Z = X - m[:, None]
        sd = np.sqrt((Z**2 * W[..., None]).sum(1) / sw)
        sd[sd < 1e-8] = 1
        Z /= sd[:, None]
        z = (x - m) / sd
        ym = (Y * W).sum(1) / sw[:, 0]
        ZW = (Z * W[..., None]).transpose(0, 2, 1)
        A = ZW @ Z
        b = ZW @ (Y - ym[:, None])[..., None]
        e = np.eye(len(ci))
        for a in alphas:
            res[a][k] = (
                ym + (z * np.linalg.solve(A + a * e, b)[..., 0]).sum(1) + (0 if base is None else basew * base[i, k])
            )
    return res


def anchor(t):
    return np.where(np.isfinite(t["omip"]), 0.5 * t["omip"] + 0.5 * t["pm_mean7"], t["pm_mean7"])


def gbm(t: T, o, C, days, mode="diff", seed=0, frac=1 / 3, nl=31, n=250, lr=0.08, mc=40, hl=500, nj=1, obj="l1"):
    i = t.pos(o)
    rng = np.random.default_rng(seed)
    A = anchor(t)
    ci = [t.ix[c] for c in C]
    pc = [j for j, c in enumerate(C) if (c[0] == "p" and c not in ("pre_hol", "post_hol")) or c == "omip"]
    idx = np.arange(max(0, i - days), i)
    idx = np.sort(rng.choice(idx, int(len(idx) * frac), replace=False))
    k, h = np.meshgrid(np.arange(7), np.arange(24), indexing="ij")

    def prep(ii):
        X = t.X[ii][..., ci].copy()
        a = A[ii]
        s = np.maximum(a, 20) if mode == "ratio" else np.ones_like(a)
        X[..., pc] = (X[..., pc] - a[..., None]) / s[..., None]

        def B(q):
            return np.broadcast_to(q[None, ..., None], (*a.shape, 1)).astype("float32")

        return np.concatenate([X, a[..., None], B(k), B(h)], -1).astype("float32"), a, s

    X, a, s = prep(idx)
    x, ae, se = prep(np.array([i]))
    y = t.y[idx]
    age = i - idx
    ok = np.isfinite(y) & ((idx[:, None, None] + k[None] + 1) <= i)
    w = (s if mode == "ratio" else 1.0) * np.broadcast_to(0.5 ** (age / hl)[:, None, None], y.shape)
    m = lgb.LGBMRegressor(
        objective=obj,
        n_estimators=n,
        learning_rate=lr,
        num_leaves=nl,
        min_child_samples=mc,
        feature_fraction=0.35,
        bagging_fraction=0.8,
        bagging_freq=1,
        reg_lambda=5,
        n_jobs=nj,
        random_state=seed,
        verbose=-1,
        deterministic=True,
        force_row_wise=True,
        max_bin=127,
    )
    m.fit(X[ok], ((y - a) / s)[ok], sample_weight=np.asarray(w)[ok])
    return (m.predict(x.reshape(-1, x.shape[-1])).reshape(1, 7, 24) * se + ae)[0]


def score(t, P, name, show=True):
    """P: {origin: (7,24)}."""
    os_ = list(P)
    E = np.stack([P[o] - t.y[t.pos(o)] for o in os_])
    lv = np.nanmean(E, (1, 2), keepdims=True)
    r = np.nanmean(abs(E))
    if show:
        print(
            f"{name:36s} MAE {r:.3f} | shape {np.nanmean(abs(E - lv)):.3f} | weekly {abs(lv).mean():.3f} | leads",
            np.nanmean(abs(E), (0, 2)).round(1).tolist(),
            flush=True,
        )
    return r
