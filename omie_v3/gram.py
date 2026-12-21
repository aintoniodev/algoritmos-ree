"""Rolling-Gram ridge: moving one week costs 14 rows, and any feature subset/alpha reuses the same moments."""

from __future__ import annotations

import numpy as np


class Gram:
    """Per (lead, hour) moments of [1, X, y] over a rectangular window (days) or exponential decay (half-life hl)."""

    def __init__(s, t, days=None, hl=None):
        s.t, s.days, s.hl = t, days, hl
        F = t.X.shape[-1]
        past = t.X[:900].reshape(-1, F)[::7]
        s.c = np.nan_to_num(np.nanmean(past, 0)).astype(float)
        sd = np.nanstd(past, 0)
        s.s = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1).astype(float)
        s.M = np.zeros((7, 24, F + 2, F + 2))
        s.lo = np.zeros(7, int)
        s.hi = np.zeros(7, int)
        s.last = None

    def rows(s, k, a, b):
        X = np.nan_to_num((s.t.X[a:b, k] - s.c) / s.s)
        n = b - a
        y = s.t.y[a:b, k][..., None]
        ok = np.isfinite(y)
        R = np.concatenate([np.ones((n, 24, 1)), X, np.where(ok, y, 0)], -1) * ok
        return R.transpose(1, 0, 2)

    def _add(s, k, a, b, sg, w=None):
        for q in range(a, b, 120):
            e = min(b, q + 120)
            R = s.rows(k, q, e)
            L = R if w is None else R * w[q - a : e - a][None, :, None]
            s.M[k] += sg * (L.transpose(0, 2, 1) @ R)

    def advance(s, o):
        i = s.t.pos(o)
        for k in range(7):
            hi = i - k
            lo = max(0, i - s.days) if s.days else 0
            if s.hl:
                if s.last is not None:
                    s.M[k] *= 0.5 ** ((i - s.last) / s.hl)
                a = s.hi[k]
                s._add(k, a, hi, 1, 0.5 ** ((i - np.arange(a, hi)) / s.hl))
            elif s.hi[k] <= lo or s.hi[k] == 0:
                s.M[k] = 0
                s._add(k, lo, hi, 1)
            else:
                s._add(k, s.hi[k], hi, 1)
                s._add(k, s.lo[k], lo, -1)
            s.lo[k], s.hi[k] = lo, hi
        s.last = i
        return s

    def solve(s, C, alphas, omw=0.0, pen=None):
        """{alpha: (7,24)} for the current origin; target y - omw*omip; pen = per-feature penalty multipliers."""
        i = s.last
        ix = np.array([s.t.ix[c] for c in C])
        M = s.M
        n = M[:, :, 0, 0][..., None]
        j = ix + 1
        mx = M[:, :, 0, j] / n
        G = M[:, :, j[:, None], j] - n[..., None] * mx[..., None] * mx[..., None, :]
        sd = np.sqrt(np.maximum(np.einsum("...ii->...i", G) / n, 1e-6))
        G = G / (sd[..., None] * sd[..., None, :])

        def rhs(c):
            return (M[:, :, j, c] - mx * M[:, :, 0, c][..., None]) / sd, M[:, :, 0, c] / n[..., 0]

        b, ym = rhs(-1)
        q = s.t.ix["omip"]
        z = (np.nan_to_num((s.t.X[i][..., ix] - s.c[ix]) / s.s[ix]) - mx) / sd
        off = 0
        if omw:
            bo, om = rhs(q + 1)
            sc = s.s[q] * omw
            b = b - sc * bo
            ym = ym - sc * om
            off = omw * s.s[q] * np.nan_to_num((s.t.X[i][..., q] - s.c[q]) / s.s[q])
        D = np.diag(np.ones(len(C)) if pen is None else pen)
        out = {}
        for a in alphas:
            out[a] = ym + off + (z * np.linalg.solve(G + a * D, b[..., None])[..., 0]).sum(-1)
        return out


def run(t, origins, sets, alphas, days=None, hl=None, omw=0.0, pens=None):
    """{(set, alpha): {origin: (7,24)}}"""
    g = Gram(t, days, hl)
    out = {}
    for o in origins:
        g.advance(o)
        for nm, C in sets.items():
            for a, v in g.solve(C, alphas, omw, None if pens is None else pens.get(nm)).items():
                out.setdefault((nm, a), {})[o] = v
    return out
