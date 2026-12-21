"""Weekly level: 7-day mean price from daily origins, with the week's forecast weather and the past weather."""

import warnings

import numpy as np

warnings.filterwarnings("ignore")


def table(t):
    y = np.nanmean(t.y, (1, 2))
    y[np.isnan(t.y).any((1, 2))] = np.nan

    def m(f):
        return np.nanmean(t[f], (1, 2))

    d = {}
    om = t["omip"][:, :, 0]
    d["omip"] = np.nanmean(om, 1)
    for f in ("pm0", "pm1", "pm2", "pm_mean7", "pm_mean14", "pm_mean28", "pm_med14", "pm_max7"):
        d[f] = t[f][:, 0, 0]
    for v in ("wind_es", "shortwave_es", "temperature_es", "cloud_es"):
        if f"wd_{v}" not in t.ix:
            continue
        d["f_" + v] = m("wd_" + v)
        d["d0_" + v] = t["wlm0_" + v][:, 0, 0]
        d["d1_" + v] = t["wlm1_" + v][:, 0, 0]
        d["m7_" + v] = m("w7_" + v)
        d["m28_" + v] = m("w28_" + v)
    d["hol"] = m("is_hol")
    d["xmas"] = m("xmas")
    d["ds"] = m("doy_s")
    d["dc"] = m("doy_c")
    return d, y


def fit(X, y, i, days, a, hl, rel):
    r = np.arange(max(0, i - days), i - 6)
    r = r[np.isfinite(y[r]) & np.isfinite(X[r]).all(1)]
    w = 0.5 ** ((i - r) / hl)
    s = rel[r]
    Y = y[r] - s
    w = w / w.sum()
    m = w @ X[r]
    sd = np.sqrt(w @ (X[r] - m) ** 2) + 1e-9
    Z = (X[r] - m) / sd
    ym = w @ Y
    b = np.linalg.solve((Z * w[:, None]).T @ Z + a * np.eye(Z.shape[1]), (Z * w[:, None]).T @ (Y - ym))
    z = np.clip((X[i] - m) / sd, -4, 4)
    return rel[i] + ym + np.where(np.isfinite(z), z, 0.0) @ b  # a missing input counts as its past mean
