"""Per-hour ridge regression on the relative target: a deliberately different learner for the ensemble.
Uses exactly the leakage-tested feature frame of gridfc.features (no new data access)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import Model, features_for

NUM = ["lag_48", "lag_72", "lag_168", "lag_336", "lag_wk_mean", "lag_wk_min", "lag_wk_max", "lag_sun", "lag_sat", "lag_24",
       "dmean_m2", "dmean_m3", "dmean_m7", "dmin_m2", "dmax_m2", "mor_mean", "mor_h0", "mor_h3", "mor_h6", "mor_h8",
       "m9", "lag_168_mom", "lag_168_m9", "mor_wow", "m9_wow", "mor_dod", "m9_dod", "m9_ramp_chg", "ref_trend",
       "lag_y1_rel", "blk_night_m2", "blk_mpeak_m2", "blk_midday_m2", "blk_eve_m2", "blk_midday_m7", "blk_eve_m7",
       "dip_m2", "dip_m7",
       "temp", "temp_dmean", "temp_dmin", "temp_dmax", "temp_ma72", "temp_ma168", "temp_m24", "temp_dlt_m2",
       "temp_dlt_m7", "temp_dlt_ref", "hdd", "cdd", "hdd_d", "cdd_d", "hdd_d_dlt7", "cdd_d_dlt7", "hdd_d_dlt2",
       "cdd_d_dlt2", "sw", "sw_d", "sw_dlt7", "cc", "cc_d", "rh", "wind", "precip",
       "hol_frac", "hol_nat", "hol_reg", "bridge", "workday_frac", "hol_frac_m1", "hol_frac_m2", "hol_frac_m7",
       "hol_frac_m8", "hol_frac_m14", "hol_frac_p1", "xmas", "august", "doy_sin", "doy_cos",
       "hol_MD", "hol_CT", "hol_AN", "hol_VC", "hol_PV"]
SQUARE = ["hdd_d", "cdd_d", "temp_dmean", "hdd", "cdd", "temp_dlt_ref"]
INDICATOR = ["lag_24", "sw", "lag_y1_rel"]


RICH_NUM = ["lag_96", "lag_120", "lag_144", "lag_192", "lag_504", "lag_672", "mor_h5", "mor_h7", "mor_ramp", "m9_ramp",
            "dmean_m8", "dmean_m14", "dmin_m7", "dmax_m7", "blk_night_m7", "blk_mpeak_m7", "blk_midday_m3", "evr_m2",
            "evr_m7", "temp_dlt_m1", "temp_dmean_m1", "temp_dmean_m2", "temp_dmean_m7", "dist_nat_hol",
            "t_madrid", "t_barcelona", "t_valencia", "t_sevilla", "t_malaga", "t_bilbao", "t_zaragoza", "t_valladolid",
            "t_spread", "ref_yoy"]


NEW_ONLY = ("dsw_obs_m2", "dsw_obs_m7")


def split_by_regime(A: np.ndarray, cols: list, regime: np.ndarray) -> np.ndarray:
    """REE's "Real" includes the self-consumed solar from SELF_CONSUMPTION_SINCE on.  Before that date radiation
    LOWERED the measured demand (behind-the-meter solar); afterwards it does not.  Every (already standardised)
    radiation / cloud column is split in two: one that is zero in the new regime and one that is zero in the old
    one.  Both keep the scale of the original column, so the ridge penalty shrinks the new coefficients towards
    "no dependence on radiation" until enough data says otherwise.  Seasonal interactions get no new copy: a few
    months of the new regime cannot identify them."""
    r = regime > 0
    solar = [i for i, c in enumerate(cols) if c.split("_")[0] in ("sw", "cc", "dsw") or c == "has_sw"]
    new = [i for i in solar if not cols[i].endswith(("_x_s1", "_x_c1"))]
    out = A.copy()
    out[np.ix_(r, solar)] = 0.0
    old_zero = [i for i in solar if cols[i] in NEW_ONLY]
    out[:, old_zero] = 0.0
    return np.hstack([out, np.where(r[:, None], A[:, new], 0.0)])


class _Cols(dict):
    """Design columns being assembled (name -> Series); `c in Z` / `Z[c]` read like the frame they become."""


def design(X: pd.DataFrame, rich: int = 0) -> pd.DataFrame:
    cols = [c for c in NUM + (RICH_NUM if rich else []) if c in X]
    Z = _Cols({c: X[c].astype(float) for c in cols})     # columns in insertion order; one frame at the end
    for c in SQUARE:
        if c in Z:
            Z[c + "_sq"] = Z[c] ** 2
    for c in INDICATOR:
        if c in Z:
            Z["has_" + c] = Z[c].notna().astype(float)
    wd = X["workday_frac"].astype(float) if "workday_frac" in X else (X["dow"] < 5).astype(float)
    for c in ("lag_48", "lag_168", "lag_wk_mean", "lag_sun", "lag_sat", "hdd_d", "cdd_d", "mor_mean", "m9", "sw", "dmean_m2"):
        if c in Z:
            Z[c + "_x_wd"] = Z[c] * wd
    for a, b in (("lag_48", "hol_frac_m2"), ("lag_168", "hol_frac_m7"), ("lag_336", "hol_frac_m14"), ("mor_mean", "hol_frac_m1"),
                 ("m9", "hol_frac_m1"), ("lag_wk_mean", "hol_frac"), ("lag_sun", "hol_frac")):
        if a in Z and b in Z:
            Z[f"{a}_x_{b}"] = Z[a] * Z[b]
    doy = X["doy"].values
    for k in (2, 3):
        Z[f"doy_s{k}"], Z[f"doy_c{k}"] = np.sin(2 * np.pi * k * doy / 365.25), np.cos(2 * np.pi * k * doy / 365.25)
    for d in range(7):
        Z[f"dow_{d}"] = (X["dow"].values == d).astype(float)
        Z[f"dow_{d}_hol"] = Z[f"dow_{d}"] * X["hol_frac"].astype(float).values if "hol_frac" in X else 0.0
    if "xmas_day" in X:
        for d in range(20):
            Z[f"xmas_{d}"] = (X["xmas_day"].values == d).astype(float)
    if "easter_off" in X:
        for d in range(-8, 3):
            Z[f"easter_{d}"] = (X["easter_off"].values == d).astype(float)
    if rich:
        # piecewise-linear temperature response (hinges) on the hourly and the daily-mean national temperature
        for c in ("temp", "temp_dmean", "temp_ma72"):
            for k in (6, 10, 14, 18, 22, 26, 30):
                if c in X:
                    Z[f"{c}_h{k}"] = (X[c].astype(float) - k).clip(lower=0)
        for c in ("temp_h18", "temp_h22", "temp_h26", "temp_dmean_h22", "temp_dmean_h26"):
            if c in Z:
                Z[c + "_x_wd"] = Z[c] * wd
        # weekday-specific weights of the main demand lags (Monday leans on D-7, Tue-Fri on D-2 and the D-1 morning)
        for c in ("lag_48", "lag_168", "mor_mean", "m9", "lag_sun", "lag_sat", "dmean_m2", "lag_wk_mean"):
            if c in Z:
                for d in range(7):
                    Z[f"{c}_x_dow{d}"] = Z[c] * Z[f"dow_{d}"]
    if rich >= 2:
        for c in ("lag_48", "lag_168", "mor_mean", "m9"):
            for b in ("hdd_d", "cdd_d"):
                if c in Z and b in Z:
                    Z[f"{c}_x_{b}"] = Z[c] * Z[b]
        for b in ("hdd_d_dlt7", "cdd_d_dlt7", "hdd_d_dlt2", "cdd_d_dlt2", "temp_dlt_ref"):
            if b in Z:
                Z[b + "_x_wd"] = Z[b] * wd
                if "august" in X:
                    Z[b + "_x_aug"] = Z[b] * X["august"].astype(float).values
        for b in ("sw", "sw_dlt7", "cc"):
            if b in Z:
                Z[b + "_x_s1"], Z[b + "_x_c1"] = Z[b] * Z["doy_sin"], Z[b] * Z["doy_cos"]
    if rich >= 3:
        ty = ((pd.to_datetime(X["date"]) - pd.Timestamp("2019-01-01")).dt.days / 365.25).values
        for b in ("sw", "sw_d", "sw_dlt7", "cc"):          # behind-the-meter solar keeps growing
            Z[b + "_x_t"] = Z[b] * ty
        for c in ("temp_dmax", "temp_dmin"):
            for k in (10, 18, 24, 30):
                Z[f"{c}_h{k}"] = (X[c].astype(float) - k).clip(lower=0)
        for d in range(7):
            Z[f"lag_24_x_dow{d}"] = Z["lag_24"] * Z[f"dow_{d}"]
            Z[f"blk_midday_m2_x_dow{d}"] = Z["blk_midday_m2"] * Z[f"dow_{d}"]
    if "regime" in X:
        for c in NEW_ONLY:      # forecast radiation of D minus the latest-run radiation of the lag day
            if c in X:
                Z[c] = X[c].astype(float)
    return pd.DataFrame(Z, index=X.index)


_DESIGN_CACHE: dict = {}


def design_for(X: pd.DataFrame, rich: int) -> pd.DataFrame:
    """design(X, rich), built once per feature frame (a new model is made for every month; the frame is shared)."""
    hit = _DESIGN_CACHE.get((id(X), rich))
    if hit is None or hit[0] is not X:
        hit = _DESIGN_CACHE[(id(X), rich)] = (X, design(X, rich))
    return hit[1]


class HourRidge(Model):
    def __init__(self, cfg, alpha=3.0, train_start="2019-02-01", halflife_days=None, rich=0):
        self.cfg, self.alpha, self.train_start, self.hl, self.rich = cfg, alpha, train_start, halflife_days, rich

    def _frames(self, ds):
        X = features_for(ds, self.cfg)
        if getattr(self, "_Z_for", None) is not X:
            self._Z, self._Z_for = design_for(X, self.rich), X
        return X, self._Z

    def fit(self, ds, train_end):
        from sklearn.linear_model import Ridge
        X, Z = self._frames(ds)
        m = ((X["date"] <= train_end) & X["valid"] & (X.index >= pd.Timestamp(self.train_start, tz="UTC"))
             & X["ref"].notna() & X["lag_48"].notna()).values
        tr = Z[m]
        self.mu, self.sd = tr.mean(), tr.std().replace(0, 1.0).fillna(1.0)
        A = self._matrix(Z[m], X[m])
        y = (X["y"] / X["ref"])[m]
        hr = X["hour"].values[m]
        w = None
        if self.hl:
            age = (pd.Timestamp(train_end) - pd.to_datetime(X["date"][m])).dt.days.values
            w = 0.5 ** (age / self.hl)
        self.models = {}
        for h in range(24):
            k = hr == h
            self.models[h] = Ridge(alpha=self.alpha).fit(A[k], y.values[k], sample_weight=None if w is None else w[k])
        return self

    def _matrix(self, Z, X) -> np.ndarray:
        A = ((Z - self.mu) / self.sd).fillna(0.0).clip(-8, 8).values
        return split_by_regime(A, list(Z.columns), X["regime"].values) if "regime" in X else A

    def predict(self, ds, days):
        X, Z = self._frames(ds)
        m = X["date"].isin(days).values
        A = self._matrix(Z[m], X[m])
        hr = X["hour"].values[m]
        p = np.empty(m.sum())
        for h in range(24):
            k = hr == h
            if k.any():
                p[k] = self.models[h].predict(A[k])
        return pd.Series(p * X["ref"].values[m], index=X.index[m])


class Hybrid(HourRidge):
    """Per-hour ridge + LightGBM on the ridge's cross-fitted residuals (same leak-tested features).
    Cross-fitting uses contiguous time blocks inside the training window only (dates <= train_end)."""

    def __init__(self, cfg, alpha=3.0, train_start="2019-02-01", halflife_days=730, rich=2, folds=6, shrink=1.0,
                 params=None, seeds=(0,)):
        super().__init__(cfg, alpha, train_start, halflife_days, rich)
        self.folds, self.shrink, self.seeds = folds, shrink, seeds
        self.params = dict(objective="l2", n_estimators=500, learning_rate=0.02, num_leaves=15, min_child_samples=60,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0, verbose=-1, n_jobs=2)
        if params:
            self.params.update(params)

    def fit(self, ds, train_end):
        import lightgbm as lgb
        from sklearn.linear_model import Ridge
        from .features import feature_cols
        super().fit(ds, train_end)
        X, Z = self._frames(ds)
        m = ((X["date"] <= train_end) & X["valid"] & (X.index >= pd.Timestamp(self.train_start, tz="UTC"))
             & X["ref"].notna() & X["lag_48"].notna()).values
        A = self._matrix(Z[m], X[m])
        y = (X["y"] / X["ref"]).values[m]
        hr = X["hour"].values[m]
        age = (pd.Timestamp(train_end) - pd.to_datetime(X["date"][m])).dt.days.values
        w = 0.5 ** (age / self.hl) if self.hl else np.ones(len(y))
        block = np.floor(np.linspace(0, self.folds, len(y), endpoint=False)).astype(int)
        oos = np.empty(len(y))
        for f in range(self.folds):
            te = block == f
            for h in range(24):
                k = hr == h
                oos[te & k] = Ridge(alpha=self.alpha).fit(A[~te & k], y[~te & k], sample_weight=w[~te & k]).predict(A[te & k])
        self.gcols = feature_cols(X)
        G = X.loc[m, self.gcols]
        self.gbms = [lgb.LGBMRegressor(**self.params, random_state=s).fit(G, y - oos, sample_weight=w) for s in self.seeds]
        return self

    def predict(self, ds, days):
        p = super().predict(ds, days)
        X, _ = self._frames(ds)
        m = X["date"].isin(days).values
        r = np.mean([g.predict(X.loc[m, self.gcols]) for g in self.gbms], axis=0)
        return p + self.shrink * r * X["ref"].values[m]
