"""Whole-day models: one row per target day, 24 outputs (the relative profile of D).

A different view of the same leak-tested feature frame (gridfc.features): the hourly columns of the 24 rows of
day D are laid side by side, so each output hour can read the full profile of D-2 / D-7 and the 24 forecast
temperatures, not only its own hour.  Nothing is read that the hourly rows of D do not already hold."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import Model, features_for

HOURLY = ["lag_48", "lag_168", "lag_336", "lag_sun", "lag_sat", "lag_24", "temp", "sw", "cc", "temp_dlt_m2", "temp_dlt_m7",
          "hdd", "cdd"]
DAILY = ["dow", "doy_sin", "doy_cos", "hol_frac", "hol_nat", "hol_reg", "bridge", "workday_frac", "hol_frac_m1", "hol_frac_m2",
         "hol_frac_m7", "hol_frac_m8", "hol_frac_m14", "hol_frac_p1", "xmas", "xmas_day", "august", "easter_off",
         "hol_MD", "hol_CT", "hol_AN", "hol_VC", "hol_PV", "dmean_m2", "dmean_m3", "dmean_m7", "dmean_m8", "dmin_m2", "dmax_m2",
         "ref_trend", "mor_h0", "mor_h3", "mor_h5", "mor_h6", "mor_h7", "mor_h8", "mor_mean", "mor_wow", "mor_dod", "mor_ramp",
         "m9", "m9_wow", "m9_dod", "m9_ramp_chg", "temp_dmean", "temp_dmin", "temp_dmax", "temp_ma72", "temp_ma168",
         "temp_dlt_ref", "hdd_d", "cdd_d", "hdd_d_dlt7", "cdd_d_dlt7", "hdd_d_dlt2", "cdd_d_dlt2", "sw_d", "cc_d", "regime"]


def day_frame(X: pd.DataFrame):
    """(daily design, daily 24-column relative target, ref per day, valid-day mask)."""
    d, h = pd.to_datetime(X["date"].values), X["hour"].values
    first = ~pd.Series(d).duplicated().values
    Z = X.loc[first, [c for c in DAILY if c in X]].astype(float).set_index(d[first])
    for k in range(7):
        Z[f"dow{k}"] = (Z["dow"] == k).astype(float)
        Z[f"dow{k}_hol"] = Z[f"dow{k}"] * Z["hol_frac"]
    for k in range(20):
        Z[f"xmas{k}"] = (Z["xmas_day"] == k).astype(float)
    for k in range(-8, 3):
        Z[f"easter{k}"] = (Z["easter_off"] == k).astype(float)
    for c in ("hdd_d", "cdd_d", "temp_dmean"):
        Z[c + "_sq"] = Z[c] ** 2
        Z[c + "_wd"] = Z[c] * Z["workday_frac"]
    Z = Z.drop(columns=["dow", "xmas_day", "easter_off"])
    wide = [Z]
    for c in [c for c in HOURLY if c in X]:
        p = pd.DataFrame({"d": d, "h": h, "v": X[c].astype(float).values}).pivot_table(index="d", columns="h", values="v", aggfunc="mean")
        wide.append(p.reindex(Z.index).reindex(columns=range(24)).add_prefix(c + "_h"))
    Z = pd.concat(wide, axis=1)
    rel = (X["y"] / X["ref"]).where(X["valid"]).values
    Y = pd.DataFrame({"d": d, "h": h, "v": rel}).pivot_table(index="d", columns="h", values="v", aggfunc="mean").reindex(Z.index).reindex(columns=range(24))
    ref = pd.Series(X["ref"].values[first], index=Z.index)
    return Z, Y, ref


class DayModel(Model):
    def __init__(self, cfg, kind="ridge", alpha=30.0, train_start="2016-02-01", halflife_days=730, seeds=(0, 1, 2), hidden=(256, 128)):
        self.cfg, self.kind, self.alpha, self.train_start, self.hl = cfg, kind, alpha, train_start, halflife_days
        self.seeds, self.hidden = seeds, hidden

    def _frames(self, ds):
        X = features_for(ds, self.cfg)
        if getattr(self, "_for", None) is not X:
            self._Z, self._Y, self._ref = day_frame(X)
            self._for = X
        return X, self._Z, self._Y, self._ref

    def fit(self, ds, train_end):
        X, Z, Y, ref = self._frames(ds)
        m = ((Z.index <= pd.Timestamp(train_end)) & (Z.index >= pd.Timestamp(self.train_start)) & Y.notna().all(axis=1)
             & ref.notna() & Z["lag_48_h12"].notna()).values
        tr = Z[m]
        self.mu, self.sd = tr.mean(), tr.std().replace(0, 1.0).fillna(1.0)
        A = ((tr - self.mu) / self.sd).fillna(0.0).clip(-8, 8).values
        Yt = Y[m].values
        self.ymu = Yt.mean(axis=0)
        w = 0.5 ** ((pd.Timestamp(train_end) - tr.index).days.values / self.hl) if self.hl else np.ones(len(tr))
        if self.kind == "ridge":
            from sklearn.linear_model import Ridge
            self.models = [Ridge(alpha=self.alpha).fit(A, Yt - self.ymu, sample_weight=w)]
        else:
            self.models = [_fit_mlp(A, Yt - self.ymu, w, self.hidden, self.alpha, s) for s in self.seeds]
        return self

    def predict(self, ds, days):
        X, Z, Y, ref = self._frames(ds)
        m = X["date"].isin(days).values
        dd = pd.to_datetime(X["date"].values[m])
        A = ((Z.reindex(dd.unique()) - self.mu) / self.sd).fillna(0.0).clip(-8, 8)
        P = np.mean([mdl.predict(A.values) for mdl in self.models], axis=0) * (1.0 if self.kind == "ridge" else 0.01) + self.ymu
        P = pd.DataFrame(P, index=A.index, columns=range(24))
        rel = P.values[A.index.get_indexer(dd), X["hour"].values[m]]
        return pd.Series(rel * X["ref"].values[m], index=X.index[m])


def _fit_mlp(A, Y, w, hidden, alpha, seed):
    """scikit-learn MLP (no sample weights): recency weighting by resampling the training days with probability
    proportional to their weight.  Fixed number of epochs; no early stopping, so no data is held out."""
    from sklearn.neural_network import MLPRegressor
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(A), size=len(A), replace=True, p=w / w.sum())
    return MLPRegressor(hidden_layer_sizes=hidden, alpha=alpha, learning_rate_init=1e-3, max_iter=60, batch_size=64,
                        early_stopping=False, random_state=seed, tol=0.0, n_iter_no_change=1000).fit(A[pick], Y[pick] * 100)
