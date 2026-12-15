"""Model registry.  Contract (walk-forward, enforced by gridfc.eval and tests/test_leakage.py):

    m.fit(ds, train_end)      may only use rows whose local date <= train_end
    m.predict(ds, days)       forecast for each local date D in `days`, using only what existed at
                              the issue time of D (D-1 10:00 Europe/Madrid)
"""
from __future__ import annotations

import os
import warnings
from datetime import timedelta

import numpy as np
import pandas as pd

from .data import TZ
from .dataset import Dataset, demand_cutoff, emission_time
from .features import FeatureConfig, build_features, feature_cols

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
warnings.filterwarnings("ignore")

REGISTRY: dict[str, callable] = {}
N_JOBS = 2   # LightGBM threads per fit.  With force_col_wise the trees do not depend on it (each feature's histogram
             # is summed in row order by one thread): 1, 2 and 6 threads give bit-identical forecasts, and 2 is
             # the fastest on a shared machine (measured 12 s vs 216 s for 6 under load).


def register(name, factory):
    REGISTRY[name] = factory


class Model:
    def fit(self, ds: Dataset, train_end) -> "Model":
        return self

    def __getstate__(self):      # fitted models are pickled by gridfc.live; cached feature frames are not part of them
        return {k: v for k, v in self.__dict__.items() if not k.startswith("_")}

    def predict(self, ds: Dataset, days: list) -> pd.Series:
        raise NotImplementedError


def _rows(ds, days):
    return ds.date.isin(days).values


# ------------------------------------------------------------------ references
class ReePrevista(Model):
    """REE's own published forecast. Issue horizon unknown -> reference only, not a fair comparison."""

    def predict(self, ds, days):
        return ds.demand["prevista"][_rows(ds, days)]


class NaiveWeek(Model):
    """Same hour one week earlier."""

    def predict(self, ds, days):
        return ds.y.shift(168)[_rows(ds, days)]


# ------------------------------------------------------------------ OpenSTEF (baseline)
OPENSTEF_WX = {  # OpenSTEF default column name -> Open-Meteo variable (GFS 48h-lead forecast)
    "temperature": "temperature_2m", "radiation": "shortwave_radiation", "windspeed": "wind_speed_10m",
    "pressure": "surface_pressure", "relative_humidity": "relative_humidity_2m",
}


def _patch_openstef():
    """OpenSTEF 4.10 looks up the hourly standard deviation one timestamp at a time, and each lookup formats the
    lead time through a freshly built pydantic TypeAdapter (most of the time of a fit).  Same lookup, vectorized:
    the values are the same floats, taken from the same table."""
    from openstef_models.transforms.postprocessing import confidence_interval_applicator as ci
    if getattr(ci, "_gridfc_fast", False) or not hasattr(ci, "_apply_hourly_stdev"):
        return
    orig = ci._apply_hourly_stdev

    def fast(index, stdev_pivot, horizon):
        if not len(index):
            return orig(index=index, stdev_pivot=stdev_pivot, horizon=horizon)
        col = stdev_pivot[str(horizon)]
        return pd.Series(data=col.loc[index.hour].to_numpy(dtype=float), index=index, name="stdev")

    ci._apply_hourly_stdev = fast
    ci._gridfc_fast = True


class OpenSTEF(Model):
    """OpenSTEF 4.10 `create_forecasting_workflow(ForecastingWorkflowConfig(...))`, everything at its default
    except what the data forces: sample_interval=1h, location=Madrid/ES, mlflow_storage=None.
    See RESULTS.md ("What default means")."""

    def __init__(self, kind="xgboost", weather=("temperature",), train_from="2021-04-01", national_temp=False):
        self.kind, self.weather, self.train_from, self.national_temp = kind, tuple(weather), train_from, national_temp

    def _frame(self, ds):
        df = pd.DataFrame({"load": ds.y_raw.where(ds.valid)})
        for col in self.weather:
            df[col] = ds.weather[("madrid", OPENSTEF_WX[col])]
        if "temperature" in self.weather:
            df["temperature"] = ds.wx["t_gfs"] if self.national_temp else ds.wx["tcg_madrid"]
        df.index.name = "timestamp"
        return df

    def _config(self):
        from openstef_models.presets import ForecastingWorkflowConfig
        from openstef_models.presets.forecasting_workflow import LocationConfig
        from pydantic_extra_types.coordinate import Coordinate
        return ForecastingWorkflowConfig(
            model_id=f"gridfc_{self.kind}", model=self.kind, sample_interval=timedelta(hours=1),
            mlflow_storage=None,
            location=LocationConfig(name="ES-peninsular", coordinate=Coordinate(latitude=40.42, longitude=-3.70),
                                    country_code="ES"))

    def fit(self, ds, train_end):
        from openstef_core.datasets import TimeSeriesDataset
        from openstef_models.presets import create_forecasting_workflow
        _patch_openstef()
        df = self._frame(ds)
        tr = df[(ds.date <= train_end).values]
        if self.train_from is not None:
            tr = tr[tr.index >= pd.Timestamp(self.train_from, tz="UTC")]
        self.wf = create_forecasting_workflow(self._config())
        self.wf.fit(TimeSeriesDataset(data=tr, sample_interval=timedelta(hours=1)))
        return self

    def predict(self, ds, days):
        from openstef_core.datasets import TimeSeriesDataset
        _patch_openstef()
        df = self._frame(ds)
        outs = []
        for d in days:
            em, cut = emission_time(d), demand_cutoff(d)
            t0 = pd.Timestamp(d).tz_localize(TZ).tz_convert("UTC")
            t1 = (pd.Timestamp(d) + pd.Timedelta(days=1)).tz_localize(TZ).tz_convert("UTC")
            win = df[(df.index >= t0 - pd.Timedelta(days=16)) & (df.index < t1)].copy()
            win.loc[win.index > cut, "load"] = np.nan          # nothing measured after the cut-off exists yet
            f = self.wf.predict(TimeSeriesDataset(data=win, sample_interval=timedelta(hours=1)),
                                forecast_start=em.to_pydatetime())
            p = f.data["quantile_P50"]
            outs.append(p[(p.index >= t0) & (p.index < t1)])
        return pd.concat(outs)


# ------------------------------------------------------------------ gradient boosting on gridfc features
_FEAT_CACHE: dict = {}


def features_for(ds, cfg):
    """build_features(ds, cfg), once per dataset object.  The entry remembers its dataset by weak reference: an id
    can be reused by a new dataset once the old one is freed (tests build many corrupted copies), and a frame of
    another dataset must never be served."""
    import weakref
    k = (id(ds), cfg)
    hit = _FEAT_CACHE.get(k)
    if hit is None or hit[0]() is not ds:
        hit = _FEAT_CACHE[k] = (weakref.ref(ds), build_features(ds, cfg))
    return hit[1]


class GBM(Model):
    def __init__(self, cfg: FeatureConfig = FeatureConfig(), params=None, train_start="2021-06-01",
                 lib="lgb", drop=(), weight_halflife_days=None, seeds=(0,), exclude=None):
        self.cfg, self.train_start, self.lib, self.drop = cfg, train_start, lib, tuple(drop)
        self.hl, self.seeds, self.exclude = weight_halflife_days, seeds, exclude
        self.params = dict(objective="l1", n_estimators=1500, learning_rate=0.03, num_leaves=48,
                           min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.6,
                           reg_lambda=1.0, verbose=-1, n_jobs=N_JOBS)
        if params:
            self.params.update(params)

    def _data(self, ds):
        X = features_for(ds, self.cfg)
        self.cols = [c for c in feature_cols(X) if c not in self.drop]
        return X

    def fit(self, ds, train_end):
        X = self._data(ds)
        m = ((X["date"] <= train_end) & X["valid"] & (X.index >= pd.Timestamp(self.train_start, tz="UTC"))
             & X["ref"].notna())
        if self.exclude:   # e.g. the COVID lockdown
            d = pd.to_datetime(X["date"])
            m &= ~((d >= self.exclude[0]) & (d <= self.exclude[1]))
        tr = X[m.values]
        y = tr["y"] / tr["ref"]
        w = None
        if self.hl:
            age = (pd.Timestamp(train_end) - pd.to_datetime(tr["date"])).dt.days.values
            w = 0.5 ** (age / self.hl)
        self.models = []
        for s in self.seeds:
            if self.lib == "lgb":
                import lightgbm as lgb
                # force_col_wise: skips LightGBM's row-/col-wise timing probe; the trees are the same
                self.models.append(lgb.LGBMRegressor(**{"force_col_wise": True, **self.params}, random_state=s)
                                   .fit(tr[self.cols], y, sample_weight=w))
            else:
                import xgboost as xgb
                xp = {k: v for k, v in self.params.items() if k not in ("num_leaves", "min_child_samples", "subsample_freq", "verbose")}
                self.models.append(xgb.XGBRegressor(**xp, random_state=s).fit(tr[self.cols], y, sample_weight=w))
        return self

    def predict(self, ds, days):
        X = self._data(ds)
        Z = X[X["date"].isin(days).values]
        p = np.mean([m.predict(Z[self.cols]) for m in self.models], axis=0)
        return pd.Series(p * Z["ref"].values, index=Z.index)


# ------------------------------------------------------------------ combiners on cached walk-forward forecasts
class Ensemble(Model):
    """Weighted mean of other registry models' walk-forward forecasts."""

    def __init__(self, members, weights=None):
        self.members = list(members)
        self.weights = np.ones(len(members)) / len(members) if weights is None else np.asarray(weights, float)

    def predict_month(self, ds, month, allow_test):
        from .eval import month_preds
        ps = pd.concat([month_preds(n, month, ds, allow_test) for n in self.members], axis=1)
        return pd.Series(ps.values @ self.weights, index=ps.index)


class ResidualStage(Model):
    """Bias correction learned from the base model's own past walk-forward errors.

    For target day D the features are relative errors of forecasts that were issued earlier and whose target
    hours were already measured at issue time (hour-start <= D-1 08:00 local): same hour on D-2/D-7, day means
    of D-2..D-8, and the morning of D-1.  Trained only on rows dated <= first day of the month - 2 days."""

    def __init__(self, base, start="2022-07", params=None, min_train_days=150):
        self.base, self.start, self.min_train_days = base, pd.Period(start, "M"), min_train_days
        self.params = dict(objective="l2", n_estimators=400, learning_rate=0.02, num_leaves=15, min_child_samples=60,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1,
                           n_jobs=6, random_state=0)   # 6 as before (not col-wise forced: kept as it was)
        if params:
            self.params.update(params)

    def frame(self, ds, p):
        from .calendar import holiday_table
        from .features import MORNING_LAST_HOUR, _day_map, lag_local
        idx = ds.index
        P = p.reindex(idx)
        rr = (ds.y / P - 1.0).clip(-0.3, 0.3)             # relative error; ds.y is causally cleaned demand
        tl = idx.tz_convert(TZ)
        D = pd.to_datetime(ds.date.values)
        F = {"hour": tl.hour.values, "dow": tl.dayofweek.values}
        for k in (1, 2, 3, 7):
            F[f"rr_d{k}"] = lag_local(rr, k, ds).values
        rd = rr.groupby(D).mean()
        for k in (2, 3, 7):
            F[f"rrday_m{k}"] = _day_map(rd, ds.date, k)
        F["rrday_wk"] = pd.concat([pd.Series(_day_map(rd, ds.date, k)) for k in range(2, 9)], axis=1).mean(axis=1).values
        lh = tl.hour.values
        mm = lh <= MORNING_LAST_HOUR
        mor = rr[mm].groupby(D[mm]).mean()
        F["rr_morning"] = mor.reindex(D - pd.Timedelta(days=1)).values
        last3 = rr[(lh >= MORNING_LAST_HOUR - 2) & mm]
        F["rr_morning_last3"] = last3.groupby(D[(lh >= MORNING_LAST_HOUR - 2) & mm]).mean().reindex(D - pd.Timedelta(days=1)).values
        ht = holiday_table(str((D.min() - pd.Timedelta(days=5)).date()), str((D.max() + pd.Timedelta(days=5)).date()))
        F["hol_frac"] = ht["hol_frac"].reindex(D).values
        F["hol_frac_m1"] = ht["hol_frac"].reindex(D - pd.Timedelta(days=1)).values
        F["hol_frac_m2"] = ht["hol_frac"].reindex(D - pd.Timedelta(days=2)).values
        Z = pd.DataFrame(F, index=idx)
        self.cols = list(Z.columns)
        Z["p"], Z["t"] = P.values, (ds.y_raw / P - 1.0).values
        Z["valid"], Z["date"] = ds.valid.values, ds.date.values
        return Z[P.notna().values]

    def predict_month(self, ds, month, allow_test):
        import lightgbm as lgb
        from .eval import REFIT_LAG_DAYS, month_preds
        p = pd.concat([month_preds(self.base, m, ds, allow_test) for m in pd.period_range(self.start, month, freq="M")])
        Z = self.frame(ds, p)
        first = month.start_time.date()
        tr = Z[(Z["date"] <= first - pd.Timedelta(days=REFIT_LAG_DAYS).to_pytimedelta()) & Z["valid"] & Z["rr_d2"].notna()]
        te = Z[(Z["date"] >= first) & (Z["date"] <= month.end_time.date())]
        if tr["date"].nunique() < self.min_train_days:
            return te["p"]
        mdl = lgb.LGBMRegressor(**self.params).fit(tr[self.cols], tr["t"].clip(-0.3, 0.3))
        return te["p"] * (1.0 + mdl.predict(te[self.cols]))


class OnlineAdapter(Model):
    """Daily-updated level correction of a base model, learned from the base's own recent walk-forward errors.

    For target day D and each local hour: recency-weighted mean of the base's relative error over the dates
    D-window..D-2 (all measured before the issue time of D; the base forecasts of those dates were themselves
    issued before the dates).  Reacts within days to a level change that the monthly refitted base only learns
    slowly."""

    def __init__(self, base, cfg, window=42, halflife=14, clip=0.2):
        self.base, self.cfg, self.window, self.hl, self.clip = base, cfg, window, halflife, clip

    def predict_month(self, ds, month, allow_test):
        from .eval import month_preds
        back = -(-(self.window + 3) // 28)
        p = pd.concat([month_preds(self.base, m, ds, allow_test) for m in pd.period_range(month - back, month, freq="M")])
        X = features_for(ds, self.cfg).reindex(p.index)
        y = ds.y_raw.where(ds.valid).reindex(p.index)
        rr = (y / p - 1.0).clip(-0.3, 0.3).values
        hour, day = X["hour"].values, pd.to_datetime(X["date"].values)
        out = p.values.copy()
        for d in pd.date_range(month.start_time, month.end_time.normalize(), freq="D"):
            age = np.asarray((d - day).days)
            hist = (age >= 2) & (age <= self.window) & np.isfinite(rr)
            w = 0.5 ** (age / self.hl)
            for h in np.unique(hour[day == d]):
                tr, te = hist & (hour == h), (day == d) & (hour == h)
                if tr.sum() >= 7:
                    out[te] = p.values[te] * (1.0 + np.clip(np.average(rr[tr], weights=w[tr]), -self.clip, self.clip))
        keep = np.asarray((day >= month.start_time) & (day <= month.end_time))
        return pd.Series(out[keep], index=p.index[keep])


register("ree_prevista", ReePrevista)
register("naive_week", NaiveWeek)
# OpenSTEF default-hyperparameter variants (the baseline is chosen among these on validation only)
_FULL = tuple(OPENSTEF_WX)
register("openstef_xgboost", lambda: OpenSTEF("xgboost"))                                   # load + Madrid temperature, 2021-04..
register("openstef_xgboost_fullwx", lambda: OpenSTEF("xgboost", _FULL, train_from="2024-02-01"))  # all 5 weather inputs, 2024-02..
register("openstef_xgboost_fullwx_long", lambda: OpenSTEF("xgboost", _FULL))                # all 5, NaN before 2024
# 5 weather inputs + 2019 history is refused by OpenSTEF's own default CompletenessChecker (0.44 < 0.5), so the
# longer-history variant can only carry temperature (JMA before 2021-04):
register("openstef_xgboost_2019", lambda: OpenSTEF("xgboost", train_from="2019-01-01"))
register("openstef_xgboost_2016", lambda: OpenSTEF("xgboost", train_from="2016-01-01"))   # + 2016-2018 legacy history
register("openstef_gblinear", lambda: OpenSTEF("gblinear"))
register("openstef_lgbm", lambda: OpenSTEF("lgbm"))
register("openstef_xgboost_noweather", lambda: OpenSTEF("xgboost", ()))

from . import zoo  # noqa: E402,F401  (registers the experiment models)
