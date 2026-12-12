"""Experiment models (each one is a row in experiments.tsv)."""
from .features import FeatureConfig as FC
from .models import GBM, Ensemble, ResidualStage, register

FULL = FC()
MIN = FC(holidays="none", temp="none", morning=False, day_levels=False, relative=False, wx_extra=False)

register("gbm_lags", lambda: GBM(MIN))                                                       # 1
register("gbm_rel", lambda: GBM(MIN.but(relative=True, day_levels=True)))                    # 2
register("gbm_hol_nat", lambda: GBM(MIN.but(relative=True, day_levels=True, holidays="national")))   # 3
register("gbm_hol_full", lambda: GBM(MIN.but(relative=True, day_levels=True, holidays="full")))      # 4
_H = MIN.but(relative=True, day_levels=True, holidays="full")
register("gbm_morning", lambda: GBM(_H.but(morning=True)))                                   # 5
_M = _H.but(morning=True)
_T = dict(temp_dyn=True, degree_days=False, city_temps=False, wx_extra=False)
register("gbm_temp_madrid", lambda: GBM(_M.but(temp="madrid", **_T)))                        # 6
register("gbm_temp_pop", lambda: GBM(_M.but(temp="gfs", **_T)))                              # 7
register("gbm_temp_blend", lambda: GBM(_M.but(temp="blend", **_T)))                          # 8
register("gbm_full", lambda: GBM(FULL))                                                      # 9

LL = FULL
register("gbm_locallag", lambda: GBM(LL))                                                    # 10 DST-aligned lags
register("gbm_l2", lambda: GBM(LL, params=dict(objective="l2")))                             # 11
register("gbm_recent", lambda: GBM(LL, weight_halflife_days=365))                            # 12
register("gbm_from2024", lambda: GBM(LL, train_start="2024-02-01"))                          # 13
register("gbm_slow", lambda: GBM(LL, params=dict(n_estimators=4000, learning_rate=0.015, num_leaves=31, min_child_samples=40)))  # 14

L2 = dict(objective="l2")
register("gbm_simday", lambda: GBM(LL.but(similar_day=True), params=L2))                     # 15 last Sunday/Saturday lags
register("gbm_yearly", lambda: GBM(LL.but(similar_day=True, yearly=True), params=L2))        # 16
S1 = LL.but(similar_day=True, yearly=True)
register("gbm_h2019", lambda: GBM(S1, params=L2, train_start="2019-02-01"))                  # 17 longer history
register("gbm_h2019_nocovid", lambda: GBM(S1, params=L2, train_start="2019-02-01", exclude=("2020-03-10", "2020-06-30")))  # 18

H19 = dict(train_start="2019-02-01")
register("gbm_h2019_slow", lambda: GBM(S1, params=dict(objective="l2", n_estimators=4000, learning_rate=0.015, num_leaves=31, min_child_samples=40), **H19))  # 19
register("gbm_h2019_l1", lambda: GBM(S1, **H19))                                             # 20
register("xgb_h2019", lambda: GBM(S1, lib="xgb", params=dict(objective="reg:squarederror", n_estimators=2000, learning_rate=0.03, max_depth=7, min_child_weight=10, subsample=0.8, colsample_bytree=0.6, tree_method="hist", n_jobs=6), **H19))  # 21
register("res_h2019", lambda: ResidualStage("gbm_h2019"))                                    # 22 bias correction from own past errors

register("gbm_obs", lambda: GBM(S1.but(obs_wx=True), params=L2, **H19))                      # 23 obs-like weather of lag days
register("gbm_gfsbase", lambda: GBM(S1.but(temp="gfs", obs_wx=True), params=L2, **H19))      # 24 GFS-only weather (consistent 2021+)
register("gbm_members", lambda: GBM(S1.but(temp="gfs", obs_wx=True, nwp_members=True), params=L2, **H19))  # 25

register("gbm_m9", lambda: GBM(S1.but(m9=True), params=L2, **H19))                           # 26 D-1 09:00-09:35 (5-min data)
register("gbm_blocks", lambda: GBM(S1.but(m9=True, blocks=True), params=L2, **H19))          # 27
register("gbm_trend", lambda: GBM(S1.but(m9=True, blocks=True, trend=True), params=L2, **H19))  # 28

from .linear import HourRidge  # noqa: E402
B1 = S1.but(m9=True, blocks=True)
register("ridge_hour", lambda: HourRidge(B1))                                                # 29 per-hour ridge (different learner)
register("ridge_hour_a30", lambda: HourRidge(B1, alpha=30.0))
register("ridge_hour_hl", lambda: HourRidge(B1, halflife_days=730))
register("ridge_a1", lambda: HourRidge(B1, alpha=1.0, halflife_days=730))
register("ridge_a03", lambda: HourRidge(B1, alpha=0.3, halflife_days=730))
register("ridge_hl365", lambda: HourRidge(B1, alpha=3.0, halflife_days=365))
register("ridge_hl1500", lambda: HourRidge(B1, alpha=3.0, halflife_days=1500))
register("ridge_a1_hl500", lambda: HourRidge(B1, alpha=1.0, halflife_days=500))
register("ridge_members", lambda: HourRidge(B1.but(obs_wx=True, nwp_members=True), alpha=3.0, halflife_days=730))
register("ridge_rich", lambda: HourRidge(B1, alpha=1.0, halflife_days=730, rich=1))          # hinges + weekday-specific lag weights
register("ridge_rich_a3", lambda: HourRidge(B1, alpha=3.0, halflife_days=730, rich=1))
register("ridge_rich2", lambda: HourRidge(B1, alpha=3.0, halflife_days=730, rich=2))
register("ridge_rich2_a10", lambda: HourRidge(B1, alpha=10.0, halflife_days=730, rich=2))

register("blend_rg", lambda: Ensemble(["ridge_rich2", "gbm_blocks", "gbm_members"], [0.7, 0.15, 0.15]))   # ridge + GBMs
register("res_blend", lambda: ResidualStage("blend_rg"))                                     # + bias correction stage
register("res_ridge", lambda: ResidualStage("ridge_rich2"))

from .linear import Hybrid  # noqa: E402
register("hybrid", lambda: Hybrid(B1))                                                       # ridge + GBM on cross-fitted ridge residuals
register("hybrid_wx", lambda: Hybrid(B1.but(obs_wx=True, nwp_members=True)))

H16 = dict(train_start="2016-02-01")   # + 2016-2018 from REE's legacy public feed (calibrated), JMA temperature
register("ridge_h16", lambda: HourRidge(B1, alpha=3.0, halflife_days=730, rich=2, **H16))
register("ridge_h16_hl1500", lambda: HourRidge(B1, alpha=3.0, halflife_days=1500, rich=2, **H16))
register("ridge_h16_nohl", lambda: HourRidge(B1, alpha=3.0, rich=2, **H16))
register("ridge_h19_hl1500", lambda: HourRidge(B1, alpha=3.0, halflife_days=1500, rich=2))
register("ridge_h16_r3", lambda: HourRidge(B1, alpha=3.0, halflife_days=730, rich=3, **H16))
register("ridge_h16_r3_a10", lambda: HourRidge(B1, alpha=10.0, halflife_days=730, rich=3, **H16))
register("ridge_h16_a10", lambda: HourRidge(B1, alpha=10.0, halflife_days=730, rich=2, **H16))
register("ridge_h16_wx", lambda: HourRidge(B1.but(obs_wx=True), alpha=3.0, halflife_days=730, rich=2, **H16))

# FINAL: 80 % per-hour ridge (2016+ history) + 10 % + 10 % LightGBM variants
register("best", lambda: Ensemble(["ridge_h16", "gbm_blocks", "gbm_members"], [0.8, 0.1, 0.1]))

# ---- second run: candidates that adapt to REE's 2025-12-11 change of definition (self-consumption inside "Real")
from .models import OnlineAdapter  # noqa: E402
R1 = B1.but(regime=True, obs_wx=True)
_RK = dict(alpha=3.0, rich=2, **H16)
register("ridge_reg", lambda: HourRidge(R1, halflife_days=730, **_RK))                         # explicit regime block
register("ridge_h16_hl365", lambda: HourRidge(B1, halflife_days=365, **_RK))                  # shorter memory
register("ridge_h16_hl180", lambda: HourRidge(B1, halflife_days=180, alpha=10.0, rich=2, **H16))
register("ridge_reg_hl365", lambda: HourRidge(R1, halflife_days=365, **_RK))
register("adapt_ridge", lambda: OnlineAdapter("ridge_h16", B1))                               # online residual correction
register("adapt_ridge_b", lambda: OnlineAdapter("ridge_h16", B1, cov=()))                     # level only (per hour)
register("adapt_reg", lambda: OnlineAdapter("ridge_reg", R1))

# Candidates of the nested protocol (gridfc.nested): the weights of every month are fitted on earlier months only.
POOL = ["best"]
