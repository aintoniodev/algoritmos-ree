"""Day-ahead stack of PREREG-6: nested blend of [trend-term ridge bag, F1 MLP, gbm_reg, Kalman ridge], then the
anchor post and the special-day posts (gridfc.posts) on the first three members, as in PREREG-5; the bag and the
Kalman ridge read the seven calendar columns of gridfc.k2.  The PREREG-5 stack is still computed, as a reference.

    uv run python -m gridfc.stack backtest [--to 2026-11] [--research DIR]   rebuild 2019..--to from data/, score it

Members (each a gridfc.eval month forecast, cached in data/preds/<name>/<M>.parquet):
  r3_ridge   mean of three regime ridges (gridfc.regridge) on the trend rebase term of slope 0.08/yr: half-life
             1460 d / ridge alpha 2 / without the 2020 lockdown; each through gridfc.adapt2.a2post on its own
             walk-forward history from 2019-11.
  f1_mlp     production whole-day MLP (day_mlp) for days < 2024-01; from 2024-01 the same model fitted on obs-filled,
             F1-rebased data; through a2post on its history from 2019-04.
  gbm_reg    production LightGBM, unchanged.
  r3_kalman  Kalman-filtered ridge on the design of the bag, updated daily with targets <= D-2 (gridfc.kalman); raw,
             no a2post.  Added by PREREG-5.
  k2_ridge, k2_kalman   r3_ridge and r3_kalman with the columns of gridfc.k2 appended to their design (PREREG-6); the
             issued forecast reads these two, the PREREG-5 reference the two above.
  f1_ridge   regime ridge on the F1 rebase term (float64), a2post; member of the F1 blend (persisted, not issued).
Days < 2024-01-01 come from the unfilled designs, later days from the obs-filled ones (gridfc.regime.splice).

Blend history (`history_blend`): the scored run 2021-04..M, preceded by a separate run 2020-04..2021-03 whose only
use is post-correction history.  The posts of day D read targets of days <= D-2 only.
"""
from __future__ import annotations

import argparse
import time
import weakref
from pathlib import Path

import numpy as np
import pandas as pd

from .models import Ensemble, Model, features_for, register  # first: gridfc.models imports the zoo, which imports us
from .daily import DayModel
from . import kalman, regime  # noqa: F401  (gridfc.kalman registers r3_kalman)

SLOPE = 0.08
BAG = {"hl1460": dict(alpha=3.0, hl=1460.0, nocovid=False), "alpha2": dict(alpha=2.0, hl=730.0, nocovid=False),
       "nocovid": dict(alpha=3.0, hl=730.0, nocovid=True)}
POOL = ["k2_ridge", "f1_mlp", "gbm_reg", "k2_kalman"]     # issued forecast (then posts), PREREG-6
POST_MEMBERS = ["k2_ridge", "f1_mlp", "gbm_reg"]          # members the posts read (anchor mean, special shifts)
P5_POOL = ["r3_ridge", "f1_mlp", "gbm_reg", "r3_kalman"]  # the PREREG-5 blend, kept as a live reference series
P4_POOL = ["r3_ridge", "f1_mlp", "gbm_reg"]               # the PREREG-4 blend; the posts of both read these members
F1_POOL = ["f1_ridge", "f1_mlp", "gbm_reg"]
HIST_START, SCORE_START = "2020-04", "2021-04"
RIDGE_START, MLP_START = "2019-11", "2019-04"
CUT_MONTH = pd.Period("2024-01", "M")
# fitted in the parent process (they share one design per dataset); never sent to gridfc.eval.prefit_live workers
INPROCESS = {"f1_ridge_pre", "f1_ridge_post",
             *(f"{b}_{v}_{s}" for b in ("r3_ridge", "k2_ridge") for v in BAG for s in ("pre", "post"))}


def _r2():
    from .zoo import R2
    return R2


def meta_frame(ds) -> pd.DataFrame:
    return features_for(ds, _r2())[["hour", "dow", "date"]]


# ------------------------------------------------------------------ F1 MLP from 2024
_REBASED: dict = {}


def f1_rebased(ds):
    """(obs-filled + F1-rebased copy of ds, rebase term), once per dataset object."""
    for k in [k for k, v in _REBASED.items() if v[0]() is None]:
        del _REBASED[k]
    hit = _REBASED.get(id(ds))
    if hit is None or hit[0]() is not ds:
        filled = regime.filled_for(ds)
        term = regime.sc_term(features_for(filled, _r2()))
        hit = _REBASED[id(ds)] = (weakref.ref(ds), regime.rebased(filled, term), term)
    return hit[1], hit[2]


class RebasedDay(DayModel):
    """day_mlp fitted on obs-filled, F1-rebased data; forecasts mapped back to the old definition (term 0 from
    2025-12-11 on)."""

    def fit(self, ds, train_end):
        return super().fit(f1_rebased(ds)[0], train_end)

    def predict(self, ds, days):
        d2, term = f1_rebased(ds)
        p = super().predict(d2, days)
        return p - term.reindex(p.index).fillna(0.0)


# ------------------------------------------------------------------ a2post members
class A2Post(Model):
    """a2post on the spliced walk-forward history of `pre` (months < 2024-01) and `post` (months >= 2024-01) from
    `start`; the month asked for is cut out of the corrected history."""

    def __init__(self, pre, post, start):
        self.pre, self.post, self.start = pre, post, pd.Period(start, "M")
        self.members = [pre, post]

    def base_for(self, month):
        m = pd.Period(month, "M")
        return [] if m < self.start else [self.pre if m < CUT_MONTH else self.post]

    def history(self, ds, month, allow_test):
        from .eval import month_preds
        return pd.concat([month_preds(self.pre if m < CUT_MONTH else self.post, m, ds, allow_test)
                          for m in pd.period_range(self.start, month, freq="M")]).sort_index()

    def corrected(self, ds, month, allow_test):
        from .adapt2 import a2post
        return a2post(self.history(ds, month, allow_test), ds, meta_frame(ds))

    def predict_month(self, ds, month, allow_test):
        if month < self.start:
            return pd.Series(dtype=float)
        out = self.corrected(ds, month, allow_test)
        loc = out.index.tz_convert(regime.TZ)
        return out[(loc.year == month.year) & (loc.month == month.month)]


def fill_cache(name, end, ds, allow_test=True, verbose=True):
    """Backtest: write the cached month files of an A2Post member for every month up to `end` from ONE a2post
    run on the history to `end` (a day's correction never reads later days, so each month equals what
    predict_month computes on the history up to that month; see `check_causal`)."""
    from .eval import PRED
    from .models import REGISTRY
    mdl = REGISTRY[name]()
    months = pd.period_range(mdl.start, end, freq="M")
    todo = [m for m in months if not (PRED / name / f"{m}.parquet").exists()]
    if not todo:
        return
    t = time.time()
    out = mdl.corrected(ds, pd.Period(end, "M"), allow_test)
    loc = out.index.tz_convert(regime.TZ)
    lab = pd.PeriodIndex(loc.strftime("%Y-%m"), freq="M")
    for m in todo:
        f = PRED / name / f"{m}.parquet"
        f.parent.mkdir(parents=True, exist_ok=True)
        out[lab == m].rename("p").to_frame().to_parquet(f)
    if verbose:
        print(f"  [{name}] a2post {months[0]}..{end} in {time.time() - t:.0f}s", flush=True)


def _ridge(slope, filled, **kw):
    from .regridge import RegimeRidge          # imported on use: gridfc.zoo imports this module half-way through
    return RegimeRidge(slope, filled, **kw)


def _f1_day():
    from .zoo import R1
    return RebasedDay(R1, alpha=1.0)


def _register():
    register("f1_ridge_pre", lambda: _ridge(None, False))
    register("f1_ridge_post", lambda: _ridge(None, True))
    register("f1_ridge", lambda: A2Post("f1_ridge_pre", "f1_ridge_post", RIDGE_START))
    for b, k2 in (("r3_ridge", False), ("k2_ridge", True)):
        for v, kw in BAG.items():
            register(f"{b}_{v}_pre", lambda kw=kw, k2=k2: _ridge(SLOPE, False, dtype="float32", k2=k2, **kw))
            register(f"{b}_{v}_post", lambda kw=kw, k2=k2: _ridge(SLOPE, True, dtype="float32", k2=k2, **kw))
            register(f"{b}_{v}", lambda b=b, v=v: A2Post(f"{b}_{v}_pre", f"{b}_{v}_post", RIDGE_START))
        register(b, lambda b=b: Ensemble([f"{b}_{v}" for v in BAG]))
    register("f1_mlp_post", _f1_day)
    register("f1_mlp", lambda: A2Post("day_mlp", "f1_mlp_post", MLP_START))


if __name__ != "__main__":      # `python -m gridfc.stack` runs main() of the imported module (registered once)
    _register()


# ------------------------------------------------------------------ blend + posts
def history_blend(pool, end, ds, verbose=False):
    """(blend 2020-04..end, weights, window): the scored nested run 2021-04..end after a separate run
    2020-04..2021-03 (post-correction history only)."""
    from .nested import nested_blend
    h, _, _ = nested_blend(pool, HIST_START, str(pd.Period(SCORE_START, "M") - 1), ds, verbose=verbose)
    p, W, L = nested_blend(pool, SCORE_START, end, ds, verbose=verbose)
    return pd.concat([h, p]).sort_index(), W, L


def members_frame(pool, end, ds) -> pd.DataFrame:
    from .nested import candidate_frame
    return candidate_frame(pool, pd.period_range(MLP_START, end, freq="M"), ds)


def issued(p: pd.Series, C: pd.DataFrame, ds, train=None, members=None) -> pd.Series:
    """The issued forecast from the blend history p and its members C (anchor, then special posts).  The posts read
    the `members` columns of C only: POST_MEMBERS, or P4_POOL for the PREREG-4 and PREREG-5 references (the Kalman
    ridge is a blend member, not a post member)."""
    from .posts import final_posts
    return final_posts(p, C[members or POST_MEMBERS], ds.y_raw.where(ds.valid), train)


G4_REGS = ("sw", "hdd", "cdd")
G4_START = "2019-03-01"


def g4(rv: pd.Series, ds, start=G4_START) -> pd.Series:
    """Second day-ahead base read by the round-3 intraday model (gridfc_intraday.r3, features g4_d*): the regression
    adapter of gridfc.adapt2 (radiation, HDD and CDD only, unfilled weather) on the ridge_v2 walk-forward history
    `rv`, for the days from `start` on (earlier days are rv unchanged).  A day reads rv and the demand of days
    <= D-2 and its own 48 h-lead weather, so the value of a day does not depend on where the history ends."""
    from .adapt2 import reg_adapter
    meta = meta_frame(ds).assign(y=ds.y_raw.where(ds.valid))
    return reg_adapter(rv.sort_index(), meta, ds, start, regs=G4_REGS)


def visible(idx) -> np.ndarray:
    """Weeks the research saw (ISO week % 4 != 0)."""
    return pd.DatetimeIndex(idx).isocalendar().week.values % 4 != 0


# ------------------------------------------------------------------ backtest
def ensure_base(end, ds, verbose=True):
    """Compute the missing base month files one at a time in this process (one design per dataset), then the a2post
    members built on them."""
    from .eval import PRED, month_preds
    ridges = ["f1_ridge", *(f"{b}_{v}" for b in ("r3_ridge", "k2_ridge") for v in BAG)]
    need = [("gbm_reg", MLP_START, end), ("day_mlp", MLP_START, "2023-12"), ("f1_mlp_post", "2024-01", end)]
    need += [(f"{b}_pre", RIDGE_START, "2023-12") for b in ridges]
    need += [(f"{b}_post", "2024-01", end) for b in ridges]
    need += [("ridge_v2", "2020-02", end), ("adapt_v2", "2020-04", end)]      # production blend, burn-in from 2020-04
    for n, a, b in need:
        todo = [m for m in pd.period_range(a, b, freq="M") if not (PRED / n / f"{m}.parquet").exists()]
        t = time.time()
        for m in todo[::-1]:
            month_preds(n, m, ds, allow_test=True)
        if verbose and todo:
            print(f"  [{n}] {len(todo)} months in {time.time() - t:.0f}s", flush=True)
    for n in [*ridges, "f1_mlp"]:
        fill_cache(n, end, ds, verbose=verbose)


def check_causal(name, month, ds) -> float:
    """max |cached month (from the long a2post run) - predict_month on the history up to that month|."""
    from .eval import month_preds
    from .models import REGISTRY
    a = month_preds(name, pd.Period(month, "M"), ds, allow_test=True)
    b = REGISTRY[name]().predict_month(ds, pd.Period(month, "M"), True)
    return float((a - b.reindex(a.index)).abs().max())


def _mae(s, y, a, b):
    d = pd.to_datetime(pd.DatetimeIndex(y.index).tz_convert(regime.TZ).date)
    m = (d >= pd.Period(a, "M").start_time) & (d <= pd.Period(b, "M").end_time) & visible(y.index)
    return float((s[m] - y[m]).abs().mean()), int(m.sum())


def _frame_blend(C, ds, end):
    """history_blend on a frame of member forecasts (gridfc.nested.blend_frame)."""
    from .nested import blend_frame
    y, d = ds.y_raw.where(ds.valid).reindex(C.index), ds.date.reindex(C.index)
    h, _, _ = blend_frame(C, y, d, HIST_START, str(pd.Period(SCORE_START, "M") - 1))
    p, W, _ = blend_frame(C, y, d, SCORE_START, end)
    return pd.concat([h, p]).sort_index(), W


def backtest(end="2026-11", research=None):
    from .dataset import load_dataset
    from .zoo import POOL as OLD_POOL
    t0 = time.time()
    ds = load_dataset()
    ensure_base(end, ds)
    print(f"members ready ({time.time() - t0:.0f}s)", flush=True)
    for n, m in (("f1_ridge", "2024-03"), ("r3_ridge_alpha2", "2021-06"), ("k2_ridge_alpha2", "2021-06"), ("f1_mlp", "2025-12")):
        print(f"  causality {n} {m}: long run vs history cut at the month, max |diff| {check_causal(n, m, ds):.2e} MW",
              flush=True)
    mem = members_frame(sorted(set(POOL + P5_POOL + F1_POOL)), end, ds)
    p_k2, W, _ = history_blend(POOL, end, ds)
    p_p5, _, _ = history_blend(P5_POOL, end, ds)
    p_f1, _, _ = history_blend(F1_POOL, end, ds)
    from .nested import nested_blend
    p_old, _, _ = nested_blend(OLD_POOL, SCORE_START, end, ds, verbose=False)     # as gridfc.eval --protocol nested
    final = issued(p_k2, mem, ds)
    final_rs = issued(p_k2, mem, ds, train=visible(p_k2.index))     # research rule: hidden weeks never history
    p5 = issued(p_p5, mem, ds, members=P4_POOL)
    p5_rs = issued(p_p5, mem, ds, train=visible(p_p5.index), members=P4_POOL)
    print(f"mean blend weights {SCORE_START}..{end}: {W.mean().round(3).to_dict()}", flush=True)
    S = {"final (posts on all weeks)": final, "final (research post rule)": final_rs, "blend before posts": p_k2,
         "PREREG-5 final (posts on all weeks)": p5, "PREREG-5 final (research rule)": p5_rs, "F1 blend": p_f1,
         "production blend (zoo.POOL)": p_old}
    lines = []
    if research:
        R = _research(Path(research))
        S.update({f"research {k}": R[k] for k in ("K2", "C1", "F1 blend") if k in R})
        pairs = [("k2_kalman", "K2 kalman member"), ("k2_ridge", "K2 ridge bag"), ("r3_kalman", "kalman member"),
                 ("r3_ridge", "ridge bag"), ("f1_ridge", "F1 ridge"), ("f1_mlp", "F1 MLP"), ("gbm_reg", "gbm_reg")]
        for k, r in pairs:
            if r in R:
                lines.append((f"member {k}", f"research {r}", mem[k], R[r]))
        if {"F1 MLP", "gbm_reg"} <= set(R):
            # the ridges and the Kalman member of this code, blended with the research MLP and GBM: the production
            # cache holds a different GBM (PREREG-4), which PREREG-6 does not touch
            Cr = mem.assign(f1_mlp=R["F1 MLP"].reindex(mem.index), gbm_reg=R["gbm_reg"].reindex(mem.index))
            for name, pool, posts in (("K2", POOL, POST_MEMBERS), ("C1", P5_POOL, P4_POOL)):
                q, _ = _frame_blend(Cr[pool], ds, end)
                k = f"{name} path, research MLP + GBM"
                S[k] = issued(q, Cr, ds, train=visible(q.index), members=posts)
                lines.append((k, f"research {name}", S[k], R.get(name)))
        lines += [("final (research post rule)", "research K2", final_rs, R.get("K2")),
                  ("final (posts on all weeks)", "research K2", final, R.get("K2")),
                  ("PREREG-5 final (research rule)", "research C1", p5_rs, R.get("C1")),
                  ("F1 blend", "research F1 blend", p_f1, R.get("F1 blend"))]
    idx = p_k2.index[p_k2.index >= pd.Timestamp(SCORE_START, tz=regime.TZ)]
    y = ds.y_raw.where(ds.valid).reindex(idx)
    common = y.notna() & pd.concat([s.reindex(idx) for s in S.values()], axis=1).notna().all(axis=1)
    y = y[common]
    print(f"\nMAE (MW) on visible weeks (ISO week % 4 != 0), the {len(y)} measured hours where every series exists")
    print(f"{'series':36s} {SCORE_START + '..' + end:>18s} {'2024-01..' + end:>18s}")
    for k, s in S.items():
        print(f"{k:36s} {_mae(s.reindex(y.index), y, SCORE_START, end)[0]:18.2f} {_mae(s.reindex(y.index), y, '2024-01', end)[0]:18.2f}")
    if lines:
        print(f"\n|difference| (MW) over every hour {SCORE_START}..{end} (hidden weeks included): mean / max")
        for a, b, s1, s2 in lines:
            if s2 is None:
                continue
            d = (s1.reindex(idx) - s2.reindex(idx)).abs().dropna()
            print(f"  {a:32s} vs {b:36s} {d.mean():9.3f} {d.max():10.3f}  ({len(d)} h)")
    print(f"\ntotal {time.time() - t0:.0f}s")
    return S


def _research(sw: Path) -> dict:
    """Series of the research checkout (read-only, never copied): the PREREG-6 final blend (K2) and its two refitted
    members, the PREREG-5 blend (C1) and its Kalman member, the PREREG-4 ridge bag, F1 members / blend."""
    out = {}
    k2 = sw / "r3_d_people" / "cache"
    f = {"K2": k2 / "r3_d_people_preds.parquet", "K2 kalman member": k2 / "kf_ret_day_mun.parquet",
         "K2 ridge bag": k2 / "bag_ret_day_mun.parquet",
         "C1": sw / "r3_kalman" / "cache" / "r3_kalman_preds.parquet",
         "kalman member": sw / "r3_kalman" / "cache" / "kf_K1_diff_bal_2019_2026.parquet",
         "ridge bag": sw / "r3_merge2" / "cache" / "final2_ridge_bag.parquet",
         "F1 blend": sw / "f1" / "cache" / "f1_blend.parquet"}
    for k, p in f.items():
        if p.exists():
            out[k] = pd.read_parquet(p)["p"].astype(float)
    m = sw / "mac_merge" / "cache" / "final_members.parquet"
    if m.exists():
        M = pd.read_parquet(m).astype(float)
        out.update({"F1 ridge": M["adapt_v2"], "F1 MLP": M["day_mlp"], "gbm_reg": M["gbm_reg"]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["backtest"])
    ap.add_argument("--to", default="2026-11", help="last month")
    ap.add_argument("--research", help="research swarm directory to compare with (read-only)")
    a = ap.parse_args()
    backtest(a.to, a.research)


if __name__ == "__main__":
    from gridfc.stack import main as _main

    _main()
