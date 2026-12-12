"""`uv run python -m gridfc.ablate`: does every piece earn its place in the nested backtest?

  * features / data sources: the per-hour ridge without one block, against the full ridge (walk-forward,
    same months);
  * models: the nested blend without one candidate, against the nested blend of the whole pool.
Writes data/nested/ablation.csv (delta MAE in MW, positive = the piece helps, with a weekly block-bootstrap CI)."""
from __future__ import annotations

import sys

import pandas as pd

from . import nested
from .dataset import load_dataset
from .stats import weekly_block_bootstrap
from .zoo import ABLATIONS, ABLATION_REF, POOL


def _row(kind, label, ref_ae, var_ae):
    ae = pd.DataFrame({"ref": ref_ae, "var": var_ae}).dropna()
    b = weekly_block_bootstrap(ae)["var"]
    return dict(kind=kind, label=label, mae_without=b["mae"], mae_with=float(ae["ref"].mean()),
                delta_mw=-b["diff_vs_first"], lo=-b["diff_hi"], hi=-b["diff_lo"])


def main(start="2021-04", end="2026-11"):
    ds = load_dataset()
    months = pd.period_range(start, end, freq="M")
    y = ds.y_raw.where(ds.valid)
    rows = []
    names = [ABLATION_REF, *ABLATIONS]
    nested.ensure_preds(names, months)
    C = nested.candidate_frame(names, months, ds)
    ae = C.sub(y.reindex(C.index), axis=0).abs()
    for n, label in ABLATIONS.items():
        rows.append(_row("feature", label, ae[ABLATION_REF], ae[n]))
    full, _, _ = nested.nested_blend(POOL, start, end, ds, verbose=False)
    full_ae = (full - y.reindex(full.index)).abs()
    for c in POOL:
        p, _, _ = nested.nested_blend([k for k in POOL if k != c], start, end, ds, verbose=False)
        rows.append(_row("model", f"modelo: {c}", full_ae, (p - y.reindex(p.index)).abs()))
    t = pd.DataFrame(rows)
    nested.OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(nested.OUT / "ablation.csv", index=False)
    print(t.round(1).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
