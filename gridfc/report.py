"""`uv run python -m gridfc.report` -> results.png + monthly table from CACHED forecasts (computes nothing new)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .dataset import TEST_START, load_dataset
from .eval import SPLITS, monthly, score, split_preds

ROOT = Path(__file__).resolve().parent.parent
BASE, BEST = "openstef_xgboost_2016", "best"
SERIES = [(BEST, "gridfc (ridge + GBM)", "#257de0"), (BASE, "OpenSTEF por defecto", "#f47230"),
          ("ree_prevista", "REE Prevista (referencia, horizonte de horas)", "#00b894")]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def main():
    ds = load_dataset()
    mon, rows = {}, []
    for name, _, _ in SERIES:
        parts = []
        for split in ("val", "test"):
            p = split_preds(name, split, ds, allow_test=True)   # cache only: the final run already produced them
            parts.append(monthly(ds, p, *SPLITS[split])["mae"])
            rows.append(dict(model=name, split=split, **score(ds, p, *SPLITS[split])))
        mon[name] = pd.concat(parts)
    mon = pd.DataFrame(mon)
    mon.index = pd.PeriodIndex(mon.index, freq="M").to_timestamp()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID, "text.color": INK,
                         "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)
    for name, label, color in SERIES:
        ax.plot(mon.index, mon[name], color=color, lw=2, marker="o", ms=4, label=label)
        ax.annotate(f"{mon[name].iloc[-1]:.0f}", (mon.index[-1], mon[name].iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=9)
    cut = pd.Timestamp(TEST_START) - pd.Timedelta(days=15)
    ax.axvline(cut, color=MUTED, lw=1, ls=(0, (3, 3)))
    top = mon.max().max() * 1.12
    ax.text(cut - pd.Timedelta(days=6), top * 0.97, "validación", ha="right", va="top", color=MUTED, fontsize=9)
    ax.text(cut + pd.Timedelta(days=6), top * 0.97, "test (una sola ejecución)", ha="left", va="top", color=MUTED, fontsize=9)
    ax.set_ylim(0, top)
    ax.set_ylabel("MAE mensual (MW)")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
    t = {r["model"]: r for r in rows if r["split"] == "test"}
    red = (1 - t[BEST]["mae"] / t[BASE]["mae"]) * 100
    ax.set_title(f"Previsión D+1 de la demanda peninsular (emitida D-1 10:00): MAE de test {t[BEST]['mae']:.0f} MW "
                 f"frente a {t[BASE]['mae']:.0f} MW de OpenSTEF ({-red:+.1f} %)", loc="left", fontsize=11, color=INK, pad=12)
    fig.tight_layout()
    fig.savefig(ROOT / "results.png")
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(mon.round(0).to_string())


if __name__ == "__main__":
    main()
