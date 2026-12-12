"""`uv run python -m gridfc.report`: results.png (nested backtest) and ablation.png from the files that
`gridfc.eval --protocol nested` and `gridfc.ablate` leave in data/nested/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .stats import breakdowns

ROOT = Path(__file__).resolve().parent.parent
NESTED = ROOT / "data" / "nested"
# one colour per model, the same in every figure (validated: colour-blind separation and contrast on white)
COLOR = {"gridfc": "#2a78d2", "openstef": "#e8730c", "gridfc_old": "#1a9e77", "ree_prevista": "#8a5cd6"}
LABEL = {"gridfc": "gridfc (anidado)", "openstef": "OpenSTEF por defecto", "gridfc_old": "gridfc anterior",
         "ree_prevista": "REE Prevista (horas vista)"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.set_axisbelow(True)


def backtest():
    df = pd.read_parquet(NESTED / "frame.parquet").dropna()
    b = breakdowns(df.drop(columns="y").sub(df["y"], axis=0).abs())
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[2.2, 1]))
    mon = b["month"]
    x = pd.to_datetime(mon.index)
    for c in ("openstef", "gridfc_old", "ree_prevista", "gridfc"):
        a1.plot(x, mon[c], color=COLOR[c], lw=2, label=f"{LABEL[c]}: {df[c].sub(df['y']).abs().mean():.0f} MW")
    a1.axhline(240, color=INK, lw=1, ls=(0, (4, 3)))
    a1.annotate("meta 240 MW", (x[0], 240), xytext=(0, 4), textcoords="offset points", fontsize=9, color=INK)
    a1.axvline(pd.Timestamp("2025-12-11"), color=MUTED, lw=1, ls=":")
    a1.annotate("REE incluye el autoconsumo\nen la demanda (2025-12-11)", (pd.Timestamp("2025-12-11"), mon.values.max()),
                xytext=(-6, -4), textcoords="offset points", ha="right", va="top", fontsize=8.5, color=MUTED)
    a1.set_ylim(0, None); a1.set_ylabel("MAE (MW)", color=MUTED, fontsize=9)
    _style(a1, "MAE mensual, previsión D+1 emitida D-1 10:00 (backtest anidado)")
    a1.legend(frameon=False, fontsize=9, ncol=2, loc="upper left", bbox_to_anchor=(0, -0.08))
    hr = b["hour"]
    for c in ("openstef", "gridfc_old", "ree_prevista", "gridfc"):
        a2.plot(hr.index, hr[c], color=COLOR[c], lw=2)
    a2.axhline(240, color=INK, lw=1, ls=(0, (4, 3)))
    a2.set_ylim(0, None); a2.set_xticks(range(0, 24, 4)); a2.set_xlabel("hora local", color=MUTED, fontsize=9)
    _style(a2, "MAE por hora del día")
    fig.tight_layout(); fig.savefig(ROOT / "results.png", dpi=130); plt.close(fig)


def ablation():
    t = pd.read_csv(NESTED / "ablation.csv")
    t = t.sort_values("delta_mw")
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(t) + 1.4))
    bars = ax.barh(t["label"], t["delta_mw"], color=COLOR["gridfc"], height=0.6)
    ax.axvline(0, color=INK, lw=1)
    for r, v, lo, hi in zip(bars, t["delta_mw"], t["lo"], t["hi"]):
        ax.plot([lo, hi], [r.get_y() + r.get_height() / 2] * 2, color=INK, lw=1.2)
        ax.annotate(f"{v:+.1f}", (max(hi, v), r.get_y() + r.get_height() / 2), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK)
    _style(ax, "Ablación: cambio del MAE anidado al quitar cada pieza (MW; positivo = la pieza ayuda)")
    ax.grid(axis="x", color=GRID, lw=0.8); ax.grid(axis="y", visible=False)
    ax.set_xlabel("ΔMAE (MW), con IC 95 % por bootstrap de bloques semanales", color=MUTED, fontsize=9)
    ax.margins(x=0.12)
    fig.tight_layout(); fig.savefig(ROOT / "ablation.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    backtest()
    if (NESTED / "ablation.csv").exists():
        ablation()
    print("wrote results.png" + (", ablation.png" if (NESTED / "ablation.csv").exists() else ""))
