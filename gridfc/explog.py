"""`uv run python -m gridfc.explog <model> "<idea>" <keep|revert|baseline|reference>` appends a row to experiments.tsv
with the validation MAE/MAPE of an already-evaluated model (validation only; never touches test)."""
import sys
from pathlib import Path

from .eval import SPLITS, score, split_preds
from .dataset import load_dataset

TSV = Path(__file__).resolve().parent.parent / "experiments.tsv"


def main():
    name, idea, decision = sys.argv[1:4]
    ds = load_dataset()
    sc = score(ds, split_preds(name, "val", ds), *SPLITS["val"])
    rows = TSV.read_text().splitlines() if TSV.exists() else ["n\tmodel\tidea\tval_MAE_MW\tval_MAPE_pct\tdecision"]
    rows.append(f"{len(rows)}\t{name}\t{idea}\t{sc['mae']:.1f}\t{sc['mape']:.3f}\t{decision}")
    TSV.write_text("\n".join(rows) + "\n")
    print(rows[-1])


if __name__ == "__main__":
    main()
