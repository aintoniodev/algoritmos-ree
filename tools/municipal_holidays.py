"""Rebuild the two calendar inputs of gridfc.k2 from the raw lists (PREREG-6.md).

    uv run python -m tools.municipal_holidays --provinces province_population.csv RAW.csv [RAW.csv ...]

RAW.csv: one row per (date, municipality) as parsed from the official lists, with the columns date, ine_code, ccaa,
population, level and source_url (the raw lists are not in this repository: every one is public, and its URL is kept
in the header of the output).  Only `level == local` rows with a known population of the seven regions below are used;
a repeated (date, ine_code) counts once, the first file wins.
Writes gridfc/municipal_holidays.csv (one row per date, one column per region: inhabitants of the municipalities with
a local holiday that day, 0 = none) and gridfc/provinces.csv (inhabitants and capital coordinates of the 47 peninsular
provinces).  Both are frozen by the preregistration: rewriting them starts a new count (tools/frozen.py).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "gridfc" / "municipal_holidays.csv"
PROVINCES = ROOT / "gridfc" / "provinces.csv"
REGIONS = {
    "Cataluna": "CT",
    "Pais Vasco": "PV",
    "Asturias": "AS",
    "Andalucia": "AN",
    "Madrid": "MD",
    "Galicia": "GA",
    "Aragon": "AR",
}
NOT_PENINSULAR = {"07", "35", "38", "51", "52"}


def load(files: list[Path]) -> pd.DataFrame:
    raw = pd.concat([pd.read_csv(f, parse_dates=["date"], dtype={"ine_code": str}) for f in files])
    raw = raw[(raw.level == "local") & raw.population.notna() & raw.ccaa.isin(list(REGIONS))]
    raw = raw.drop_duplicates(["date", "ine_code"])
    return raw.assign(region=raw.ccaa.map(REGIONS))


def table(raw: pd.DataFrame) -> pd.DataFrame:
    """date x region: inhabitants with a local holiday."""
    t = raw.pivot_table(index="date", columns="region", values="population", aggfunc="sum", fill_value=0)
    t = t.reindex(columns=list(REGIONS.values()), fill_value=0)
    if not (t == t.round()).all().all():
        raise ValueError("populations are not whole numbers")
    return t.astype("int64").sort_index()


def header(raw: pd.DataFrame) -> list[str]:
    """Official source of every region-year."""
    lines = [
        "# Inhabitants of the municipalities with a local holiday, per date and region (gridfc.k2, PREREG-6.md).",
        "# Rebuilt by `python -m tools.municipal_holidays`.  Population: INE padron (municipal register).",
        "# A region has a list for a year when its column holds any holiday of that year.",
        "# Official source of each region-year (municipalities read):",
    ]
    for (region, year), g in raw.groupby([raw.region, raw.date.dt.year]):
        sources = " ; ".join(sorted(set(g.source_url)))
        lines.append(f"# {region} {year} ({g.ine_code.nunique()}): {sources}")
    return lines


def provinces(path: Path) -> pd.DataFrame:
    p = pd.read_csv(path, dtype={"code": str})
    p["code"] = p.code.str.zfill(2)
    return p.loc[~p.code.isin(NOT_PENINSULAR), ["code", "population", "lat", "lon"]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", nargs="+", type=Path, help="raw lists, one row per date and municipality")
    ap.add_argument("--provinces", type=Path, help="province table (code, population, lat, lon)")
    a = ap.parse_args()
    raw = load(a.raw)
    t = table(raw)
    OUT.write_text("\n".join(header(raw)) + "\n" + t.to_csv(date_format="%Y-%m-%d"))
    print(f"wrote {OUT.relative_to(ROOT)}: {len(t)} dates, {t.index.min():%Y-%m-%d}..{t.index.max():%Y-%m-%d}")
    if a.provinces:
        p = provinces(a.provinces)
        head = "# Peninsular provinces: inhabitants (INE padron 2026) and coordinates of the capital (degrees)."
        PROVINCES.write_text(head + "\n" + p.to_csv(index=False))
        print(f"wrote {PROVINCES.relative_to(ROOT)}: {len(p)} provinces")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
