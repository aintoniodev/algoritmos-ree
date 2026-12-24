"""Real differences between the weather each live issue used and the archive.  Prints, writes and downloads nothing.

    uv run python -m tools.score_weather             every issue whose weather is at least 4 days old
    uv run python -m tools.score_weather --data DIR --live DIR

`gridfc.live --score` makes the published check (PREREG.md: tolerance 1e-6), which fails every day because the live
weather is stored with six digits.  This one ignores that rounding and says which variables, hours and sizes really differ.
It does not replace the published check.

The archive is the month files on disk.  The jobs download the running month again at every issue; the file of a past month
is final, so a later revision by the provider does not show here."""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd

from gridfc.data import CACHE, WEATHER_MODEL
from gridfc.dataset import build_obs, build_wx
from gridfc.live import LIVE, TZ, WX_SETTLE_DAYS, WX_TOL
from tools.replay import WX_RTOL

UNITS = {"t": "°C", "tc": "°C", "tcg": "°C", "hdd": "°C", "cdd": "°C", "sw": "W/m²"}
UNITS |= {"cc": "%", "rh": "%", "wind": "km/h", "precip": "mm", "pres": "hPa"}


def variable(column: str) -> str:
    """fc48_tc_madrid -> tc, obs_sw -> sw."""
    return column.split("_")[1]


def read_snapshot(f: Path) -> pd.DataFrame:
    s = pd.read_csv(f, index_col="time_utc")
    return s.set_axis(pd.to_datetime(s.index, utc=True))


def archive(folder: Path, index: pd.DatetimeIndex, day: dt.date) -> pd.DataFrame | None:
    """The same columns as a snapshot, from the month files; None if one is missing or older than the settling time."""
    months = sorted({f"{t:%Y-%m}" for t in index})
    files = {k: [folder / f"{k}_{m}.parquet" for m in months] for k in (WEATHER_MODEL, "extra", "gfs0")}
    settled = pd.Timestamp(day, tz=TZ) + pd.Timedelta(days=WX_SETTLE_DAYS)
    for f in sum(files.values(), []):
        if not f.exists() or pd.Timestamp(f.stat().st_mtime, unit="s", tz="UTC") < settled:
            return None
    w, x, g = (pd.concat([pd.read_parquet(f) for f in fs]).sort_index() for fs in files.values())
    jma = pd.read_parquet(sorted(folder.glob("jma_*.parquet"))[-1])  # ends in 2024: only its columns matter here
    wx = build_wx(w.reindex(index), jma, x, index)
    return pd.concat([wx.add_prefix("fc48_"), build_obs(jma, g, index).add_prefix("obs_")], axis=1)


def differences(live: pd.DataFrame, arch: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """(real differences as rows hour, column, live, archive, diff; values compared; values that only differ by the
    six-digit rounding).  A value present on one side only is a real difference if the archive is the one that has it."""
    arch = arch.reindex(index=live.index, columns=live.columns)
    # the snapshot keeps the forecast on the target day and the observed series on two earlier days: skip the rest
    kept = pd.DataFrame({c: live[[k for k in live if k[:4] == c[:4]]].notna().any(axis=1) for c in live})
    gap = (live - arch).abs()
    both = live.notna() & arch.notna()
    differs = both & (gap > WX_TOL)
    real = differs & (gap > WX_RTOL * arch.abs())
    lost = kept & live.isna() & arch.notna()
    at = (real | lost).stack()
    rows = [(t, c, live.at[t, c], arch.at[t, c], live.at[t, c] - arch.at[t, c]) for t, c in at[at].index]
    return (
        pd.DataFrame(rows, columns=["hour", "column", "live", "archive", "diff"]),
        int(both.sum().sum()),
        int((differs & ~real).sum().sum()),
    )


def report(live: Path, folder: Path, today: dt.date) -> str:
    lines, total, rounded, compared, waiting, found = [], 0, 0, 0, [], 0
    for f in sorted(live.glob("20??-??-??.csv")):
        day = dt.date.fromisoformat(f.stem)
        s = read_snapshot(f)
        arch = archive(folder, s.index, day) if (today - day).days >= WX_SETTLE_DAYS else None
        if arch is None:
            waiting.append(f.stem)
            continue
        d, n, r = differences(s, arch)
        compared, total, rounded, found = compared + 1, total + n, rounded + r, found + len(d)
        if d.empty:
            continue
        for v, x in d.groupby(d["column"].map(variable)):
            hours = " ".join(f"{h:02d}" for h in sorted(set(x["hour"].dt.hour)))
            lost = int(x["live"].isna().sum())
            size = "" if lost == len(x) else f"máx. {x['diff'].abs().max():.3g} {UNITS.get(v, '')}".rstrip()
            size += f"{', ' if size else ''}{lost} solo en el archivo" if lost else ""
            lines.append(f"| {f.stem} | {v} | {len(x)} | {size} | {hours} |")
    head = [
        "# Meteorología en vivo frente al archivo, sin contar el redondeo",
        "",
        f"{compared} días y {total} valores comparados. Diferencias reales: **{found}**. Solo por redondeo: {rounded}.",
    ]
    if waiting:
        head.append(f"Sin comparar todavía: {', '.join(waiting)}.")
    if lines:
        head += ["", "| previsión para | variable | valores | tamaño | horas UTC |", "|---|---|---|---|---|", *lines]
    return "\n".join(head)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=CACHE / "weather", help="folder of the month files")
    ap.add_argument("--live", type=Path, default=LIVE / "weather", help="folder of the stored live weather")
    a = ap.parse_args(argv)
    print(report(a.live, a.data, pd.Timestamp.now(TZ).date()))


if __name__ == "__main__":
    main()
