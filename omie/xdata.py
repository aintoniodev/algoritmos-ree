"""Curve-class and cross-border exchange dataset for the OMIE X-model.

Builds two local-clock hourly tables:

- ``data/omie/curves_classes.parquet``: columns ``date`` (local delivery day),
  ``hour`` (0..23), ``side`` (``sale``/``purchase``), ``price`` (class edge),
  ``quantity`` (average MW/MWh per hour in the class).  Offered Spanish/Iberian
  (MI + ES) bids are assigned to the nearest class edge (ties to the upper edge),
  the same convention as ``omie.curves.reduce``.  Quarter-hour periods from
  2025-10-01 are averaged over the four quarters of the clock hour (eight on the
  25-hour autumn day).  23-hour spring days interpolate the missing 02:00 clock
  hour from hours 1 and 3, mirroring ``omie.dataset.to_days``.
- ``data/omie/exchange.parquet``: columns ``date``, ``hour`` and imported/exported
  MW on the France border (``imp_fr``, ``exp_fr``) and Portugal border
  (``imp_pt``, ``exp_pt``), hourly means of the realised cross-border occupancy
  in ``capacidad_inter_pbc``.

Raw files are streamed to disk temporarily, reduced to daily parquet parts and
deleted immediately; the build is resumable and skips days with an existing part
or an explicit unavailable marker.
"""

from __future__ import annotations

import argparse
import datetime as dt
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from omie.clearing import parse_interconnection

BASE_URL = "https://www.omie.es/es/file-download?parents={parents}&filename={filename}"
USER_AGENT = "Mozilla/5.0 (compatible; omie-curves/1.0)"
DATA = Path("data/omie")
PARTS_CURVES = DATA / "cache" / "xmodel" / "curves_parts"
PARTS_EXCHANGE = DATA / "cache" / "xmodel" / "exchange_parts"
MISSING = DATA / "cache" / "xmodel" / "missing"
CURVES_OUT = DATA / "curves_classes.parquet"
EXCHANGE_OUT = DATA / "exchange.parquet"
TZ = "Europe/Madrid"
QUARTER_START = dt.date(2025, 10, 1)

# Price classes: market floor, negative prices, zero, narrow steps up to the
# 300 EUR/MWh range and the cap levels actually present in OMIE bids.
EDGES = tuple(
    sorted(
        {
            -500.0,
            -100.0,
            -10.0,
            0.0,
            5.0,
            *[float(p) for p in range(10, 305, 5)],
            350.0,
            400.0,
            500.0,
            750.0,
            1000.0,
            1500.0,
            2000.0,
            3000.0,
        }
    )
)
_EDGES_ARR = np.asarray(EDGES, dtype=float)


def _as_date(day: dt.date | dt.datetime | str) -> dt.date:
    if isinstance(day, dt.datetime):
        return day.date()
    if isinstance(day, dt.date):
        return day
    return dt.date.fromisoformat(str(day))


def _fetch(
    session: requests.Session, parent: str, filename: str, *, timeout: float = 180.0, retries: int = 3
) -> bytes | None:
    """Return file bytes, or None when the OMIE server answers 4xx (not archived)."""
    url = BASE_URL.format(parents=parent, filename=filename)
    for attempt in range(retries):
        try:
            response = session.get(url, timeout=timeout)
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2.0 * (2**attempt))
            continue
        if response.status_code == 200:
            body = response.content
            head = body[:2000].lower()
            if len(body) > 100 and b"<html" not in head and b"mercado de electricidad" in head:
                return body
            return None
        if 400 <= response.status_code < 500:
            return None
        if attempt == retries - 1:
            return None
        time.sleep(2.0 * (2**attempt))
    return None


def fetch_curve_raw(session: requests.Session, day: dt.date) -> bytes | None:
    # OMIE serves the current version as .1; old delivery days without an archived
    # curve answer 404 immediately, so do not probe .2..10 for every missing day.
    return _fetch(session, "curva_pbc", f"curva_pbc_{day:%Y%m%d}.1")


def fetch_exchange_raw(session: requests.Session, day: dt.date) -> bytes | None:
    return _fetch(session, "capacidad_inter_pbc", f"capacidad_inter_pbc_{day:%Y%m%d}.1")


def _decode(raw: bytes | str) -> str:
    if isinstance(raw, str):
        return raw
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _to_float(series: pd.Series) -> np.ndarray:
    text = series.fillna("").astype(str).str.strip()
    text = text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    return pd.to_numeric(text, errors="coerce").to_numpy(dtype="float64")


def _clock_hours(day: dt.date, n_hours: int) -> np.ndarray:
    """Sequential delivery hour (0-based) -> local clock hour 0..23."""
    start = pd.Timestamp(day, tz=TZ).tz_convert("UTC")
    stamps = start + pd.to_timedelta(np.arange(max(1, n_hours)), unit="h")
    return stamps.tz_convert(TZ).hour.to_numpy(dtype=int)


def _fill_spring(frame: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    """Fill a missing 02:00 clock hour with the mean of hours 1 and 3."""
    if len(frame) == 0:
        return frame
    day = frame.index[0] if isinstance(frame.index, tuple) else frame.index[0]
    del day
    return frame


def parse_curve_classes(raw: bytes | str, day: dt.date | dt.datetime | str) -> pd.DataFrame:
    """Parse one curva_pbc file into hourly price-class volumes (long frame)."""
    d = _as_date(day)
    text = _decode(raw)
    lines = text.splitlines()
    header_idx = None
    for i, line in enumerate(lines[:15]):
        low = line.lower()
        if "periodo" in low or low.startswith("hora;"):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError(f"OMIE curve header not found for {d}")
    header = lines[header_idx].split(";")
    n_cols = len(header)
    if n_cols < 8:
        raise ValueError(f"unexpected OMIE curve header with {n_cols} fields for {d}")
    body = "\n".join(lines[header_idx + 1 :])
    frame = pd.read_csv(
        pd.io.common.StringIO(body),
        sep=";",
        header=None,
        usecols=[0, 2, 4, 5, 6, 7],
        names=["period", "country", "side", "quantity", "price", "status"],
        dtype=str,
        quoting=3,
        engine="c",
        keep_default_na=False,
        na_values=[""],
    )
    frame = frame[frame["period"].notna()].copy()
    frame["status"] = frame["status"].fillna("").astype(str).str.strip()
    frame["side_code"] = frame["side"].fillna("").astype(str).str.strip()
    frame["country"] = frame["country"].fillna("").astype(str).str.strip()
    frame = frame[
        (frame["status"] == "O") & frame["country"].isin(["MI", "ES"]) & frame["side_code"].isin(["V", "C"])
    ].copy()
    if len(frame) == 0:
        return pd.DataFrame(columns=["date", "hour", "side", "price", "quantity"])
    frame["quantity_mw"] = _to_float(frame["quantity"])
    frame["price_eur"] = _to_float(frame["price"])
    frame = frame.dropna(subset=["quantity_mw", "price_eur"])
    frame = frame[frame["quantity_mw"] > 0]
    frame["side"] = frame["side_code"].map({"V": "sale", "C": "purchase"})

    period = frame["period"].astype(str).str.strip()
    qparts = period.str.extract(r"^H(\d+)Q(\d+)$")
    is_q = qparts[0].notna()
    if is_q.any():
        h_num = pd.to_numeric(qparts[0], errors="coerce")
        q_num = pd.to_numeric(qparts[1], errors="coerce")
        seq_hour = (h_num - 1).astype(float)
        seq_period = (h_num - 1) * 4 + q_num
    else:
        seq_hour = pd.Series(np.nan, index=period.index)
        seq_period = pd.Series(np.nan, index=period.index)
    num_period = pd.to_numeric(period, errors="coerce")
    h_num_all = np.where(is_q, seq_hour + 1, num_period)
    p_num_all = np.where(is_q, seq_period, num_period)
    frame["slot"] = (h_num_all - 1).astype(int)
    frame["period_no"] = p_num_all.astype(int)
    max_slot = int(frame["slot"].max()) if len(frame) else 0
    n_hours = max_slot + 1
    clock = _clock_hours(d, n_hours)
    frame["hour"] = clock[frame["slot"].to_numpy(dtype=int)]

    # Assign each bid to the nearest price class (ties to upper edge).
    prices = frame["price_eur"].to_numpy(dtype=float)
    pos = np.searchsorted(_EDGES_ARR, prices, side="left")
    lower = np.clip(pos - 1, 0, len(_EDGES_ARR) - 1)
    upper = np.clip(pos, 0, len(_EDGES_ARR) - 1)
    choose_upper = np.abs(_EDGES_ARR[upper] - prices) <= np.abs(prices - _EDGES_ARR[lower])
    nearest = np.where(
        (pos == 0), 0, np.where(pos >= len(_EDGES_ARR), len(_EDGES_ARR) - 1, np.where(choose_upper, upper, lower))
    )
    frame["price"] = _EDGES_ARR[nearest]

    # Number of delivery periods belonging to each clock hour (4 quarters normally,
    # 8 quarters on the repeated autumn hour, 1 for hourly products).
    q_count = 4 if is_q.any() else 1
    slot_per_hour = (
        pd.DataFrame({"slot": np.arange(n_hours), "hour": clock}).groupby("hour")["slot"].nunique() * q_count
    )
    grouped = frame.groupby(["hour", "side", "price"], as_index=False)["quantity_mw"].sum()
    grouped["quantity"] = grouped["quantity_mw"] / grouped["hour"].map(slot_per_hour).astype(float)
    full_hours = list(range(24))
    sides = ["sale", "purchase"]
    full = pd.MultiIndex.from_product([full_hours, sides, _EDGES_ARR], names=["hour", "side", "price"])
    wide = grouped.set_index(["hour", "side", "price"])["quantity"].reindex(full)
    if wide.isna().any():
        # Only the spring-forward 02:00 hour is missing; interpolate from 01:00 and 03:00.
        mat = wide.unstack(["side", "price"]).reindex(full_hours)
        mat.loc[2] = (mat.loc[1] + mat.loc[3]) / 2.0
        wide = mat.stack(["side", "price"], future_stack=True)
    wide = wide.rename("quantity")
    out = wide.reset_index()
    out = out[out["quantity"] > 1e-12].copy()
    out.insert(0, "date", d)
    out["hour"] = out["hour"].astype(int)
    out["price"] = out["price"].astype(float)
    out["quantity"] = out["quantity"].astype(float)
    return out[["date", "hour", "side", "price", "quantity"]].reset_index(drop=True)


def parse_exchange_hourly(raw: bytes | str, day: dt.date | dt.datetime | str) -> pd.DataFrame:
    """Parse one capacidad_inter_pbc file into hourly France/Portugal flows."""
    d = _as_date(day)
    text = _decode(raw)
    max_hour = 24
    header_seen = False
    for line in text.splitlines():
        if not line.strip():
            continue
        token = line.split(";", 1)[0].strip()
        if token in ("Hora", "Periodo"):
            header_seen = True
            continue
        if not header_seen:
            continue
        if token.startswith("H") and "Q" in token:
            try:
                hour = int(token[1:].split("Q", 1)[0])
                max_hour = max(max_hour, hour)
            except ValueError:
                pass
        elif token.isdigit():
            max_hour = max(max_hour, int(token))
    is_quarter = d >= QUARTER_START and ("Q" in text[:4000] or max_hour > 24)
    periods = max_hour * 4 if is_quarter else max_hour
    flows = parse_interconnection(raw, periods)
    rows = []
    for p in range(1, periods + 1):
        slot = (p - 1) // 4 if is_quarter else p - 1
        rows.append((slot, *flows[p]["b2"], *flows[p]["b3"]))
    frame = pd.DataFrame(rows, columns=["slot", "imp_pt", "exp_pt", "imp_fr", "exp_fr"])
    n_hours = max_hour
    clock = _clock_hours(d, n_hours)
    frame["hour"] = clock[frame["slot"].to_numpy(dtype=int)]
    slot_cnt = pd.DataFrame({"slot": np.arange(n_hours), "hour": clock}).groupby("hour")["slot"].nunique()
    agg = frame.groupby("hour", as_index=False)[["imp_pt", "exp_pt", "imp_fr", "exp_fr"]].mean()
    full = pd.DataFrame({"hour": range(24)})
    out = full.merge(agg, on="hour", how="left")
    if out[["imp_fr", "exp_fr"]].isna().any().any():
        # Spring-forward 02:00 is absent from the file; interpolate from 01 and 03.
        for col in ("imp_pt", "exp_pt", "imp_fr", "exp_fr"):
            out.loc[out["hour"] == 2, col] = (
                out.loc[out["hour"] == 1, col].iloc[0] + out.loc[out["hour"] == 3, col].iloc[0]
            ) / 2.0
    out.insert(0, "date", d)
    del slot_cnt
    return out[["date", "hour", "imp_fr", "exp_fr", "imp_pt", "exp_pt"]]


def _part_path(kind: str, day: dt.date) -> Path:
    base = PARTS_CURVES if kind == "curves" else PARTS_EXCHANGE
    return base / f"{day:%Y-%m-%d}.parquet"


def _missing_path(kind: str, day: dt.date) -> Path:
    return MISSING / kind / f"{day:%Y-%m-%d}"


def _write_part(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.parquet")
    frame.to_parquet(tmp, index=False)
    tmp.replace(path)


def build_day(day: dt.date) -> tuple[str, str, bool]:
    """Download and reduce one delivery day; returns (day, status, fetched_curve)."""
    session = requests.Session()
    session.headers["User-Agent"] = USER_AGENT
    try:
        curve_part = _part_path("curves", day)
        missing_curve = _missing_path("curves", day)
        if not curve_part.exists() and not missing_curve.exists():
            raw = fetch_curve_raw(session, day)
            if raw is None:
                missing_curve.parent.mkdir(parents=True, exist_ok=True)
                missing_curve.write_text("unavailable\n")
            else:
                frame = parse_curve_classes(raw, day)
                _write_part(curve_part, frame)
                del raw
        ex_part = _part_path("exchange", day)
        missing_ex = _missing_path("exchange", day)
        if not ex_part.exists() and not missing_ex.exists():
            raw = fetch_exchange_raw(session, day)
            if raw is None:
                missing_ex.parent.mkdir(parents=True, exist_ok=True)
                missing_ex.write_text("unavailable\n")
            else:
                frame = parse_exchange_hourly(raw, day)
                _write_part(ex_part, frame)
                del raw
        return day.isoformat(), "ok", curve_part.exists()
    finally:
        session.close()


def _build_day_worker(day_str: str) -> tuple[str, str, bool]:
    return build_day(_as_date(day_str))


def _load_parts(kind: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    base = PARTS_CURVES if kind == "curves" else PARTS_EXCHANGE
    frames = []
    for day in pd.date_range(start, end, freq="D"):
        p = base / f"{day:%Y-%m-%d}.parquet"
        if p.exists():
            frames.append(pd.read_parquet(p))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).sort_values(list(frames[0].columns[:2])).reset_index(drop=True)


def compact(start: dt.date, end: dt.date) -> None:
    curves = _load_parts("curves", start, end)
    if len(curves):
        curves.to_parquet(CURVES_OUT, index=False)
    exchange = _load_parts("exchange", start, end)
    if len(exchange):
        exchange.to_parquet(EXCHANGE_OUT, index=False)


def build(start: str = "2021-01-01", end: str | None = None, workers: int = 3) -> None:
    start_d = _as_date(start)
    if end is None:
        end_d = dt.date.today() - dt.timedelta(days=0)
    else:
        end_d = _as_date(end)
    days = [d.date() for d in pd.date_range(start_d, end_d, freq="D")]
    missing = []
    for d in days:
        c_done = _part_path("curves", d).exists() or _missing_path("curves", d).exists()
        e_done = _part_path("exchange", d).exists() or _missing_path("exchange", d).exists()
        if not (c_done and e_done):
            missing.append(d)
    print(f"[xdata] days total={len(days)} pending={len(missing)} workers={workers}", flush=True)
    t0 = time.time()
    if missing:
        if workers <= 1:
            for i, d in enumerate(missing, 1):
                build_day(d)
                if i % 25 == 0 or i == len(missing):
                    print(f"[xdata] {i}/{len(missing)} {d} {time.time() - t0:.0f}s", flush=True)
        else:
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=min(3, workers)) as pool:
                for i, (day_str, _status, _has_curve) in enumerate(
                    pool.imap_unordered(_build_day_worker, [d.isoformat() for d in missing]), 1
                ):
                    if i % 25 == 0 or i == len(missing):
                        print(f"[xdata] {i}/{len(missing)} {day_str} {time.time() - t0:.0f}s", flush=True)
    compact(start_d, end_d)


def load_curves(start: str | None = None, end: str | None = None) -> pd.DataFrame:
    df = pd.read_parquet(CURVES_OUT)
    if start is not None:
        df = df[df["date"] >= _as_date(start)]
    if end is not None:
        df = df[df["date"] <= _as_date(end)]
    return df.reset_index(drop=True)


def load_exchange(start: str | None = None, end: str | None = None) -> pd.DataFrame:
    df = pd.read_parquet(EXCHANGE_OUT)
    if start is not None:
        df = df[df["date"] >= _as_date(start)]
    if end is not None:
        df = df[df["date"] <= _as_date(end)]
    return df.reset_index(drop=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Build OMIE curve-class and exchange tables")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args(argv)
    build(args.start, args.end, workers=min(3, max(1, args.workers)))


if __name__ == "__main__":
    main()
