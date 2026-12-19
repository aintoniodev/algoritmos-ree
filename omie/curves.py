"""OMIE day-ahead auction curves: fetch, parse, aggregate, cross, reduce and load.

Curves are built from the OMIE ``curva_pbc`` files: for every delivery period, sale bids
(``V``) form the supply curve and purchase bids (``C``) form the demand curve.  Each bid is
an (price, quantity) step.  ``cross(sale, purchase)`` returns the price at which the two
step curves first meet with positive matched volume.

The daily files change format over time: before 2025-10-01 periods are hours 1..24 and
the quantity column is "Energia Compra/Venta"; from 2025-10-01 periods are quarter hours
(H1Q1..H24Q4) and the quantity column is "Potencia Compra/Venta".  Files before 2025-06
have nine semicolon-separated fields (no "Tipologia de Oferta"), later files have ten.
Values use a decimal comma and dot thousands separator.  Files are latin-1 or UTF-8.
"""

from __future__ import annotations

import io
import time
from collections.abc import Iterable, Mapping
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

BASE_URL = "https://www.omie.es/es/file-download?parents={parents}&filename={filename}"
USER_AGENT = "Mozilla/5.0 (compatible; omie-curves/1.0)"
CURVES_DIR = Path("data/omie/curves")

SIDE_MAP = {"V": "sale", "C": "purchase"}
STATUS_MAP = {"O": "offered", "C": "matched"}

_COLUMNS = [
    "hour",
    "quarter",
    "country",
    "side",
    "status",
    "kind",
    "quantity",
    "price",
]


def _as_date(day: date | datetime | str) -> date:
    if isinstance(day, datetime):
        return day.date()
    if isinstance(day, date):
        return day
    return date.fromisoformat(str(day))


def _decode(raw: bytes | str) -> str:
    if isinstance(raw, str):
        return raw
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def _number(series: pd.Series) -> pd.Series:
    text = series.fillna("").astype(str).str.strip()
    # OMIE mixes decimal comma with dot thousands separators: "1.234,56" -> 1234.56.
    text = text.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    return pd.to_numeric(text, errors="coerce")


def fetch_day(
    day: date | datetime | str,
    *,
    session: requests.Session | None = None,
    timeout: float = 120.0,
    retries: int = 3,
    backoff: float = 2.0,
) -> bytes:
    """Download the raw ``curva_pbc_YYYYMMDD`` file for one delivery day.

    Tries versions ``.1``, ``.2``, ... until a valid curve file is found, pausing with
    exponential backoff on network or server errors.  Returns the raw bytes.
    """
    d = _as_date(day)
    stem = f"curva_pbc_{d:%Y%m%d}"
    own_session = session is None
    sess = session or requests.Session()
    sess.headers.setdefault("User-Agent", USER_AGENT)
    try:
        for version in range(1, 11):
            filename = f"{stem}.{version}"
            url = BASE_URL.format(parents="curva_pbc", filename=filename)
            for attempt in range(retries):
                try:
                    response = sess.get(url, timeout=timeout)
                except requests.RequestException:
                    if attempt == retries - 1:
                        break
                    time.sleep(backoff * (2**attempt))
                    continue
                if response.status_code != 200:
                    if 400 <= response.status_code < 500:
                        break
                    if attempt == retries - 1:
                        break
                    time.sleep(backoff * (2**attempt))
                    continue
                body = response.content
                head = body[:2000].lower()
                if len(body) > 100 and b"<html" not in head and b"mercado de electricidad" in head:
                    return body
                break
        raise FileNotFoundError(f"no OMIE curve file found for {d.isoformat()}")
    finally:
        if own_session:
            sess.close()


def parse(raw: bytes | str) -> pd.DataFrame:
    """Parse the raw text of one ``curva_pbc`` daily file into bid rows.

    Returns a DataFrame with columns ``hour`` (1..24), ``quarter`` (0 for hourly
    products, 1..4 for quarter-hour products), ``country`` (MI/ES/PT), ``side``
    (``sale``/``purchase``), ``status`` (``offered``/``matched``), ``kind`` (``S`` for
    simple, otherwise the OMIE typology such as ``C01``/``C02``/``C04``/``Exp FR``),
    ``quantity`` (as reported: MWh or MW) and ``price`` (EUR/MWh).
    """
    text = _decode(raw)
    lines = text.splitlines()
    header_idx = None
    for i, line in enumerate(lines):
        lowered = line.lower()
        if "periodo" in lowered or lowered.startswith("hora;"):
            header_idx = i
            break
    if header_idx is None:
        raise ValueError("OMIE curve file header not found")
    header = lines[header_idx].split(";")
    n_cols = len(header)
    if n_cols < 8:
        raise ValueError(f"unexpected OMIE curve header with {n_cols} fields")
    body_lines = [line for line in lines[header_idx + 1 :] if line.strip() and line.split(";", 1)[0].strip()]
    body = "\n".join(body_lines)
    frame = pd.read_csv(
        io.StringIO(body),
        sep=";",
        header=None,
        names=list(range(n_cols)),
        dtype=str,
        quoting=3,
        engine="python",
    )
    frame = frame.rename(
        columns={
            0: "period",
            1: "date",
            2: "country",
            3: "unit",
            4: "side",
            5: "quantity_raw",
            6: "price_raw",
            7: "status",
        }
    )
    if n_cols >= 10:
        frame["kind"] = frame[8]
    else:
        frame["kind"] = "S"
    frame = frame[frame["period"].notna() & (frame["period"].str.strip() != "")]
    frame = frame[frame["price_raw"].notna()]
    frame["quantity"] = _number(frame["quantity_raw"])
    frame["price"] = _number(frame["price_raw"])
    frame = frame.dropna(subset=["quantity", "price"])
    frame["kind"] = frame["kind"].fillna("").astype(str).str.strip().replace("", "S")

    period = frame["period"].astype(str).str.strip()
    quarter_parts = period.str.extract(r"^H(\d+)Q(\d+)$")
    is_quarter = quarter_parts[0].notna()
    hours = pd.to_numeric(period, errors="coerce")
    frame["hour"] = np.where(is_quarter, quarter_parts[0].astype(float), hours).astype(int)
    frame["quarter"] = np.where(is_quarter, quarter_parts[1].astype(float), 0).astype(int)
    frame["country"] = frame["country"].fillna("").astype(str).str.strip()
    frame["side"] = frame["side"].map(SIDE_MAP)
    frame["status"] = frame["status"].map(STATUS_MAP)
    frame = frame.dropna(subset=["side", "status"])
    return frame[_COLUMNS].reset_index(drop=True)


def _normalise_status(status: str) -> str:
    return {"O": "offered", "C": "matched"}.get(status, status)


def aggregate(
    bids: pd.DataFrame,
    *,
    status: str = "offered",
    country: str = "ES",
    hourly: bool = False,
) -> pd.DataFrame:
    """Aggregate parsed bid rows into curves (quantity summed at equal price).

    ``country="ES"`` uses the Iberian ``MI`` bids when the market is coupled and the
    Spanish ``ES`` bids on split hours; ``country="PT"`` is analogous with ``PT``.
    With ``hourly=True`` quarter-hour bids are averaged into hourly curves (the mean
    quantity at each price across the four quarters of the hour, which preserves the
    curve crossing price).  Returns columns ``hour``, ``quarter``, ``side``, ``price``
    and ``quantity``.
    """
    status_norm = _normalise_status(status)
    allowed = {"ES": ("MI", "ES"), "PT": ("MI", "PT")}.get(country, (country,))
    subset = bids[(bids["status"] == status_norm) & bids["country"].isin(allowed)]
    if hourly:
        # Number of quarter slots present for each hour (4 normally, fewer on a change).
        slot_map = subset[["hour", "quarter"]].drop_duplicates().groupby("hour")["quarter"].count()
        grouped = subset.groupby(["hour", "side", "price"], as_index=False)["quantity"].sum()
        grouped["quantity"] = grouped["quantity"] / grouped["hour"].map(slot_map).astype(float)
        grouped["quarter"] = 0
        return grouped[["hour", "quarter", "side", "price", "quantity"]]
    grouped = subset.groupby(["hour", "quarter", "side", "price"], as_index=False)["quantity"].sum()
    return grouped[["hour", "quarter", "side", "price", "quantity"]]


def _curve_dict(curve: Any) -> dict[float, float]:
    if isinstance(curve, pd.Series):
        items = curve.items()
    elif isinstance(curve, Mapping):
        items = curve.items()
    elif isinstance(curve, pd.DataFrame):
        if {"price", "quantity"} <= set(curve.columns):
            items = zip(curve["price"], curve["quantity"], strict=False)
        else:
            raise TypeError("DataFrame curve needs 'price' and 'quantity' columns")
    else:
        items = curve
    result: dict[float, float] = {}
    for price, quantity in items:
        p = float(price)
        q = float(quantity)
        if not np.isfinite(p) or not np.isfinite(q) or q <= 0:
            continue
        result[p] = result.get(p, 0.0) + q
    return result


def cross(sale: Any, purchase: Any) -> float:
    """Return the crossing price (EUR/MWh) of a sale and a purchase step curve.

    ``sale`` and ``purchase`` are mappings, Series, or (price, quantity) iterables.
    The sale curve is cumulative supply at prices <= p and the purchase curve is
    cumulative demand at prices >= p; matched volume at p is their minimum.  The
    crossing is the lowest price at which matched volume reaches its maximum (positive)
    value, which for step curves selects the marginal sale bid.  Returns ``nan`` when
    no positive volume can be matched (for example when every purchase bid is below
    every sale bid).
    """
    supply_bids = _curve_dict(sale)
    demand_bids = _curve_dict(purchase)
    if not supply_bids or not demand_bids:
        return float("nan")
    prices = sorted(set(supply_bids) | set(demand_bids))
    supply = 0.0
    demand = sum(demand_bids.values())
    demand_prices = sorted(demand_bids)
    di = 0
    scale = max(1.0, demand, sum(supply_bids.values()))
    tol = 1e-9 * scale
    best_qty = 0.0
    best_price = float("nan")
    for price in prices:
        while di < len(demand_prices) and demand_prices[di] < price:
            demand -= demand_bids[demand_prices[di]]
            di += 1
        supply += supply_bids.get(price, 0.0)
        matched = min(supply, demand)
        if matched > best_qty + tol:
            best_qty = matched
            best_price = float(price)
    return best_price if best_qty > tol else float("nan")


def reduce(curve: Any, edges: Iterable[float]) -> pd.Series:
    """Reduce a step curve to price classes.

    Each bid price is assigned to the nearest class edge (ties to the upper edge) and
    quantities are summed per class.  ``edges`` must be strictly increasing and should
    include the market floor/cap, zero and negative prices.  Returns a Series indexed by
    the sorted class edges.
    """
    boundary = np.asarray(sorted({float(edge) for edge in edges}), dtype=float)
    if boundary.size == 0:
        raise ValueError("edges must not be empty")
    bids = _curve_dict(curve)
    volumes = np.zeros(boundary.size, dtype=float)
    if bids:
        positions = np.searchsorted(boundary, list(bids), side="left")
        for (price, quantity), pos in zip(bids.items(), positions, strict=True):
            if pos == 0:
                idx = 0
            elif pos >= boundary.size:
                idx = boundary.size - 1
            else:
                lower = boundary[pos - 1]
                upper = boundary[pos]
                idx = pos if abs(upper - price) <= abs(price - lower) else pos - 1
            volumes[idx] += quantity
    return pd.Series(volumes, index=boundary, name="quantity")


def load(start: date | datetime | str, end: date | datetime | str) -> pd.DataFrame:
    """Load reduced curves stored in ``data/omie/curves/YYYY-MM.parquet``.

    ``start`` and ``end`` are inclusive local delivery dates.  If no monthly files exist
    an empty DataFrame with the stored schema is returned.
    """
    start_day = _as_date(start)
    end_day = _as_date(end)
    columns = ["date", "hour", "side", "price", "quantity"]
    if start_day > end_day or not CURVES_DIR.is_dir():
        return pd.DataFrame(columns=columns)
    months = pd.period_range(start=start_day, end=end_day, freq="M")
    frames = []
    for month in months:
        path = CURVES_DIR / f"{month.year:04d}-{month.month:02d}.parquet"
        if path.exists():
            frames.append(pd.read_parquet(path))
    if not frames:
        return pd.DataFrame(columns=columns)
    data = pd.concat(frames, ignore_index=True)
    dates = pd.to_datetime(data["date"]).dt.date
    data = data[(dates >= start_day) & (dates <= end_day)]
    return data.reset_index(drop=True)


# Clearing simulator re-exported from omie.clearing for callers that use the
# curve module as the single OMIE interface.
from omie.clearing import (  # noqa: E402, F401
    BidRow,
    DayResult,
    Offer,
    clear_day,
    hourly_prices,
    offered_hourly_prices,
    parse_bid_files,
    parse_cab,
    parse_det,
    simulate_offers,
)
