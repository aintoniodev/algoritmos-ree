"""Day-ahead clearing simulator built from OMIE detailed bid files.

OMIE publishes, roughly 90 days after delivery, the bid header (``CAB``) and
detail (``DET``) files under

``https://www.omie.es/es/file-download?parents=cab&filename=cab_YYYYMM.zip``
``https://www.omie.es/es/file-download?parents=det&filename=det_YYYYMM.zip``

The header has two historical layouts.  Up to early 2025 it contains explicit
fixed and variable terms (EUR and EUR/MWh), load gradients and capacity.  From
2025 it is a compact fixed-width layout with the fixed term and capacity; the
settlement cost is carried by the bid curve itself (the variable term is
effectively in the offered prices).  In the compact layout a positive ``x1``
field on the first segment flags an additional conditional bid; offers with a
zero fixed term and that flag are kept out of the ordinary curve (their
variable term is not published in the compact header).

The simulator builds per-unit curves from the detail rows, crosses supply and
demand for every period (hourly or quarter-hourly), applies

* minimum-income conditions (iteratively reject the worst deficit unit and
  re-cross every period),
* indivisible multi-period blocks (C01/C04 rows are accepted all-or-nothing
  when their total revenue at market prices covers their bid cost; once
  accepted they are a must-run injection at the market floor/cap),
* realised Spain-France (and, on split hours, Spain-Portugal) exchanges as an
  exogenous fixed quantity in variant ``"b"`` (variant ``"a"`` ignores France).

Rejected volume and matched statuses are never used as inputs.  The only
realised auction outcome used is the cross-border exchange in variant ``"b"``,
which the task explicitly labels as an exogenous forecast variable.
"""

from __future__ import annotations

import argparse
import collections
import math
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

BASE_URL = "https://www.omie.es/es/file-download?parents={parents}&filename={filename}"
USER_AGENT = "Mozilla/5.0 (compatible; omie-curves/1.0)"
CACHE_DIR = Path("data/omie/detail")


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


@dataclass(frozen=True)
class BidRow:
    period: int
    block: int
    index: int
    indivisible: int
    price: float
    qty: float
    x1: float = 0.0
    x2: float = 0.0


@dataclass
class Offer:
    uid: str
    name: str
    side: str  # "sale" or "purchase"
    country: str  # "1" ES, "2" PT, "5" external/ES
    fixed: float = 0.0
    variable: float = 0.0
    capacity: float = 0.0
    gradient_up: float = 0.0
    gradient_down: float = 0.0
    rows: list[BidRow] = field(default_factory=list)


def parse_cab(raw: bytes | str) -> tuple[dict[str, Offer], str]:
    """Parse a bid-header (``CAB``) file, returning offers and layout tag."""
    text = _decode(raw)
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return {}, "2025"
    rich = len(lines[0]) > 150
    offers: dict[str, Offer] = {}
    for line in lines:
        if rich:
            uid = line[0:7].strip()
            name = line[22:47].strip()
            side_code = line[47:50].strip()
            side = {"VNO": "sale", "CNO": "purchase"}.get(side_code)
            if side is None:
                continue
            fixed = float(line[98:115])
            variable = float(line[115:132])
            capacity = float(line[132:139])
            grad_up = float(line[84:91])
            grad_dn = float(line[91:98])
            country = line[154:155]
        else:
            uid = line[0:10].strip()
            name = line[22:52].strip()
            side_code = line[52:54]
            side = {"VO": "sale", "CO": "purchase"}.get(side_code)
            if side is None:
                continue
            fixed = float(line[55:71])
            variable = 0.0
            capacity = float(line[71:78])
            grad_up = 0.0
            grad_dn = 0.0
            country = line[79:80]
        offers[uid] = Offer(
            uid=uid,
            name=name,
            side=side,
            country=country,
            fixed=fixed,
            variable=variable,
            capacity=capacity,
            gradient_up=grad_up,
            gradient_down=grad_dn,
        )
    return offers, ("2024" if rich else "2025")


def parse_det(raw: bytes | str, offers: dict[str, Offer], layout: str | None = None) -> None:
    """Parse a bid-detail (``DET``) file into ``offers`` rows."""
    text = _decode(raw)
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return
    if layout is None:
        rich = len(lines[0]) < 58
    else:
        rich = layout == "2024"
    for line in lines:
        if rich:
            uid = line[0:7].strip()
            offer = offers.get(uid)
            if offer is None:
                continue
            offer.rows.append(
                BidRow(
                    period=int(line[10:12]),
                    block=0,
                    index=int(line[12:15]),
                    indivisible=0,
                    price=float(line[32:48]),
                    qty=float(line[49:55]),
                )
            )
        else:
            uid = line[0:10].strip()
            offer = offers.get(uid)
            if offer is None:
                continue
            offer.rows.append(
                BidRow(
                    period=int(line[15:18]),
                    block=int(line[19]),
                    index=int(line[20:22]),
                    indivisible=int(line[23]),
                    price=float(line[25:41]),
                    qty=float(line[42:48]),
                    x1=float(line[48:55]),
                    x2=float(line[55:60]),
                )
            )


def parse_bid_files(cab: bytes | str, det: bytes | str) -> tuple[dict[str, Offer], str]:
    offers, layout = parse_cab(cab)
    parse_det(det, offers, layout)
    return offers, layout


def _fetch_bytes(url: str, *, timeout: float = 120.0, retries: int = 3, backoff: float = 2.0) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
            if response.status_code == 200:
                return response.content
            if 400 <= response.status_code < 500:
                raise FileNotFoundError(url)
            last = RuntimeError(f"HTTP {response.status_code}")
        except (requests.RequestException, OSError) as exc:  # pragma: no cover - network path
            last = exc
        if attempt < retries - 1:
            time.sleep(backoff * (2**attempt))
    raise FileNotFoundError(f"could not download {url}: {last}")


def fetch_bid_day(day: date | datetime | str, cache_dir: Path | str = CACHE_DIR) -> tuple[Path, Path, str]:
    """Return local CAB and DET paths for one delivery day, downloading if needed."""
    d = _as_date(day)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    cab_path = cache / f"CAB_{d:%Y%m%d}.1"
    det_path = cache / f"DET_{d:%Y%m%d}.1"
    if not cab_path.exists() or not det_path.exists():
        try:
            import zipfile

            for prefix, target in (("cab", cab_path), ("det", det_path)):
                if target.exists():
                    continue
                zip_path = cache / f"{prefix}_{d:%Y%m}.zip"
                if not zip_path.exists():
                    url = BASE_URL.format(parents=prefix, filename=zip_path.name)
                    zip_path.write_bytes(_fetch_bytes(url))
                member = f"{prefix.upper()}_{d:%Y%m%d}.1"
                with zipfile.ZipFile(zip_path) as archive:
                    target.write_bytes(archive.read(member))
        except FileNotFoundError:
            raise
        except Exception as exc:  # pragma: no cover - network/archive path
            raise FileNotFoundError(f"no OMIE detailed bid files for {d.isoformat()}") from exc
    layout = "2024" if len(cab_path.read_bytes().splitlines()[0]) > 150 else "2025"
    return cab_path, det_path, layout


def fetch_interconnection(day: date | datetime | str, cache_dir: Path | str = CACHE_DIR) -> bytes:
    d = _as_date(day)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"capacidad_inter_pbc_{d:%Y%m%d}.1"
    if not path.exists():
        url = BASE_URL.format(parents="capacidad_inter_pbc", filename=path.name)
        path.write_bytes(_fetch_bytes(url))
    return path.read_bytes()


def fetch_curve(day: date | datetime | str, cache_dir: Path | str = CACHE_DIR) -> bytes:
    d = _as_date(day)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / f"curva_pbc_{d:%Y%m%d}.1"
    if not path.exists():
        url = BASE_URL.format(parents="curva_pbc", filename=path.name)
        path.write_bytes(_fetch_bytes(url))
    return path.read_bytes()


def _number(text: str) -> float:
    text = text.strip().replace(".", "").replace(",", ".")
    if text in ("", "-"):
        return 0.0
    return float(text)


def _period_index(token: str) -> int | None:
    token = token.strip()
    if not token:
        return None
    if token.startswith("H") and "Q" in token:
        try:
            hour, quarter = token[1:].split("Q", 1)
            return (int(hour) - 1) * 4 + int(quarter)
        except ValueError:
            return None
    try:
        return int(token)
    except ValueError:
        return None


def parse_interconnection(raw: bytes | str, periods: int) -> dict[int, dict[str, tuple[float, float]]]:
    """Extract border-2 (Portugal) and border-3 (France) used flows.

    Returns per-period ``{"b2": (import_supply, export_demand),
    "b3": (import_supply, export_demand)}`` where a negative import occupancy
    is supply entering Spain and a positive export occupancy is Spanish export
    demand.  The values are the realised cross-border exchange used as an
    exogenous quantity in variant ``"b"``.
    """
    text = _decode(raw)
    result: dict[int, dict[str, tuple[float, float]]] = {
        p: {"b2": (0.0, 0.0), "b3": (0.0, 0.0)} for p in range(1, periods + 1)
    }
    header_seen = False
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split(";")
        if parts[0].strip() in ("Hora", "Periodo"):
            header_seen = True
            continue
        if not header_seen or len(parts) < 8:
            continue
        period = _period_index(parts[0])
        if period is None or period < 1 or period > periods:
            continue
        border = parts[2].strip()
        if border not in ("2", "3"):
            continue
        occ_import = _number(parts[4])
        occ_export = _number(parts[7])
        key = "b2" if border == "2" else "b3"
        result[period][key] = (max(0.0, -occ_import), max(0.0, occ_export))
    return result


def parse_split_periods(raw: bytes | str, periods: int) -> dict[int, bool]:
    """Return which periods are split ES/PT, from offered curve rows."""
    text = _decode(raw)
    split: set[int] = set()
    header_seen = False
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split(";")
        if parts[0].strip() in ("Hora", "Periodo"):
            header_seen = True
            continue
        if not header_seen or len(parts) < 8:
            continue
        if parts[7].strip() != "O":
            continue
        country = parts[2].strip()
        if country not in ("ES", "PT"):
            continue
        period = _period_index(parts[0])
        if period is not None and 1 <= period <= periods:
            split.add(period)
    return {p: (p in split) for p in range(1, periods + 1)}


def offered_hourly_prices(raw: bytes | str, day: date) -> pd.Series:
    """Cross OMIE offered curves (``status == O``, country MI/ES) for one day.

    This is the old offered-curve baseline: every offered bid is treated as
    simple and only the Spanish curve (MI or ES) is used.  Returns hourly
    prices indexed by UTC hour-beginning timestamps.
    """
    text = _decode(raw)
    supply: dict[int, dict[float, float]] = collections.defaultdict(lambda: collections.defaultdict(float))
    demand: dict[int, dict[float, float]] = collections.defaultdict(lambda: collections.defaultdict(float))
    header_seen = False
    for line in text.splitlines():
        if not line.strip():
            continue
        parts = line.split(";")
        if parts[0].strip() in ("Hora", "Periodo"):
            header_seen = True
            continue
        if not header_seen or len(parts) < 8:
            continue
        if parts[7].strip() != "O":
            continue
        if parts[2].strip() not in ("MI", "ES"):
            continue
        period = _period_index(parts[0])
        if period is None:
            continue
        qty = _number(parts[5])
        price = _number(parts[6])
        if qty <= 0:
            continue
        side = parts[4].strip()
        target = supply if side == "V" else demand
        target[period][price] += qty
    periods = sorted(set(supply) | set(demand))
    if not periods:
        return pd.Series(dtype=float)
    quarter = any(period > 24 for period in periods)
    n_periods = 96 if quarter else 24
    period_prices: list[float] = []
    for p in range(1, n_periods + 1):
        period_prices.append(_cross_dicts(supply.get(p, {}), demand.get(p, {})))
    if quarter:
        n_hours = n_periods // 4
        values = [float(np.mean(period_prices[h * 4 : h * 4 + 4])) for h in range(n_hours)]
    else:
        values = period_prices
    index = _local_day_hour_index(day, len(values))
    return pd.Series(values, index=index, name="price")


def _local_day_hour_index(day: date, n_hours: int) -> pd.DatetimeIndex:
    local_start = pd.Timestamp(day, tz="Europe/Madrid")
    utc_start = local_start.tz_convert("UTC")
    return pd.date_range(start=utc_start, periods=n_hours, freq="h", tz="UTC")


def _cross_dicts(supply: dict[float, float], demand: dict[float, float]) -> float:
    prices = sorted(set(supply) | set(demand))
    if not prices:
        return float("nan")
    demand_total = sum(demand.values())
    supply_total = 0.0
    demand_prices = sorted(demand)
    di = 0
    best_qty = 0.0
    best_price = float("nan")
    scale = max(1.0, demand_total, sum(supply.values()))
    tol = 1e-9 * scale
    for price in prices:
        while di < len(demand_prices) and demand_prices[di] < price:
            demand_total -= demand[demand_prices[di]]
            di += 1
        supply_total += supply.get(price, 0.0)
        matched = min(supply_total, demand_total)
        if matched > best_qty + tol:
            best_qty = matched
            best_price = float(price)
    return best_price if best_qty > tol else float("nan")


def hourly_prices(period_prices: list[float] | np.ndarray, periods_per_hour: int = 4) -> np.ndarray:
    """Average quarter-hour (or hourly) period prices into hourly prices."""
    values = np.asarray(period_prices, dtype=float)
    if periods_per_hour <= 1:
        return values
    n_hours = len(values) // periods_per_hour
    return values[: n_hours * periods_per_hour].reshape(n_hours, periods_per_hour).mean(axis=1)


class _Market:
    """Clearing state for one delivery day (coupled MI or split ES/PT)."""

    def __init__(
        self,
        offers: dict[str, Offer],
        periods: int,
        layout: str,
        split: dict[int, bool],
        exchange: dict[int, dict[str, tuple[float, float]]],
        duration: float,
    ) -> None:
        self.offers = offers
        self.periods = periods
        self.layout = layout
        self.split = split
        self.exchange = exchange
        self.duration = duration
        self.mic_units: dict[str, Offer] = {}
        self.fixed0_mic: set[str] = set()
        self.blocks: dict[tuple[str, int], dict[str, Any]] = {}
        self.mic_simple: dict[str, dict[int, list[tuple[float, float]]]] = collections.defaultdict(dict)
        self.offer_zone: dict[str, str] = {}
        base: dict[tuple[int, str, str], dict[float, float]] = collections.defaultdict(
            lambda: collections.defaultdict(float)
        )
        for uid, offer in offers.items():
            zone = "PT" if offer.country == "2" else "ES"
            self.offer_zone[uid] = zone
            if layout == "2024":
                is_mic = offer.fixed > 0 or offer.variable > 0
            else:
                is_mic = offer.fixed > 0 or any(row.x1 != 0.0 for row in offer.rows)
            if layout != "2024" and is_mic and offer.fixed == 0:
                # Compact header does not publish the variable term for these
                # conditional offers; they are kept out of the normal curve
                # (measured accepted sets match when they are excluded).
                self.fixed0_mic.add(uid)
            for row in offer.rows:
                p = row.period
                if p < 1 or p > periods:
                    continue
                if row.block == 0:
                    if is_mic:
                        self.mic_simple[uid].setdefault(p, []).append((row.price, row.qty))
                    else:
                        zones = ["MI"] if not split[p] else [zone]
                        for z in zones:
                            base[(p, z, offer.side)][row.price] += row.qty
                else:
                    key = (uid, row.block)
                    block = self.blocks.setdefault(
                        key,
                        {
                            "byp": collections.defaultdict(list),
                            "side": offer.side,
                            "H": row.indivisible,
                            "zone": zone,
                            "entries": [],
                        },
                    )
                    block["entries"].append((p, row.price, row.qty))
                    block["byp"][p].append((row.price, row.qty))
            if is_mic and uid not in self.fixed0_mic:
                self.mic_units[uid] = offer
        self.base: dict[tuple[int, str, str], dict[float, float]] = {}
        for key, prices in base.items():
            cleaned = {pr: q for pr, q in prices.items() if q > 1e-12}
            if cleaned:
                self.base[key] = cleaned
        self.period_zones = {p: (["ES", "PT"] if split[p] else ["MI"]) for p in range(1, periods + 1)}

    def clear(
        self,
        active_mic: set[str],
        active_blocks: set[tuple[str, int]],
        need_match: bool = True,
    ) -> tuple[
        list[float],
        list[float],
        dict[str, dict[int, float]] | None,
        dict[str, dict[int, float]] | None,
    ]:
        periods = self.periods
        duration = self.duration
        prices_es = [float("nan")] * (periods + 1)
        prices_pt = [float("nan")] * (periods + 1)
        mic_match = collections.defaultdict(lambda: collections.defaultdict(float)) if need_match else None
        mic_cost = collections.defaultdict(lambda: collections.defaultdict(float)) if need_match else None
        for p in range(1, periods + 1):
            for z in self.period_zones[p]:
                sup: dict[float, float] = {}
                dem: dict[float, float] = {}
                for pr, q in self.base.get((p, z, "sale"), {}).items():
                    sup[pr] = q
                for pr, q in self.base.get((p, z, "purchase"), {}).items():
                    dem[pr] = q
                for uid in active_mic:
                    if z != "MI" and self.offer_zone[uid] != z:
                        continue
                    offer = self.offers[uid]
                    segs = self.mic_simple.get(uid, {}).get(p)
                    if not segs:
                        continue
                    target = sup if offer.side == "sale" else dem
                    for pr, q in segs:
                        target[pr] = target.get(pr, 0.0) + q
                for key in active_blocks:
                    block = self.blocks[key]
                    if z != "MI" and block["zone"] != z:
                        continue
                    items = block["byp"].get(p)
                    if items:
                        target = sup if block["side"] == "sale" else dem
                        price = -1e9 if block["side"] == "sale" else 1e9
                        target[price] = target.get(price, 0.0) + sum(q for _, q in items)
                ex = self.exchange.get(p, {}).get(z)
                if ex:
                    imp, exp = ex
                    if imp > 0:
                        sup[-500.0] = sup.get(-500.0, 0.0) + imp
                    if exp > 0:
                        dem[1500.0] = dem.get(1500.0, 0.0) + exp
                if not sup or not dem:
                    if z in ("ES", "MI"):
                        prices_es[p] = float("nan")
                    if z in ("PT", "MI"):
                        prices_pt[p] = float("nan")
                    continue
                price_levels = sorted(set(sup) | set(dem))
                demand_levels = sorted(dem)
                di = 0
                demand_total = sum(dem.values())
                supply_total = 0.0
                best_qty = 0.0
                best_price = float("nan")
                scale = max(1.0, demand_total, sum(sup.values()))
                tol = 1e-9 * scale
                for pr in price_levels:
                    while di < len(demand_levels) and demand_levels[di] < pr:
                        demand_total -= dem[demand_levels[di]]
                        di += 1
                    supply_total += sup.get(pr, 0.0)
                    matched = supply_total if supply_total < demand_total else demand_total
                    if matched > best_qty + tol:
                        best_qty = matched
                        best_price = pr
                if z in ("ES", "MI"):
                    prices_es[p] = best_price
                if z in ("PT", "MI"):
                    prices_pt[p] = best_price
                if not need_match or not math.isfinite(best_price):
                    continue
                for side in ("sale", "purchase"):
                    base_items = self.base.get((p, z, side), {})
                    if side == "sale":
                        inf_base = sum(q for pr, q in base_items.items() if pr < best_price - 1e-9)
                        at_base = sum(q for pr, q in base_items.items() if abs(pr - best_price) < 1e-9)
                        blk_inf = 0.0
                        for key in active_blocks:
                            block = self.blocks[key]
                            if block["side"] != "sale":
                                continue
                            if z != "MI" and block["zone"] != z:
                                continue
                            items = block["byp"].get(p)
                            if items:
                                blk_inf += sum(q for _, q in items)
                        ex_imp = ex[0] if ex else 0.0
                        ex_inf = ex_imp if ex_imp > 0 and -500.0 < best_price - 1e-9 else 0.0
                        mic_inf: list[tuple[str, float, float]] = []
                        mic_at: list[tuple[str, float, float]] = []
                        for uid in active_mic:
                            if z != "MI" and self.offer_zone[uid] != z:
                                continue
                            offer = self.offers[uid]
                            if offer.side != "sale":
                                continue
                            segs = self.mic_simple.get(uid, {}).get(p)
                            if not segs:
                                continue
                            for pr, q in segs:
                                if pr < best_price - 1e-9:
                                    mic_inf.append((uid, pr, q))
                                elif abs(pr - best_price) < 1e-9:
                                    mic_at.append((uid, pr, q))
                        mic_inf_q = sum(q for _, _, q in mic_inf)
                        rem = max(
                            0.0,
                            best_qty - (inf_base + blk_inf + ex_inf + mic_inf_q),
                        )
                        total_at = at_base + sum(q for _, _, q in mic_at)
                        for uid, pr, q in mic_inf:
                            mic_match[uid][p] += q
                            mic_cost[uid][p] += pr * q
                        if total_at > 0 and rem > 0:
                            share = rem / total_at
                            for uid, pr, q in mic_at:
                                mq = q if share >= 1 else q * share
                                mic_match[uid][p] += mq
                                mic_cost[uid][p] += pr * mq
                    else:
                        inf_base = sum(q for pr, q in base_items.items() if pr > best_price + 1e-9)
                        at_base = sum(q for pr, q in base_items.items() if abs(pr - best_price) < 1e-9)
                        blk_inf = 0.0
                        for key in active_blocks:
                            block = self.blocks[key]
                            if block["side"] != "purchase":
                                continue
                            if z != "MI" and block["zone"] != z:
                                continue
                            items = block["byp"].get(p)
                            if items:
                                blk_inf += sum(q for _, q in items)
                        ex_exp = ex[1] if ex else 0.0
                        ex_inf = ex_exp if ex_exp > 0 and 1500.0 > best_price + 1e-9 else 0.0
                        mic_inf = []
                        mic_at = []
                        for uid in active_mic:
                            if z != "MI" and self.offer_zone[uid] != z:
                                continue
                            offer = self.offers[uid]
                            if offer.side != "purchase":
                                continue
                            segs = self.mic_simple.get(uid, {}).get(p)
                            if not segs:
                                continue
                            for pr, q in segs:
                                if pr > best_price + 1e-9:
                                    mic_inf.append((uid, pr, q))
                                elif abs(pr - best_price) < 1e-9:
                                    mic_at.append((uid, pr, q))
                        mic_inf_q = sum(q for _, _, q in mic_inf)
                        rem = max(
                            0.0,
                            best_qty - (inf_base + blk_inf + ex_inf + mic_inf_q),
                        )
                        total_at = at_base + sum(q for _, _, q in mic_at)
                        for uid, pr, q in mic_inf:
                            mic_match[uid][p] += q
                            mic_cost[uid][p] += pr * q
                        if total_at > 0 and rem > 0:
                            share = rem / total_at
                            for uid, pr, q in mic_at:
                                mq = q if share >= 1 else q * share
                                mic_match[uid][p] += mq
                                mic_cost[uid][p] += pr * mq
        del duration
        return prices_es, prices_pt, mic_match, mic_cost

    def price_for_offer(self, prices_es: list[float], prices_pt: list[float], uid: str) -> list[float]:
        return prices_pt if self.offer_zone[uid] == "PT" else prices_es

    def block_profit(
        self,
        prices_es: list[float],
        prices_pt: list[float],
        key: tuple[str, int],
    ) -> float:
        block = self.blocks[key]
        prices = prices_pt if block["zone"] == "PT" else prices_es
        profit = 0.0
        for p, pr, q in block["entries"]:
            if math.isfinite(prices[p]):
                profit += (prices[p] - pr) * q * self.duration
        return profit

    def equilibrate_blocks(
        self,
        active_mic: set[str],
        active_blocks: set[tuple[str, int]] | None = None,
    ) -> tuple[set[tuple[str, int]], list[float], list[float]]:
        blocks = set(active_blocks or ())
        tabu: set[tuple[str, int]] = set()
        prices_es = [float("nan")] * (self.periods + 1)
        prices_pt = [float("nan")] * (self.periods + 1)
        for _ in range(300):
            prices_es, prices_pt, _, _ = self.clear(active_mic, blocks, need_match=False)
            profits = {key: self.block_profit(prices_es, prices_pt, key) for key in self.blocks}
            negative = [key for key in blocks if profits[key] < -1e-7]
            if negative:
                worst = min(negative, key=lambda key: profits[key])
                blocks.remove(worst)
                tabu.add(worst)
                continue
            positive = [key for key in profits if key not in blocks and profits[key] > 1e-7 and key not in tabu]
            if positive:
                best = max(positive, key=lambda key: profits[key])
                blocks.add(best)
                continue
            return blocks, prices_es, prices_pt
        return blocks, prices_es, prices_pt


@dataclass
class DayResult:
    day: date
    variant: str
    layout: str
    periods: int
    prices: pd.Series  # Spanish hourly prices, UTC hour-beginning index
    period_prices: np.ndarray  # Spanish period prices (1..periods)
    split_hours: pd.Series  # bool per hour (any split quarter in that hour)
    rejected: list[str]
    accepted_mic: list[str]
    accepted_blocks: list[tuple[str, int]]


def simulate_offers(
    offers: dict[str, Offer],
    *,
    day: date | datetime | str,
    layout: str = "2025",
    periods: int | None = None,
    split: dict[int, bool] | None = None,
    exchange: dict[int, dict[str, tuple[float, float]]] | None = None,
    variant: str = "b",
) -> DayResult:
    """Run the full day-ahead clearing simulation for a set of parsed offers.

    ``exchange`` maps period -> zone (``MI``/``ES``/``PT``) -> ``(import_supply,
    export_demand)``.  With ``variant="a"`` the French border flows (already
    absent from ``exchange`` in the usual caller) are ignored; the caller is
    responsible for omitting them.  This low-level entry point is hermetic and
    is what the unit tests exercise.
    """
    d = _as_date(day)
    if periods is None:
        periods = 96 if d >= date(2025, 10, 1) else 24
    if split is None:
        split = {p: False for p in range(1, periods + 1)}
    if exchange is None:
        exchange = {}
    duration = 0.25 if periods == 96 else 1.0
    market = _Market(offers, periods, layout, split, exchange, duration)
    active_mic = set(market.mic_units)
    active_blocks: set[tuple[str, int]] = set()
    rejected: list[str] = []
    period_prices_es = np.full(periods, np.nan)
    period_prices_pt = np.full(periods, np.nan)
    for _ in range(100):
        active_blocks, prices_es, prices_pt = market.equilibrate_blocks(active_mic, active_blocks)
        prices_es, prices_pt, mic_match, mic_cost = market.clear(active_mic, active_blocks)
        deficits: dict[str, float] = {}
        for uid in active_mic:
            offer = offers[uid]
            prices = market.price_for_offer(prices_es, prices_pt, uid)
            matched = mic_match.get(uid, {}) if mic_match else {}
            costs = mic_cost.get(uid, {}) if mic_cost else {}
            energy = sum(q for _, q in matched.items()) * duration
            revenue = sum(prices[p] * q for p, q in matched.items()) * duration
            bid_cost = sum(q for _, q in costs.items()) * duration
            if layout == "2024":
                profit = revenue
                need = offer.fixed + offer.variable * energy
            else:
                profit = revenue - bid_cost
                need = offer.fixed
            if profit < need - 1e-6:
                deficits[uid] = need - profit
        if not deficits:
            break
        worst = max(deficits, key=deficits.get)
        active_mic.remove(worst)
        rejected.append(worst)
    prices_es, prices_pt, _, _ = market.clear(active_mic, active_blocks, need_match=False)
    period_prices_es = np.asarray(prices_es[1:], dtype=float)
    period_prices_pt = np.asarray(prices_pt[1:], dtype=float)
    del period_prices_pt
    periods_per_hour = 4 if periods == 96 else 1
    hourly = hourly_prices(period_prices_es, periods_per_hour)
    if periods_per_hour == 4:
        split_hours_arr = np.array([any(split[h * 4 + q] for q in range(1, 5)) for h in range(periods // 4)])
    else:
        split_hours_arr = np.array([split[p] for p in range(1, periods + 1)])
    index = _local_day_hour_index(d, len(hourly))
    return DayResult(
        day=d,
        variant=variant,
        layout=layout,
        periods=periods,
        prices=pd.Series(hourly, index=index, name="price"),
        period_prices=period_prices_es,
        split_hours=pd.Series(split_hours_arr, index=index, name="split"),
        rejected=rejected,
        accepted_mic=sorted(active_mic),
        accepted_blocks=sorted(active_blocks),
    )


def clear_day(
    day: date | datetime | str,
    *,
    variant: str = "b",
    cab_raw: bytes | str | None = None,
    det_raw: bytes | str | None = None,
    cap_raw: bytes | str | None = None,
    curve_raw: bytes | str | None = None,
    cache_dir: Path | str = CACHE_DIR,
) -> DayResult:
    """Load (or download/cache) one day's files and run the clearing simulation."""
    d = _as_date(day)
    if cab_raw is None or det_raw is None:
        cab_path, det_path, layout = fetch_bid_day(d, cache_dir)
        cab_raw = cab_raw if cab_raw is not None else cab_path.read_bytes()
        det_raw = det_raw if det_raw is not None else det_path.read_bytes()
    else:
        offers_probe, layout = parse_cab(cab_raw)
        del offers_probe
    offers, layout = parse_bid_files(cab_raw, det_raw)
    periods = 96 if d >= date(2025, 10, 1) else 24
    if cap_raw is None:
        cap_raw = fetch_interconnection(d, cache_dir)
    if curve_raw is None:
        curve_raw = fetch_curve(d, cache_dir)
    split = parse_split_periods(curve_raw, periods)
    flows = parse_interconnection(cap_raw, periods)
    exchange: dict[int, dict[str, tuple[float, float]]] = {}
    for p in range(1, periods + 1):
        imp2, exp2 = flows[p]["b2"]
        imp3, exp3 = flows[p]["b3"]
        if variant == "a":
            imp3 = exp3 = 0.0
        if not split[p]:
            exchange[p] = {"MI": (imp3, exp3)}
        else:
            exchange[p] = {
                "ES": (imp3 + imp2, exp3 + exp2),
                "PT": (exp2, imp2),
            }
    return simulate_offers(
        offers,
        day=d,
        layout=layout,
        periods=periods,
        split=split,
        exchange=exchange,
        variant=variant,
    )


def _main(argv: list[str] | None = None) -> None:  # pragma: no cover - CLI helper
    parser = argparse.ArgumentParser(description="Run OMIE clearing simulation for selected days")
    parser.add_argument("days", nargs="+", help="delivery days YYYY-MM-DD")
    parser.add_argument("--cache", default=str(CACHE_DIR))
    parser.add_argument("--variant", choices=("a", "b"), default="b")
    parser.add_argument("--offered", action="store_true", help="also print offered baseline")
    args = parser.parse_args(argv)
    for day_str in args.days:
        started = time.perf_counter()
        result = clear_day(day_str, variant=args.variant, cache_dir=args.cache)
        elapsed = time.perf_counter() - started
        print(f"{result.day.isoformat()} {result.layout} {result.periods} {elapsed:.2f}s")
        print(result.prices)


if __name__ == "__main__":  # pragma: no cover
    _main()
