from __future__ import annotations

import math

import pandas as pd
import pytest

from omie.clearing import BidRow, Offer, hourly_prices, simulate_offers
from omie.curves import aggregate, cross, parse, reduce

OLD_SAMPLE = (
    "OMIE - Mercado de electricidad;Fecha Emisión :02/01/2023 - 12:59;;03/01/2023;Mercado diario;;;;\n"
    "\n"
    "Hora;Fecha;Pais;Unidad;Tipo Oferta;Energía Compra/Venta;Precio Compra/Venta;"
    "Ofertada (O)/Casada (C);\n"
    "1;03/01/2023;MI;;V;10,0;50,00;O;\n"
    "1;03/01/2023;MI;;V;5,5;1.000,50;C;\n"
    "1;03/01/2023;MX;;C;2,5;-5,00;O;\n"
    "1;03/01/2023;ES;;C;2,5;-5,00;O;\n"
    ";;;;;;;;\n"
)

NEW_SAMPLE = (
    "OMIE - Mercado de electricidad;Fecha Emisión :14/01/2026 - 13:47;;15/01/2026;Mercado diario;;;;\n"
    "\n"
    "Periodo;Fecha;Pais;Unidad;Tipo Oferta;Potencia Compra/Venta;Precio Compra/Venta;"
    "Ofertada (O)/Casada (C);Tipología de Oferta;\n"
    "H2Q3;15/01/2026;MI;;C;3,0;1.500,00;O;S;\n"
    "H2Q3;15/01/2026;MI;;V;4,0;10,00;C;C02;\n"
    "H2Q3;15/01/2026;PT;;V;1,0;10,00;O;S;\n"
    "H1Q1;15/01/2026;MI;;V;4,0;20,00;O;S;\n"
    "H1Q2;15/01/2026;MI;;V;8,0;20,00;O;S;\n"
    "H1Q3;15/01/2026;MI;;V;12,0;20,00;O;S;\n"
    "H1Q4;15/01/2026;MI;;V;16,0;20,00;O;S;\n"
    ";;;;;;;;;;\n"
)


def test_parse_hourly_old_format() -> None:
    frame = parse(OLD_SAMPLE.encode("latin-1"))
    assert list(frame.columns) == [
        "hour",
        "quarter",
        "country",
        "side",
        "status",
        "kind",
        "quantity",
        "price",
    ]
    assert len(frame) == 4
    assert set(frame["hour"]) == {1}
    assert set(frame["quarter"]) == {0}
    assert set(frame["kind"]) == {"S"}
    first = frame.iloc[0]
    assert first["side"] == "sale"
    assert first["status"] == "offered"
    assert first["quantity"] == pytest.approx(10.0)
    assert first["price"] == pytest.approx(50.0)
    assert frame.iloc[1]["price"] == pytest.approx(1000.5)
    assert frame.iloc[1]["status"] == "matched"
    assert frame.iloc[2]["price"] == pytest.approx(-5.0)


def test_parse_quarter_hour_new_format() -> None:
    frame = parse(NEW_SAMPLE.encode("utf-8"))
    assert len(frame) == 7
    quarter = frame[frame["hour"] == 2].iloc[0]
    assert quarter["quarter"] == 3
    assert quarter["side"] == "purchase"
    assert quarter["status"] == "offered"
    assert quarter["kind"] == "S"
    assert quarter["quantity"] == pytest.approx(3.0)
    complex_sale = frame[(frame["hour"] == 2) & (frame["side"] == "sale") & (frame["country"] == "MI")].iloc[0]
    assert complex_sale["kind"] == "C02"
    assert complex_sale["status"] == "matched"
    assert set(frame[frame["country"] == "PT"]["side"]) == {"sale"}

    offered_es = aggregate(frame, status="offered", country="ES")
    # The Portuguese-only bid is excluded from the Spanish curve.
    assert len(offered_es) == 5
    assert not (offered_es["price"] == 10.0).any()
    hourly = aggregate(frame, status="offered", country="ES", hourly=True)
    row = hourly[(hourly["hour"] == 1) & (hourly["price"] == 20.0)].iloc[0]
    assert row["quarter"] == 0
    assert row["quantity"] == pytest.approx((4 + 8 + 12 + 16) / 4)


def test_cross_step_curves() -> None:
    # Supply steps up, demand requires 7 MWh at 25 EUR/MWh: marginal sale bid is 20.
    assert cross({10.0: 5.0, 20.0: 5.0}, {25.0: 7.0}) == pytest.approx(20.0)
    # Flat plateau with excess demand clears at the lowest accepted sale price.
    assert cross({-20.0: 3.0}, {-15.0: 4.0}) == pytest.approx(-20.0)
    # Equal prices (tie) clear at that price.
    assert cross({10.0: 5.0, 20.0: 5.0}, {20.0: 5.0, 30.0: 5.0}) == pytest.approx(20.0)
    assert cross({100.0: 2.0}, {100.0: 2.0}) == pytest.approx(100.0)
    # Duplicate prices are summed.
    assert cross([(10.0, 5.0), (10.0, 5.0)], [(15.0, 10.0)]) == pytest.approx(10.0)
    # Negative prices.
    assert cross({-30.0: 5.0}, {-20.0: 5.0}) == pytest.approx(-30.0)


def test_cross_no_crossing() -> None:
    assert math.isnan(cross({100.0: 1.0}, {50.0: 1.0}))
    assert math.isnan(cross({}, {10.0: 1.0}))
    assert math.isnan(cross({10.0: 1.0}, {}))


def test_reduce_then_cross_within_tolerance() -> None:
    sale = {10.5: 5.0, 20.5: 5.0}
    purchase = {25.0: 12.0}
    edges = [0.0, 10.0, 20.0, 30.0, 40.0]
    exact = cross(sale, purchase)
    reduced = cross(reduce(sale, edges), reduce(purchase, edges))
    assert abs(reduced - exact) <= 1.0
    assert reduce(sale, edges).sum() == pytest.approx(sum(sale.values()))
    # Exact edges reproduce the original crossing.
    exact_edges = [-50.0, 0.0, 10.5, 20.5, 25.0, 30.0, 50.0]
    assert cross(reduce(sale, exact_edges), reduce(purchase, exact_edges)) == pytest.approx(exact)


def test_reduce_handles_negative_and_zero_edges() -> None:
    curve = pd.Series({-10.0: 2.0, -4.0: 3.0, 0.0: 5.0, 12.0: 1.0})
    edges = [-50.0, -10.0, 0.0, 10.0, 50.0]
    reduced = reduce(curve, edges)
    assert list(reduced.index) == edges
    assert reduced.loc[-10.0] == pytest.approx(2.0)
    assert reduced.loc[0.0] == pytest.approx(8.0)
    assert reduced.loc[10.0] == pytest.approx(1.0)
    assert reduced.sum() == pytest.approx(curve.sum())


def _simple_offer(uid: str, side: str, rows: list[tuple[int, float, float]]) -> Offer:
    return Offer(
        uid=uid,
        name=uid,
        side=side,
        country="1",
        rows=[
            BidRow(period=period, block=0, index=index, indivisible=0, price=price, qty=qty)
            for index, (period, price, qty) in enumerate(rows, start=1)
        ],
    )


def test_mic_rejection_raises_price() -> None:
    # Without the MIC check A would clear at 50; its income (5000 EUR) cannot
    # cover the 10000 EUR fixed term, so A is rejected and the price rises to 80.
    offers = {
        "A": Offer(
            uid="A",
            name="A",
            side="sale",
            country="1",
            fixed=10000.0,
            rows=[BidRow(period=1, block=0, index=1, indivisible=0, price=10.0, qty=100.0)],
        ),
        "B": _simple_offer("B", "sale", [(1, 50.0, 100.0)]),
        "C": _simple_offer("C", "sale", [(1, 80.0, 100.0)]),
        "D": _simple_offer("D", "purchase", [(1, 100.0, 150.0)]),
    }
    result = simulate_offers(
        offers,
        day="2026-01-15",
        layout="2025",
        periods=1,
        split={1: False},
        exchange={},
    )
    assert result.rejected == ["A"]
    assert result.period_prices[0] == pytest.approx(80.0)


def test_quarter_hour_prices_average_into_hour() -> None:
    assert list(hourly_prices([10.0, 20.0, 30.0, 40.0], 4)) == pytest.approx([25.0])
    sale = _simple_offer(
        "S",
        "sale",
        [(period, 10.0 * period, 10.0) for period in range(1, 5)],
    )
    demand = _simple_offer(
        "D",
        "purchase",
        [(period, 100.0, 10.0) for period in range(1, 5)],
    )
    result = simulate_offers(
        {"S": sale, "D": demand},
        day="2025-11-01",
        layout="2025",
        periods=96,
        split={p: False for p in range(1, 97)},
        exchange={},
    )
    assert result.period_prices[:4] == pytest.approx([10.0, 20.0, 30.0, 40.0])
    assert result.prices.iloc[0] == pytest.approx(25.0)
    assert result.prices.iloc[1:].isna().all()
