"""Hermetic tests for omie.xmodel and omie.xdata (synthetic data, no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from omie import data as od
from omie import model, xdata, xmodel
from omie.curves import cross
from test_omie_data import _corrupt_unavailable

# --------------------------------------------------------------------------- samples


def _curve_text(day: str, periods: list[tuple[str, str, str, str]]) -> str:
    header = (
        "OMIE - Mercado de electricidad;;;" + day + ";Mercado diario;;;;\n\n"
        "Periodo;Fecha;Pais;Unidad;Tipo Oferta;Energia Compra/Venta;Precio Compra/Venta;"
        "Ofertada (O)/Casada (C);Tipologia de Oferta;\n"
    )
    lines = [f"{p};{day};MI;;{side};{qty};{price};O;S;" for p, side, qty, price in periods]
    return header + "\n".join(lines) + "\n"


def test_parse_curve_classes_quarters_average_and_nearest_edge() -> None:
    raw = _curve_text(
        "01/10/2025",
        [
            ("H1Q1", "V", "1,0", "47,00"),
            ("H1Q2", "V", "2,0", "47,00"),
            ("H1Q3", "V", "3,0", "47,00"),
            ("H1Q4", "V", "4,0", "47,00"),
            ("H1Q1", "C", "8,0", "60,00"),
        ],
    )
    frame = xdata.parse_curve_classes(raw, "2025-10-01")
    sale = frame[(frame["hour"] == 0) & (frame["side"] == "sale")]
    # 47 is nearest to the 45 class (distance 2 vs 5 to 50); quantities average 2.5.
    row = sale[np.isclose(sale["price"], 45.0)]
    assert len(row) == 1
    assert row["quantity"].iloc[0] == pytest.approx(2.5)
    # Offer prices are reduced by nearest edge; 60 maps to 60.
    purchase = frame[(frame["hour"] == 0) & (frame["side"] == "purchase")]
    assert purchase["price"].iloc[0] == pytest.approx(60.0)


def test_parse_curve_classes_handles_23_and_25_hour_days() -> None:
    # Spring-forward day: 23 hourly periods, clock hour 02 may be absent (hours 0..22);
    # the parser then interpolates hour 2 from hours 1 and 3.
    rows23 = [(str(h), "V", "10,0", "20,00") for h in range(1, 24)]
    # Use the actual sequential clock mapping: 23 hourly periods cover 24 clock hours
    # except local clock hour 2; sequential period 3 is clock hour 3.
    raw = _curve_text("30/03/2025", rows23)
    frame23 = xdata.parse_curve_classes(raw, "2025-03-30")
    sale23 = frame23[frame23["side"] == "sale"]
    assert sale23["hour"].nunique() == 24
    assert sale23[sale23["hour"] == 2]["quantity"].iloc[0] == pytest.approx(10.0)

    # Fall-back day: 25 hourly periods, clock hour 2 repeated; the two hours average.
    rows25 = [(str(h), "V", f"{h},0", "20,00") for h in range(1, 26)]
    raw25 = _curve_text("27/10/2024", rows25)
    frame25 = xdata.parse_curve_classes(raw25, "2024-10-27")
    sale25 = frame25[frame25["side"] == "sale"]
    assert sale25["hour"].nunique() == 24
    # Sequential periods 3 and 4 (1-based) both fall on clock hour 2: mean (3+4)/2.
    assert sale25[sale25["hour"] == 2]["quantity"].iloc[0] == pytest.approx(3.5)


def test_parse_exchange_hourly_quarters() -> None:
    raw = (
        "OMIE - Mercado de electricidad;;15/12/2026;Capacidad y ocupacion (MW B.C.);;;\n\n"
        "Periodo;Fecha;Frontera;Capacidad importacion;Ocupacion Importacion;Capacidad libre de importacion;"
        "Capacidad exportacion;Ocupacion exportacion;Capacidad libre de exportacion;\n"
        "H1Q1;15/12/2026;2;-1000;-400;-600;1000;0;1000;\n"
        "H1Q2;15/12/2026;2;-1000;-400;-600;1000;0;1000;\n"
        "H1Q3;15/12/2026;2;-1000;-400;-600;1000;0;1000;\n"
        "H1Q4;15/12/2026;2;-1000;-400;-600;1000;0;1000;\n"
        "H1Q1;15/12/2026;3;-1500;0;-1500;1500;1000;500;\n"
        "H1Q2;15/12/2026;3;-1500;0;-1500;1500;1000;500;\n"
        "H1Q3;15/12/2026;3;-1500;0;-1500;1500;1000;500;\n"
        "H1Q4;15/12/2026;3;-1500;0;-1500;1500;1000;500;\n"
    )
    frame = xdata.parse_exchange_hourly(raw, "2026-12-15")
    row = frame[frame["hour"] == 0].iloc[0]
    assert row["imp_pt"] == pytest.approx(400.0)
    assert row["exp_pt"] == pytest.approx(0.0)
    assert row["imp_fr"] == pytest.approx(0.0)
    assert row["exp_fr"] == pytest.approx(1000.0)


def test_cross_curves_matches_scalar_cross_with_exchange() -> None:
    edges = np.asarray(xdata.EDGES, dtype=float)
    sale = np.zeros(len(edges))
    purchase = np.zeros(len(edges))
    sale[np.where(edges == 20.0)[0][0]] = 50.0
    sale[np.where(edges == 30.0)[0][0]] = 50.0
    purchase[np.where(edges == 25.0)[0][0]] = 10.0
    purchase[np.where(edges == 15.0)[0][0]] = 10.0
    imp = 5.0
    exp = 20.0
    got = xmodel.cross_curves(sale[None, :], purchase[None, :], np.array([imp]), np.array([exp]))[0]
    sale_dict = {float(p): float(q) for p, q in zip(edges, sale, strict=True) if q > 0}
    pur_dict = {float(p): float(q) for p, q in zip(edges, purchase, strict=True) if q > 0}
    sale_dict[xmodel.IMPORT_PRICE] = sale_dict.get(xmodel.IMPORT_PRICE, 0.0) + imp
    pur_dict[xmodel.EXPORT_PRICE] = pur_dict.get(xmodel.EXPORT_PRICE, 0.0) + exp
    assert got == pytest.approx(cross(sale_dict, pur_dict))


# --------------------------------------------------------------------------- synthetic tables


def _synthetic_tables():
    rng = np.random.default_rng(7)
    local_start = pd.Timestamp("2022-06-01", tz=od.TZ)
    local_end = pd.Timestamp("2024-03-15", tz=od.TZ)
    utc = pd.date_range(local_start.tz_convert("UTC"), local_end.tz_convert("UTC"), freq="1h", inclusive="left")
    hours = np.arange(len(utc))
    vals = 60 + 25 * np.sin(hours / 24 * 2 * np.pi) + 8 * np.sin(hours / (24 * 7) * 2 * np.pi)
    prices = pd.Series(vals + rng.normal(0, 2, len(utc)), index=utc, name="price")
    prices.index.name = "time"
    cols = {}
    for var in od.WEATHER_VARS:
        for agg in od.AGGS_BY_VAR[var]:
            base = rng.normal(0, 1, len(utc))
            for lead in range(1, 7):
                cols[od.prev_col(var, agg, lead)] = base + 0.01 * lead + hours * 1e-6
            cols[od.hist_col(var, agg)] = base - 5.0
    weather = pd.DataFrame(cols, index=utc)
    weather.index.name = "time"
    days = pd.date_range("2023-01-01", "2024-03-15", freq="D")
    rows = []
    ex_rows = []
    sel_edges = [-500.0, 0.0, 20.0, 50.0, 100.0, 1500.0]
    for i, d in enumerate(days):
        for h in range(24):
            for side in ("sale", "purchase"):
                for p in sel_edges:
                    q = 100 + 20 * np.sin((i % 7) / 7 * 2 * np.pi + h / 24 * 2 * np.pi) + rng.normal(0, 5)
                    if q > 0:
                        rows.append((d.date(), h, side, p, float(q)))
            imp = max(0.0, 500 + 100 * np.sin(h / 24 * 2 * np.pi))
            exp = max(0.0, 200 - 100 * np.sin(h / 24 * 2 * np.pi))
            ex_rows.append((d.date(), h, float(imp), float(exp), 0.0, 0.0))
    curves = pd.DataFrame(rows, columns=["date", "hour", "side", "price", "quantity"])
    exchange = pd.DataFrame(ex_rows, columns=["date", "hour", "imp_fr", "exp_fr", "imp_pt", "exp_pt"])
    return prices, weather, curves, exchange


def _corrupt_after(prices, weather, curves, exchange, origin: pd.Timestamp):
    origin = pd.Timestamp(origin).normalize()
    empty_omip = pd.DataFrame(
        {
            "settle": pd.Series(dtype="float64"),
            "session": pd.Series(dtype="datetime64[ns]"),
            "volume": pd.Series(dtype="float64"),
        }
    )
    cp, cw, _ = _corrupt_unavailable(prices, weather, empty_omip, origin, list(range(1, 8)))
    issue = origin.tz_localize(od.TZ).tz_convert("UTC") + pd.Timedelta(hours=9, minutes=30)
    for col in cw.columns:
        if col.startswith("hist__"):
            # Only values valid after the issue are corrupted; past historical short-lead
            # forecasts remain available to the fit.
            cw[col] = weather[col]
            cw.loc[cw.index >= issue, col] = 77777.0
    cc = curves.copy()
    bad_day = pd.to_datetime(cc["date"]) > origin
    cc.loc[bad_day, "quantity"] = 99999.0
    cc.loc[bad_day, "price"] = 1234.5
    ce = exchange.copy()
    bad_ex = pd.to_datetime(ce["date"]) > origin
    ce.loc[bad_ex, ["imp_fr", "exp_fr", "imp_pt", "exp_pt"]] = 99999.0
    return cp, cw, cc, ce


def test_xmodel_features_and_forecast_vintage_exact() -> None:
    prices, weather, curves, exchange = _synthetic_tables()
    origins = pd.date_range("2023-01-01", "2024-02-18", freq="D")
    kwargs = dict(alpha=30.0, train_days=365, min_train=60)
    base_features = xmodel.build_features(prices, weather, curves, exchange, origins, **kwargs)
    assert set(["origin", "lead", "hour", *xmodel.EXTRA_COLUMNS]) <= set(base_features.columns)
    assert len(base_features) > 0
    assert base_features["xmodel_price"].notna().any()

    for origin in (pd.Timestamp("2024-02-04"), pd.Timestamp("2024-02-18")):
        assert origin.day_of_week == 6
        cp, cw, cc, ce = _corrupt_after(prices, weather, curves, exchange, origin)
        corrupt_features = xmodel.build_features(cp, cw, cc, ce, origins, **kwargs)
        base_sub = base_features[pd.to_datetime(base_features["origin"]) <= origin].reset_index(drop=True)
        corrupt_sub = corrupt_features[pd.to_datetime(corrupt_features["origin"]) <= origin].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            base_sub,
            corrupt_sub,
            check_exact=True,
        )
        fkwargs = dict(
            start="2023-01-01",
            windows={"8w": 56, "12w": 84},
            alphas=(10.0,),
            transforms=("raw", "asinh"),
        )
        base_fc = model.forecast_issue(origin, prices, weather, pd.DataFrame(), extra_features=base_sub, **fkwargs)
        corrupt_fc = model.forecast_issue(origin, cp, cw, pd.DataFrame(), extra_features=corrupt_sub, **fkwargs)
        assert set(base_fc) == set(corrupt_fc)
        for key in base_fc:
            np.testing.assert_array_equal(base_fc[key], corrupt_fc[key])
