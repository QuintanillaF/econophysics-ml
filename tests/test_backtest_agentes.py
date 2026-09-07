"""Tests del backtest del sistema de agentes.

Propiedades, no snapshots: que corra sin look-ahead, que la curva de capital sea
coherente, y que las métricas y el Deflated Sharpe salgan finitos.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest_agentes import _contextos, backtest_agentes, resumen_backtest


@pytest.fixture(scope="module")
def ohlcv() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 900
    r = rng.normal(0.0003, 0.02, n)
    close = 100 * np.exp(np.cumsum(r))
    idx = pd.bdate_range("2021-01-01", periods=n, name="timestamp")
    return pd.DataFrame(
        {"open": close, "high": close * 1.01, "low": close * 0.99,
         "close": close, "volume": rng.lognormal(12, 0.4, n)},
        index=idx,
    )


def test_contextos_sin_lookahead(ohlcv):
    """El contexto en la barra i solo puede depender de datos hasta i."""
    full = _contextos(ohlcv)
    corte = 600
    parcial = _contextos(ohlcv.iloc[:corte])
    comun = full.index.intersection(parcial.index)
    comun = comun[comun < ohlcv.index[corte - 20]]  # descartar el borde
    assert len(comun) > 100
    for col in ("hurst", "rsi", "bb", "vol"):
        np.testing.assert_allclose(
            full.loc[comun, col].to_numpy(),
            parcial.loc[comun, col].to_numpy(),
            rtol=1e-6, atol=1e-8,
        )


def test_backtest_corre_y_curva_es_coherente(ohlcv):
    res = backtest_agentes(ohlcv, "TEST", costo_pct=0.0025)
    assert len(res.equity) > 100
    assert (res.equity > 0).all()
    # el primer valor está cerca de 1 (arranca sin posición o con un costo de entrada)
    assert 0.9 < res.equity.iloc[0] <= 1.0
    # cada trade cerrado tiene fechas ordenadas y días >= 0
    for _, t in res.trades.iterrows():
        assert t["salida"] >= t["entrada"]
        assert t["dias"] >= 0


def test_costo_mas_alto_nunca_mejora(ohlcv):
    barato = backtest_agentes(ohlcv, "TEST", costo_pct=0.0005).equity.iloc[-1]
    caro = backtest_agentes(ohlcv, "TEST", costo_pct=0.0060).equity.iloc[-1]
    assert caro <= barato + 1e-9


def test_resumen_metricas_finitas(ohlcv):
    res = backtest_agentes(ohlcv, "TEST")
    m = resumen_backtest(res)
    for k in ("cagr_pct", "sharpe", "max_drawdown_pct", "hit_rate_pct"):
        assert np.isfinite(m[k])
    d = m["deflated_sharpe"]
    assert 0.0 <= d["dsr"] <= 1.0
    assert d["verdict"] in ("credible", "inconclusive", "likely overfit")
