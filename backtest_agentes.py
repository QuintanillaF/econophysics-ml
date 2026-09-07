"""
================================================================
  BACKTEST DEL SISTEMA DE AGENTES  —  ¿tiene edge después de costos?
================================================================

El sistema de agentes (`sistema_agentes.py`) decide y opera, pero nada le
pregunta si alguna vez funcionó. Este módulo lo backtestea de verdad:

- Recorre la historia bar a bar. En cada día reconstruye el `ContextoMercado`
  (Hurst, régimen, RSI, Bollinger, volumen, momentum) usando SOLO datos hasta
  ese día, y corre el MISMO debate Bull/Bear/Risk que usa el bot en vivo.
- Simula una estrategia long-only: COMPRAR entra, VENDER / stop-loss /
  take-profit / tiempo máximo sale. Cada operación paga **comisión + spread +
  slippage** (por defecto 0.25% por lado — realista para una cuenta chica de
  Binance).
- Calcula el equity curve, lo compara con comprar y esperar, y corre los dos
  diagnósticos de López de Prado que ya están en `varengine`:
  **Deflated Sharpe Ratio** y **Probability of Backtest Overfitting** (PBO).

La señal de ML y las "ballenas" no están disponibles históricamente y en el
sistema en vivo tampoco están conectadas al debate base, así que acá van neutras
(señal_ml=0, whales='NEUTRAL') — igual que el `/api/agentes` real.
"""

from __future__ import annotations

import sys
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, ValueError):  # pragma: no cover
    pass

from data_layer import get_data_layer
from sistema_agentes import ContextoMercado, MotorDebate

__all__ = ["backtest_agentes", "resumen_backtest", "pbo_agentes"]


def _bars_por_año(idx: pd.DatetimeIndex) -> float:
    """Barras por año reales (crypto ~365, acciones ~252)."""
    dias = (idx[-1] - idx[0]).days
    return len(idx) / (dias / 365.25) if dias > 30 else 252.0


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).rolling(n).mean()
    dn = (-d.clip(upper=0)).rolling(n).mean()
    return 100 - 100 / (1 + up / (dn + 1e-10))


def _hurst(x: np.ndarray) -> float:
    return get_data_layer()._hurst(x)


def _contextos(df: pd.DataFrame, w_vol: int = 63, w_hurst: int = 63) -> pd.DataFrame:
    """Precalcula todas las columnas del ContextoMercado, bar a bar, sin look-ahead."""
    c = df["close"].astype(float)
    r = np.log(c / c.shift(1))
    # sqrt(252) a propósito: es lo que ve el sistema en vivo (data_layer usa 252
    # también para crypto), y contra ese número están calibrados los umbrales de
    # volatilidad de los agentes.
    vol_ann = r.rolling(w_vol).std() * np.sqrt(252) * 100
    v21 = r.rolling(21).std() * np.sqrt(252)
    v21_med = v21.expanding(min_periods=21).median()
    m20, s20 = c.rolling(20).mean(), c.rolling(20).std()
    bb = (c - (m20 - 2 * s20)) / (4 * s20 + 1e-10) - 0.5
    rsi = _rsi(c)
    vr = (df["volume"] / df["volume"].rolling(20).mean()) if "volume" in df else pd.Series(1.0, index=df.index)

    hurst = pd.Series(np.nan, index=df.index)
    rv = r.values
    for i in range(w_hurst, len(df)):
        hurst.iloc[i] = _hurst(rv[i - w_hurst : i])

    out = pd.DataFrame({
        "close": c,
        "ret_24h": c.pct_change() * 100,
        "ret_7d": c.pct_change(5) * 100,
        "vol": vol_ann,
        "hurst": hurst,
        "regimen": np.where(v21 > v21_med, "ESTRÉS", "CALMA"),
        "rsi": rsi,
        "bb": bb,
        "vr": vr.fillna(1.0),
    })
    return out.dropna()


def _ctx(fila, ticker: str) -> ContextoMercado:
    return ContextoMercado(
        ticker=ticker, precio_actual=float(fila["close"]),
        retorno_1h=float(fila["ret_24h"]) / 24, retorno_24h=float(fila["ret_24h"]),
        retorno_7d=float(fila["ret_7d"]), volatilidad=float(fila["vol"]),
        hurst=float(fila["hurst"]), regimen=str(fila["regimen"]),
        rsi=float(fila["rsi"]), bb_posicion=float(fila["bb"]),
        volumen_ratio=float(fila["vr"]), señal_ml=0, prob_ml=0.5,
        whales_señal="NEUTRAL", whales_detalle="",
    )


@dataclass
class ResultadoBacktest:
    equity: pd.Series          # curva de capital (base 1.0)
    ret_diario: pd.Series      # retorno diario de la estrategia
    trades: pd.DataFrame
    buy_hold: pd.Series


def backtest_agentes(
    df: pd.DataFrame,
    ticker: str = "ACTIVO",
    *,
    costo_pct: float = 0.0025,      # por lado (comisión + spread + slippage)
    min_confianza: float = 0.15,
    kelly_base: float = 0.25,
    stop_loss: float = 0.06,
    take_profit: float = 0.12,
    max_hold_dias: int = 20,
    cooldown_dias: int = 2,
    w_vol: int = 63,
    w_hurst: int = 63,
) -> ResultadoBacktest:
    """Simula la estrategia long-only del debate de agentes sobre `df` (OHLCV diario)."""
    ctx_df = _contextos(df, w_vol, w_hurst)
    if len(ctx_df) < 60:
        raise ValueError(f"muy pocos días con contexto completo: {len(ctx_df)}")

    motor = MotorDebate(kelly_fraccion_base=kelly_base, min_confianza=min_confianza)
    precios = ctx_df["close"].values
    fechas = ctx_df.index

    equity = 1.0
    equity_hist = np.empty(len(ctx_df))
    en_pos = False
    entry_px = 0.0
    entry_i = -999
    size = 0.0
    cooldown_hasta = -1
    trades = []

    for i in range(len(ctx_df)):
        px = precios[i]
        ret_dia = 0.0

        if en_pos:
            ret_bruto = px / precios[i - 1] - 1
            ret_dia = size * ret_bruto
            mov = px / entry_px - 1
            salir = (
                mov <= -stop_loss or mov >= take_profit
                or (i - entry_i) >= max_hold_dias
            )
            ctx = _ctx(ctx_df.iloc[i], ticker)
            dec = motor.debatir(ctx, capital=equity, capital_inicial=1.0)
            if dec.accion == "VENDER":
                salir = True
            if salir:
                equity_pre = equity * (1 + ret_dia)
                equity = equity_pre * (1 - costo_pct)          # costo de salida
                trades.append({
                    "entrada": fechas[entry_i], "salida": fechas[i],
                    "dias": int(i - entry_i), "ret_pct": (px / entry_px - 1) * 100,
                    "motivo": ("stop" if mov <= -stop_loss else "take_profit" if mov >= take_profit
                               else "señal" if dec.accion == "VENDER" else "tiempo"),
                })
                en_pos = False
                cooldown_hasta = i + cooldown_dias
            else:
                equity *= (1 + ret_dia)
        else:
            if i >= cooldown_hasta:
                ctx = _ctx(ctx_df.iloc[i], ticker)
                dec = motor.debatir(ctx, capital=equity, capital_inicial=1.0)
                if dec.accion == "COMPRAR" and not dec.vetado:
                    size = float(np.clip(dec.kelly_fraccion, 0.0, 0.30))
                    if size > 0:
                        equity *= (1 - costo_pct)              # costo de entrada
                        en_pos = True
                        entry_px = px
                        entry_i = i

        equity_hist[i] = equity

    eq = pd.Series(equity_hist, index=fechas, name="equity")
    rd = eq.pct_change().fillna(0.0)
    bh = pd.Series(precios / precios[0], index=fechas, name="buy_hold")
    return ResultadoBacktest(eq, rd, pd.DataFrame(trades), bh)


def resumen_backtest(res: ResultadoBacktest) -> dict:
    from varengine import deflated_sharpe_ratio

    eq, rd, tr, bh = res.equity, res.ret_diario, res.trades, res.buy_hold
    bpy = _bars_por_año(eq.index)
    n_años = len(eq) / bpy
    cagr = eq.iloc[-1] ** (1 / max(n_años, 1e-9)) - 1
    vol = rd.std(ddof=1) * np.sqrt(bpy)
    sharpe = (rd.mean() / rd.std(ddof=1) * np.sqrt(bpy)) if rd.std() > 0 else 0.0
    downside = rd[rd < 0].std(ddof=1) * np.sqrt(bpy)
    sortino = (rd.mean() * bpy / downside) if downside > 0 else 0.0
    dd = float((eq / eq.cummax() - 1).min())
    calmar = cagr / abs(dd) if dd < 0 else 0.0

    ganadores = tr[tr["ret_pct"] > 0] if len(tr) else tr
    hit = len(ganadores) / len(tr) if len(tr) else 0.0

    cagr_bh = bh.iloc[-1] ** (1 / max(n_años, 1e-9)) - 1

    # n_trials: combos que un dev razonable probaría (min_conf x stop x tp x kelly x ventanas)
    dsr = deflated_sharpe_ratio(
        rd[rd != 0] if (rd != 0).sum() > 30 else rd, n_trials=32, periods=bpy
    )

    return {
        "años": round(n_años, 1),
        "retorno_total_pct": round((eq.iloc[-1] - 1) * 100, 1),
        "cagr_pct": round(cagr * 100, 2),
        "vol_anual_pct": round(vol * 100, 1),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "max_drawdown_pct": round(dd * 100, 1),
        "calmar": round(calmar, 2),
        "n_trades": int(len(tr)),
        "trades_por_año": round(len(tr) / max(n_años, 1e-9), 1),
        "hit_rate_pct": round(hit * 100, 1),
        "hold_promedio_dias": round(float(tr["dias"].mean()), 1) if len(tr) else 0.0,
        "buy_hold_cagr_pct": round(cagr_bh * 100, 2),
        "vs_buy_hold_pct": round((eq.iloc[-1] - bh.iloc[-1]) * 100, 1),
        "deflated_sharpe": dsr,
    }


def pbo_agentes(df: pd.DataFrame, ticker: str = "ACTIVO", costo_pct: float = 0.0025) -> dict:
    """PBO por CSCV: corre una grilla de configs y mide si el ganador in-sample
    generaliza out-of-sample."""
    from varengine import probability_of_backtest_overfitting

    grid = [
        {"min_confianza": mc, "stop_loss": sl}
        for mc in (0.10, 0.15, 0.20, 0.25)
        for sl in (0.04, 0.06, 0.08, 0.10)
    ]
    series = []
    for g in grid:
        try:
            r = backtest_agentes(df, ticker, costo_pct=costo_pct, **g)
            series.append(r.ret_diario.rename(f"mc{g['min_confianza']}_sl{g['stop_loss']}"))
        except ValueError:
            continue
    if len(series) < 4:
        return {"pbo": None, "nota": "no se pudo armar la grilla"}
    M = pd.concat(series, axis=1).dropna()
    res = probability_of_backtest_overfitting(M.to_numpy(), n_splits=10)
    res["n_configs"] = M.shape[1]
    return res


def _cargar(ticker: str, periodo: str = "5y") -> pd.DataFrame:
    dl = get_data_layer()
    df = dl.get_ohlcv(ticker, "largo", periodo)
    if df.empty:
        raise SystemExit(f"Sin datos para {ticker}")
    return df


if __name__ == "__main__":
    tk = sys.argv[1] if len(sys.argv) > 1 else "BTC-USD"
    costo = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0025
    df = _cargar(tk)

    print(f"\n{'=' * 64}\n  BACKTEST SISTEMA DE AGENTES — {tk}  ·  costo {costo:.2%}/lado\n{'=' * 64}")
    res = backtest_agentes(df, tk, costo_pct=costo)
    m = resumen_backtest(res)
    print(f"  Período              : {m['años']} años, {m['n_trades']} trades "
          f"({m['trades_por_año']}/año, hold {m['hold_promedio_dias']}d)")
    print(f"  Retorno total        : {m['retorno_total_pct']:+.1f}%   (CAGR {m['cagr_pct']:+.2f}%)")
    print(f"  Buy & hold           : CAGR {m['buy_hold_cagr_pct']:+.2f}%   → estrategia {m['vs_buy_hold_pct']:+.1f} pts vs B&H")
    print(f"  Sharpe / Sortino     : {m['sharpe']} / {m['sortino']}")
    print(f"  Max drawdown / Calmar: {m['max_drawdown_pct']}% / {m['calmar']}")
    print(f"  Hit rate             : {m['hit_rate_pct']}%")
    d = m["deflated_sharpe"]
    print(f"\n  Deflated Sharpe Ratio: DSR={d['dsr']}  (PSR={d['psr']}, umbral por azar SR={d['sr_threshold']})")
    print(f"    veredicto          : {d['verdict']}")
    pbo = pbo_agentes(df, tk, costo)
    if pbo.get("pbo") is not None:
        print(f"  PBO (sobre {pbo['n_configs']} configs): {pbo['pbo']}  "
              f"(0.5 = la selección no informa; bajo = generaliza)")
    print(f"{'=' * 64}")
    print("  Recordá: costos más altos y una grilla más grande empeoran ambos números.")
    print(f"{'=' * 64}\n")
