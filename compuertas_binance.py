"""
╔══════════════════════════════════════════════════════════════════╗
║   COMPUERTAS PRE-TRADE — BINANCE SPOT                            ║
║   Checklist binario antes de cada compra + riesgo de la cuenta   ║
╚══════════════════════════════════════════════════════════════════╝

La idea viene del "pre-flight checklist" de los pilotos:

  - Compuertas, no puntajes. Cada control dice PASA o NO PASA. Una señal
    muy buena no compensa un control que falla.
  - Fallar cerrado. Si un control no puede correr (timeout, error, dato
    viejo), la respuesta es NO.
  - Lo barato primero. Se corta en la primera compuerta que falla, así
    los controles que piden más datos solo corren si hace falta.

Las compuertas solo filtran COMPRAS. Nunca bloquean una venta: salir de
una posición siempre tiene que ser posible.

Los datos de mercado salen de la API pública REAL de Binance (no hace
falta API key), aunque las órdenes vayan al testnet: el libro de órdenes
del testnet no se parece al real y daría spreads e impactos sin sentido.

Compuertas, en el orden en que corren:
  1. senal          la señal tiene precio y no es vieja
  2. estado_par     el par está en TRADING, acepta MARKET y OCO, y el
                    monto cumple el mínimo/máximo nocional
  3. freno_mercado  si BTC se movió fuerte en la última hora, no se abre nada
  4. spread         spread bid/ask máximo
  5. impacto        precio promedio de llenado vs mejor ask, y tamaño de la
                    orden contra la profundidad cerca del precio
  6. lote           el redondeo al stepSize del par no se come la posición
                    (con órdenes chicas en BTC, el lote mínimo puede ser 10 %)
  7. persecucion    cuánto subió el precio desde la señal
  8. volumen        volumen y cantidad de trades mínimos en 24 h
  9. frescura       todos los datos usados tienen menos de N segundos

Además: ControlRiesgoCuenta lleva la contabilidad propia del bot en
Binance (efectivo, posiciones, reserva) y aplica el límite de pérdida
diaria, la pausa por racha de pérdidas y la escalera de tamaño.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from decimal import ROUND_DOWN, Decimal
from pathlib import Path

import requests

logger = logging.getLogger('Compuertas')


# ══════════════════════════════════════════════════════════════
# FILTROS DE BINANCE Y REDONDEOS
# ══════════════════════════════════════════════════════════════
def a_decimal(x) -> Decimal:
    return x if isinstance(x, Decimal) else Decimal(str(x))


def cuantizar_abajo(valor, paso) -> Decimal:
    """Redondea hacia abajo al múltiplo de `paso` (stepSize / tickSize)."""
    v, p = a_decimal(valor), a_decimal(paso)
    if p <= 0:
        return v
    return (v / p).to_integral_value(rounding=ROUND_DOWN) * p


def formato(d) -> str:
    """Decimal → texto sin notación científica, como lo pide Binance."""
    d = a_decimal(d)
    if d == 0:
        return '0'
    return format(d.normalize(), 'f')


def filtros(info_simbolo: dict) -> dict:
    return {f['filterType']: f for f in info_simbolo.get('filters', [])}


def min_nocional_market(info_simbolo: dict) -> float:
    f = filtros(info_simbolo)
    if 'NOTIONAL' in f:
        n = f['NOTIONAL']
        return float(n.get('minNotional', 0)) if n.get('applyMinToMarket', True) else 0.0
    if 'MIN_NOTIONAL' in f:
        n = f['MIN_NOTIONAL']
        return float(n.get('minNotional', 0)) if n.get('applyToMarket', True) else 0.0
    return 0.0


def min_nocional_limite(info_simbolo: dict) -> float:
    """Mínimo nocional para órdenes límite / stop (aplica siempre)."""
    f = filtros(info_simbolo)
    n = f.get('NOTIONAL') or f.get('MIN_NOTIONAL') or {}
    return float(n.get('minNotional', 0))


def max_nocional_market(info_simbolo: dict) -> float:
    n = filtros(info_simbolo).get('NOTIONAL')
    if n and n.get('applyMaxToMarket', False):
        return float(n.get('maxNotional', math.inf))
    return math.inf


def paso_cantidad(info_simbolo: dict, market: bool = True) -> Decimal:
    """stepSize de MARKET_LOT_SIZE (si está definido) o de LOT_SIZE."""
    f = filtros(info_simbolo)
    if market and 'MARKET_LOT_SIZE' in f:
        paso = a_decimal(f['MARKET_LOT_SIZE'].get('stepSize', '0'))
        if paso > 0:
            return paso
    return a_decimal(f.get('LOT_SIZE', {}).get('stepSize', '0'))


def cantidad_minima(info_simbolo: dict) -> Decimal:
    return a_decimal(filtros(info_simbolo).get('LOT_SIZE', {}).get('minQty', '0'))


def paso_precio(info_simbolo: dict) -> Decimal:
    return a_decimal(filtros(info_simbolo).get('PRICE_FILTER', {}).get('tickSize', '0'))


# ══════════════════════════════════════════════════════════════
# DATOS PÚBLICOS DE BINANCE (sin API key)
# ══════════════════════════════════════════════════════════════
class MercadoPublicoBinance:
    """Lectura de mercado. Cualquier error se propaga: las compuertas lo
    convierten en NO PASA (fallar cerrado)."""

    BASE = 'https://api.binance.com/api/v3'

    def __init__(self, base: str = BASE, timeout: float = 5.0, session=None):
        self.base = base.rstrip('/')
        self.timeout = timeout
        self.s = session or requests.Session()
        self._info: dict = {}

    def _get(self, ep: str, params: dict | None = None):
        r = self.s.get(f"{self.base}{ep}", params=params or {}, timeout=self.timeout)
        r.raise_for_status()
        return r.json()

    def info_simbolo(self, symbol: str) -> dict:
        t, v = self._info.get(symbol, (0.0, None))
        if v is None or time.time() - t > 3600:
            v = self._get('/exchangeInfo', {'symbol': symbol})['symbols'][0]
            self._info[symbol] = (time.time(), v)
        return v

    def libro(self, symbol: str, limite: int = 100) -> dict:
        d = self._get('/depth', {'symbol': symbol, 'limit': limite})
        return {
            'bids': [(float(p), float(q)) for p, q in d.get('bids', [])],
            'asks': [(float(p), float(q)) for p, q in d.get('asks', [])],
            'ts': time.time(),
        }

    def ticker_24h(self, symbol: str) -> dict:
        d = self._get('/ticker/24hr', {'symbol': symbol})
        d['_ts'] = time.time()
        return d

    def velas(self, symbol: str, intervalo: str = '1m', limite: int = 60,
              inicio_ms: int | None = None) -> list:
        p = {'symbol': symbol, 'interval': intervalo, 'limit': limite}
        if inicio_ms is not None:
            p['startTime'] = int(inicio_ms)
        return self._get('/klines', p)


# ══════════════════════════════════════════════════════════════
# CONFIGURACIÓN Y RESULTADOS
# ══════════════════════════════════════════════════════════════
@dataclass
class ConfigCompuertas:
    senal_max_edad_s: float = 900.0          # señal de hace más de 15 min → vieja
    spread_max_bps: float = 10.0             # 10 bps = 0,10 %
    impacto_max_pct: float = 0.30            # precio promedio vs mejor ask
    orden_max_pct_profundidad: float = 2.0   # tu orden ≤ 2 % de lo que hay cerca del precio
    banda_profundidad_pct: float = 1.0       # "cerca del precio" = hasta +1 % sobre el ask
    libro_niveles: int = 100
    redondeo_max_pct: float = 1.0            # pérdida máxima por redondear al stepSize
    comision_estimada: float = 0.001         # comisión cobrada en el activo comprado
    persecucion_max_pct: float = 1.5         # el precio subió más de 1,5 % desde la señal → tarde
    volumen_min_usdt_24h: float = 20_000_000
    trades_min_24h: int = 50_000
    freno_simbolo: str = 'BTCUSDT'
    freno_ventana_min: int = 60
    freno_mov_max_pct: float = 3.0           # BTC ±3 % en 1 h → no se abren compras
    freno_cache_s: float = 60.0
    datos_max_edad_s: float = 10.0
    exigir_oco: bool = True                  # sin stop posible, no hay compra

    @classmethod
    def desde_dict(cls, d: dict | None) -> ConfigCompuertas:
        validos = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in validos})


@dataclass
class ResultadoCompuerta:
    nombre: str
    ok: bool
    motivo: str
    datos: dict = field(default_factory=dict)


@dataclass
class Evaluacion:
    symbol: str
    monto_usdt: float
    precio_senal: float | None
    resultados: list
    aprobada: bool
    precio_ref: float | None = None       # mejor ask al evaluar (o el de la señal)
    ts: float = field(default_factory=time.time)

    @property
    def fallida(self) -> ResultadoCompuerta | None:
        return next((r for r in self.resultados if not r.ok), None)

    def resumen(self) -> str:
        if self.aprobada:
            return f"{self.symbol}: PASA las {len(self.resultados)} compuertas"
        f = self.fallida
        return f"{self.symbol}: NO PASA — {f.nombre}: {f.motivo}"


# ══════════════════════════════════════════════════════════════
# COMPUERTAS
# ══════════════════════════════════════════════════════════════
class CompuertasBinance:
    ORDEN = ('senal', 'estado_par', 'freno_mercado', 'spread',
             'impacto', 'lote', 'persecucion', 'volumen', 'frescura')

    def __init__(self, mercado, config: ConfigCompuertas | None = None,
                 reloj: Callable[[], float] = time.time):
        self.m = mercado
        self.cfg = config or ConfigCompuertas()
        self.reloj = reloj
        self._freno = (-math.inf, None)      # (ts, (mov_pct, rango_pct))

    def evaluar_compra(self, symbol: str, monto_usdt: float,
                       precio_senal: float | None,
                       ts_senal: float | None) -> Evaluacion:
        ctx = {'symbol': symbol, 'monto': float(monto_usdt), 'precio_senal': precio_senal,
               'ts_senal': ts_senal, 'ts_datos': {}}
        resultados = []
        for nombre in self.ORDEN:
            try:
                r = getattr(self, f'_c_{nombre}')(ctx)
            except Exception as e:  # noqa: BLE001 — fallar cerrado: cualquier error es NO
                r = ResultadoCompuerta(nombre, False,
                                       f"no se pudo verificar ({type(e).__name__}: {e})")
            resultados.append(r)
            if not r.ok:
                break
        aprobada = len(resultados) == len(self.ORDEN) and all(r.ok for r in resultados)
        return Evaluacion(symbol=symbol, monto_usdt=float(monto_usdt), precio_senal=precio_senal,
                          resultados=resultados, aprobada=aprobada,
                          precio_ref=ctx.get('ask') or precio_senal, ts=self.reloj())

    # ── 1. Señal ─────────────────────────────────────────────
    def _c_senal(self, ctx) -> ResultadoCompuerta:
        p, ts = ctx['precio_senal'], ctx['ts_senal']
        if p is None or ts is None or not math.isfinite(p) or p <= 0:
            return ResultadoCompuerta('senal', False, "la señal no trae precio")
        edad = self.reloj() - ts
        if edad > self.cfg.senal_max_edad_s:
            return ResultadoCompuerta('senal', False,
                                      f"señal de hace {edad / 60:.0f} min "
                                      f"(máx {self.cfg.senal_max_edad_s / 60:.0f})",
                                      {'edad_s': edad})
        return ResultadoCompuerta('senal', True, f"señal de hace {edad:.0f} s", {'edad_s': edad})

    # ── 2. Estado del par ────────────────────────────────────
    def _c_estado_par(self, ctx) -> ResultadoCompuerta:
        info = self.m.info_simbolo(ctx['symbol'])
        if info.get('status') != 'TRADING':
            return ResultadoCompuerta('estado_par', False, f"par en estado {info.get('status')}")
        if not info.get('isSpotTradingAllowed', True):
            return ResultadoCompuerta('estado_par', False, "spot no habilitado en este par")
        if 'MARKET' not in info.get('orderTypes', []):
            return ResultadoCompuerta('estado_par', False, "el par no acepta órdenes MARKET")
        if self.cfg.exigir_oco and not info.get('ocoAllowed', False):
            return ResultadoCompuerta('estado_par', False, "el par no acepta OCO: no se puede poner stop")
        minimo, maximo = min_nocional_market(info), max_nocional_market(info)
        if ctx['monto'] < minimo:
            return ResultadoCompuerta('estado_par', False,
                                      f"monto ${ctx['monto']:.2f} < mínimo ${minimo:.2f}",
                                      {'min_nocional': minimo})
        if ctx['monto'] > maximo:
            return ResultadoCompuerta('estado_par', False,
                                      f"monto ${ctx['monto']:.2f} > máximo ${maximo:.2f}")
        return ResultadoCompuerta('estado_par', True, "TRADING, MARKET y OCO habilitados",
                                  {'min_nocional': minimo})

    # ── 3. Freno de mercado ──────────────────────────────────
    def _c_freno_mercado(self, ctx) -> ResultadoCompuerta:
        ts, val = self._freno
        if val is None or self.reloj() - ts > self.cfg.freno_cache_s:
            v = self.m.velas(self.cfg.freno_simbolo, '1m', self.cfg.freno_ventana_min)
            if not v:
                raise ValueError(f"sin velas de {self.cfg.freno_simbolo}")
            apertura = float(v[0][1])
            cierre = float(v[-1][4])
            maximo = max(float(x[2]) for x in v)
            minimo = min(float(x[3]) for x in v)
            val = ((cierre / apertura - 1) * 100, (maximo / minimo - 1) * 100)
            self._freno = (self.reloj(), val)
        mov, rango = val
        datos = {'mov_pct': round(mov, 3), 'rango_pct': round(rango, 3)}
        sim = self.cfg.freno_simbolo.replace('USDT', '')
        if abs(mov) > self.cfg.freno_mov_max_pct:
            return ResultadoCompuerta('freno_mercado', False,
                                      f"{sim} {mov:+.1f}% en {self.cfg.freno_ventana_min} min "
                                      f"(límite ±{self.cfg.freno_mov_max_pct}%)", datos)
        return ResultadoCompuerta('freno_mercado', True, f"{sim} {mov:+.1f}% en la última hora", datos)

    # ── 4. Spread ────────────────────────────────────────────
    def _c_spread(self, ctx) -> ResultadoCompuerta:
        libro = self.m.libro(ctx['symbol'], self.cfg.libro_niveles)
        ctx['libro'] = libro
        ctx['ts_datos']['libro'] = libro['ts']
        if not libro['bids'] or not libro['asks']:
            return ResultadoCompuerta('spread', False, "libro de órdenes vacío")
        bid, ask = libro['bids'][0][0], libro['asks'][0][0]
        ctx['ask'] = ask
        bps = (ask - bid) / ((ask + bid) / 2) * 1e4
        datos = {'bid': bid, 'ask': ask, 'spread_bps': round(bps, 2)}
        if bps > self.cfg.spread_max_bps:
            return ResultadoCompuerta('spread', False,
                                      f"spread {bps:.1f} bps > {self.cfg.spread_max_bps} bps", datos)
        return ResultadoCompuerta('spread', True, f"spread {bps:.1f} bps", datos)

    # ── 5. Impacto en el libro ───────────────────────────────
    def _c_impacto(self, ctx) -> ResultadoCompuerta:
        asks, ask, monto = ctx['libro']['asks'], ctx['ask'], ctx['monto']
        resto, cantidad = monto, 0.0
        for p, q in asks:
            tomo = min(p * q, resto)
            cantidad += tomo / p
            resto -= tomo
            if resto <= 1e-9:
                break
        if resto > 1e-9:
            return ResultadoCompuerta('impacto', False,
                                      f"el libro (top {len(asks)}) no alcanza para ${monto:.2f}")
        vwap = monto / cantidad
        ctx['vwap'] = vwap
        impacto = (vwap / ask - 1) * 100
        tope = ask * (1 + self.cfg.banda_profundidad_pct / 100)
        profundidad = sum(p * q for p, q in asks if p <= tope)
        pct_prof = monto / profundidad * 100 if profundidad > 0 else math.inf
        datos = {'vwap': vwap, 'impacto_pct': round(impacto, 4),
                 'profundidad_usdt': round(profundidad, 2), 'pct_profundidad': round(pct_prof, 4)}
        if impacto > self.cfg.impacto_max_pct:
            return ResultadoCompuerta('impacto', False,
                                      f"impacto {impacto:.2f}% > {self.cfg.impacto_max_pct}%", datos)
        if pct_prof > self.cfg.orden_max_pct_profundidad:
            return ResultadoCompuerta('impacto', False,
                                      f"la orden es {pct_prof:.1f}% de la profundidad "
                                      f"(máx {self.cfg.orden_max_pct_profundidad}%)", datos)
        return ResultadoCompuerta('impacto', True,
                                  f"impacto {impacto:.3f}%, {pct_prof:.3f}% de la profundidad", datos)

    # ── 6. Lote mínimo ───────────────────────────────────────
    def _c_lote(self, ctx) -> ResultadoCompuerta:
        info = self.m.info_simbolo(ctx['symbol'])
        paso = paso_cantidad(info, market=False)      # el stop (OCO) usa LOT_SIZE
        neta = ctx['monto'] / ctx['vwap'] * (1 - self.cfg.comision_estimada)
        vendible = float(cuantizar_abajo(neta, paso))
        perdida = (neta - vendible) / neta * 100 if neta > 0 else 100.0
        datos = {'cantidad_neta': neta, 'cantidad_vendible': vendible,
                 'step': float(paso), 'perdida_pct': round(perdida, 3)}
        if vendible <= 0 or vendible < float(cantidad_minima(info)):
            return ResultadoCompuerta('lote', False,
                                      f"${ctx['monto']:.2f} no llega al lote mínimo ({paso})", datos)
        if perdida > self.cfg.redondeo_max_pct:
            return ResultadoCompuerta('lote', False,
                                      f"el redondeo al lote ({paso}) deja {perdida:.1f}% sin vender "
                                      f"(máx {self.cfg.redondeo_max_pct}%): subí el monto", datos)
        return ResultadoCompuerta('lote', True, f"redondeo {perdida:.2f}%", datos)

    # ── 7. Persecución ───────────────────────────────────────
    def _c_persecucion(self, ctx) -> ResultadoCompuerta:
        subio = (ctx['ask'] / ctx['precio_senal'] - 1) * 100
        datos = {'precio_senal': ctx['precio_senal'], 'ask': ctx['ask'],
                 'persecucion_pct': round(subio, 3)}
        if subio > self.cfg.persecucion_max_pct:
            return ResultadoCompuerta('persecucion', False,
                                      f"el precio ya subió {subio:.2f}% desde la señal "
                                      f"(máx {self.cfg.persecucion_max_pct}%)", datos)
        return ResultadoCompuerta('persecucion', True, f"{subio:+.2f}% desde la señal", datos)

    # ── 8. Volumen 24 h ──────────────────────────────────────
    def _c_volumen(self, ctx) -> ResultadoCompuerta:
        t = self.m.ticker_24h(ctx['symbol'])
        ctx['ts_datos']['ticker'] = t['_ts']
        vol, n = float(t['quoteVolume']), int(t['count'])
        datos = {'volumen_usdt_24h': vol, 'trades_24h': n}
        if vol < self.cfg.volumen_min_usdt_24h:
            return ResultadoCompuerta('volumen', False,
                                      f"volumen 24h ${vol / 1e6:.1f}M < "
                                      f"${self.cfg.volumen_min_usdt_24h / 1e6:.0f}M", datos)
        if n < self.cfg.trades_min_24h:
            return ResultadoCompuerta('volumen', False,
                                      f"{n:,} trades en 24h < {self.cfg.trades_min_24h:,}", datos)
        return ResultadoCompuerta('volumen', True, f"${vol / 1e6:,.0f}M y {n:,} trades en 24h", datos)

    # ── 9. Frescura ──────────────────────────────────────────
    def _c_frescura(self, ctx) -> ResultadoCompuerta:
        requeridos = ('libro', 'ticker')
        faltan = [k for k in requeridos if k not in ctx['ts_datos']]
        if faltan:
            return ResultadoCompuerta('frescura', False, f"faltan datos: {', '.join(faltan)}")
        ahora = self.reloj()
        edades = {k: round(ahora - ts, 2) for k, ts in ctx['ts_datos'].items()}
        viejos = {k: e for k, e in edades.items() if e > self.cfg.datos_max_edad_s}
        if viejos:
            txt = ', '.join(f"{k} {e:.0f}s" for k, e in viejos.items())
            return ResultadoCompuerta('frescura', False,
                                      f"datos viejos: {txt} (máx {self.cfg.datos_max_edad_s:.0f}s)",
                                      {'edades_s': edades})
        return ResultadoCompuerta('frescura', True, "datos de menos de "
                                  f"{self.cfg.datos_max_edad_s:.0f}s", {'edades_s': edades})


# ══════════════════════════════════════════════════════════════
# RIESGO DE LA CUENTA BINANCE DEL BOT
# ══════════════════════════════════════════════════════════════
@dataclass
class ConfigRiesgoCuenta:
    capital_inicial: float = 50.0
    perdida_diaria_max: float = 0.05         # −5 % en el día (UTC) → sin compras hasta mañana
    racha_pausa: int = 3                     # 3 pérdidas seguidas →
    pausa_minutos: int = 45                  # → 45 min sin compras
    reserva_pct: float = 0.20                # 20 % de la ganancia del día queda reservada
    escalera: tuple = ((1_000, 0.20), (10_000, 0.10), (math.inf, 0.05))
    comision: float = 0.001                  # 0,1 % por operación (para la contabilidad)


class ControlRiesgoCuenta:
    """
    Contabilidad propia del bot en Binance. El testnet trae saldos de regalo
    (BTC, ETH, USDT...), así que los balances de la cuenta no sirven para saber
    qué compró el bot. Acá se lleva: efectivo asignado al bot, posiciones que
    abrió, reserva, día actual, racha de pérdidas y pausa.
    """

    def __init__(self, config: ConfigRiesgoCuenta | None = None,
                 archivo: str | None = 'estado_binance_bot.json',
                 reloj: Callable[[], float] = time.time):
        self.cfg = config or ConfigRiesgoCuenta()
        self.archivo = Path(archivo) if archivo else None
        self.reloj = reloj
        self.e = {
            'efectivo': float(self.cfg.capital_inicial), 'reserva': 0.0, 'posiciones': {},
            'dia': None, 'equity_inicio_dia': None, 'bloqueado_dia': None,
            'racha': 0, 'pausa_hasta': 0.0, 'cerradas': [],
        }
        if self.archivo and self.archivo.exists():
            self.e.update(json.loads(self.archivo.read_text(encoding='utf-8')))

    def _guardar(self):
        if self.archivo:
            self.archivo.write_text(json.dumps(self.e, indent=2, default=str), encoding='utf-8')

    def _hoy(self) -> str:
        return datetime.fromtimestamp(self.reloj(), tz=timezone.utc).date().isoformat()

    # ── Lectura ──────────────────────────────────────────────
    @property
    def posiciones(self) -> dict:
        return self.e['posiciones']

    def equity(self, precios: dict | None = None) -> float:
        precios = precios or {}
        abiertas = sum(p['cantidad'] * precios.get(s, p['precio_entrada'])
                       for s, p in self.posiciones.items())
        return self.e['efectivo'] + abiertas

    def capital_operable(self) -> float:
        return max(0.0, self.e['efectivo'] - self.e['reserva'])

    def fraccion_escalera(self, equity: float) -> float:
        for limite, fraccion in self.cfg.escalera:
            if equity < limite:
                return float(fraccion)
        return float(self.cfg.escalera[-1][1])

    def monto_maximo(self, equity: float) -> float:
        return max(0.0, min(self.capital_operable(), equity * self.fraccion_escalera(equity)))

    def puede_abrir(self) -> tuple:
        if self.e['bloqueado_dia'] == self._hoy():
            return False, (f"pérdida diaria ≥ {self.cfg.perdida_diaria_max:.0%}: "
                           "sin compras hasta el próximo día (UTC)")
        resto = self.e['pausa_hasta'] - self.reloj()
        if resto > 0:
            return False, f"pausa por racha de pérdidas ({resto / 60:.0f} min restantes)"
        return True, "OK"

    def estado(self) -> str:
        return (f"efectivo ${self.e['efectivo']:,.2f} │ reserva ${self.e['reserva']:,.2f} │ "
                f"posiciones {len(self.posiciones)} │ racha {self.e['racha']}/{self.cfg.racha_pausa}")

    # ── Día y pérdida diaria ─────────────────────────────────
    def actualizar_dia(self, equity_actual: float):
        hoy = self._hoy()
        if self.e['dia'] != hoy:
            previa = self.e['equity_inicio_dia']
            if previa is not None and equity_actual > previa:
                extra = (equity_actual - previa) * self.cfg.reserva_pct
                self.e['reserva'] += extra
                logger.info(f"🏦 Reserva +${extra:.2f} "
                            f"({self.cfg.reserva_pct:.0%} de la ganancia de ayer)")
            self.e['dia'] = hoy
            self.e['equity_inicio_dia'] = equity_actual
        inicio = self.e['equity_inicio_dia']
        if (inicio and self.e['bloqueado_dia'] != hoy
                and equity_actual <= inicio * (1 - self.cfg.perdida_diaria_max)):
            self.e['bloqueado_dia'] = hoy
            logger.critical(f"🛑 Pérdida diaria {equity_actual / inicio - 1:.1%}: "
                            "sin compras hasta el próximo día (UTC)")
        self._guardar()

    # ── Operaciones ──────────────────────────────────────────
    def registrar_compra(self, symbol: str, cantidad: float, costo_usdt: float,
                         precio_entrada: float, oco_id=None):
        self.e['efectivo'] -= costo_usdt
        self.posiciones[symbol] = {'cantidad': cantidad, 'costo': costo_usdt,
                                   'precio_entrada': precio_entrada, 'oco_id': oco_id,
                                   'ts': self.reloj()}
        self._guardar()

    def asignar_oco(self, symbol: str, oco_id):
        if symbol in self.posiciones:
            self.posiciones[symbol]['oco_id'] = oco_id
            self._guardar()

    def registrar_cierre(self, symbol: str, ingreso_usdt: float, motivo: str = '') -> float:
        pos = self.posiciones.pop(symbol)
        neto = ingreso_usdt * (1 - self.cfg.comision)
        pnl = neto - pos['costo']
        self.e['efectivo'] += neto
        self.e['cerradas'].append({'symbol': symbol, 'pnl': round(pnl, 4), 'motivo': motivo,
                                   'ts': self.reloj()})
        self.e['cerradas'] = self.e['cerradas'][-500:]
        if pnl < 0:
            self.e['racha'] += 1
            if self.e['racha'] >= self.cfg.racha_pausa:
                self.e['pausa_hasta'] = self.reloj() + self.cfg.pausa_minutos * 60
                logger.warning(f"⏸️  {self.e['racha']} pérdidas seguidas: "
                               f"pausa de {self.cfg.pausa_minutos} min")
                self.e['racha'] = 0
        else:
            self.e['racha'] = 0
        self._guardar()
        return pnl
