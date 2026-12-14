"""
╔══════════════════════════════════════════════════════════════════╗
║   PAPER TRADING BOT — v2.1 CORREGIDO                            ║
║   Alpaca (stocks) + Binance Testnet (crypto)                    ║
╚══════════════════════════════════════════════════════════════════╝

CAMBIOS v2.2 (cripto en Binance):
  - Compuertas pre-trade (compuertas_binance.py): 9 controles binarios antes
    de cada compra. Si uno falla o no puede verificarse, no se compra.
  - Stop loss + take profit (OCO) en Binance apenas se llena la compra.
    Si no se puede poner el stop, la posición se cierra en el acto.
  - Contabilidad propia del bot en Binance: el testnet trae saldos de regalo,
    así que "tengo BTC" ya no se deduce del balance de la cuenta.
  - Límite de pérdida diaria, pausa tras 3 pérdidas seguidas, reserva del 20 %
    de la ganancia diaria y escalera de tamaño según el capital.
  - Cantidades redondeadas al stepSize del par (antes: 5 decimales fijos) y
    mínimo nocional real del par (antes: $10 fijos).
  - Auditoría de rechazos (auditoria_rechazos.py) para revisar cada semana.

CAMBIOS v2.1:
  - Kill Switch arreglado: solo cuenta trades reales, no análisis
  - Kill Switch límite subido a 200 trades/hora (era 20)
  - MIN_CONFIANZA bajada a 0.55 (era 0.60) para más señales
  - Logs más claros: muestra exactamente qué pasa en cada ciclo
  - Mercado cerrado: avisa en lugar de fallar silenciosamente

INSTALACIÓN:
  pip install requests schedule yfinance numpy pandas scikit-learn
"""

import time, json, logging, math, requests, schedule, numpy as np, pandas as pd
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
import warnings; warnings.filterwarnings('ignore')
from regimen_direccional import SistemaAgentesAdaptativo
from data_layer import get_data_layer, normalizar_ticker, TOP_10_BINANCE
from sistema_agentes import SistemaAgentes
from compuertas_binance import (
    CompuertasBinance, ConfigCompuertas, ConfigRiesgoCuenta, ControlRiesgoCuenta,
    MercadoPublicoBinance, cuantizar_abajo, formato, min_nocional_limite,
    paso_cantidad, paso_precio,
)
from auditoria_rechazos import AuditoriaRechazos

logger = logging.getLogger('PaperBot')
logger.setLevel(logging.INFO)
if not logger.handlers:
    fh = logging.FileHandler('paper_trading.log', encoding='utf-8')
    ch = logging.StreamHandler()
    fmt = logging.Formatter('[%(asctime)s] %(levelname)-8s │ %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    fh.setFormatter(fmt); ch.setFormatter(fmt)
    logger.addHandler(fh); logger.addHandler(ch)


# ══════════════════════════════════════════════════════════════
# CONFIGURACIÓN
# ══════════════════════════════════════════════════════════════
CONFIG = {
    # ── Pegá tus API keys acá ─────────────────────────────────
    'ALPACA_API_KEY':    '--',
    'ALPACA_SECRET_KEY': '--',
    'ALPACA_BASE_URL':   'https://paper-api.alpaca.markets',

    'BINANCE_API_KEY':    '--',
    'BINANCE_SECRET_KEY': '--',
    'BINANCE_TESTNET':    True,

    # ── Parámetros de trading ─────────────────────────────────
    'CAPITAL_PAPER':     15_527,
    'CAPITAL_BINANCE':   50,
    'MAX_POSICION_PCT':  0.10,      # 10% del capital por posición
    'STOP_LOSS_PCT':     0.05,      # stop loss 5%
    'TAKE_PROFIT_PCT':   0.10,      # take profit 10%
    'MIN_CONFIANZA':     0.55,      # BAJADO de 0.60 a 0.55 → más señales
    'COOLDOWN_HORAS':    4,         # esperar 4h entre trades del mismo activo

    # ── Activos a monitorear ──────────────────────────────────
    'STOCKS_PAPER':  ['AAPL', 'NVDA', 'TSLA', 'SPY', 'MSFT',
                      'AMZN', 'GOOGL', 'META', 'AMD', 'PLTR', 'YPF'],
    'CRYPTO_PAPER':  ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'BNBUSDT', 'XRPUSDT',
                      'DOGEUSDT', 'ADAUSDT', 'AVAXUSDT', 'LINKUSDT', 'DOTUSDT'],

    'LOG_FILE':    'paper_trading.log',
    'TRADES_FILE': 'trades_log.json',

    # ── Cripto en Binance: compuertas y riesgo de la cuenta ───
    # Vacío = valores por defecto de ConfigCompuertas (compuertas_binance.py).
    # Ej.: {'spread_max_bps': 5, 'persecucion_max_pct': 1.0}
    'COMPUERTAS':           {},
    'PERDIDA_DIARIA_MAX':   0.05,    # −5 % en el día (UTC) → sin compras hasta mañana
    'RACHA_PERDIDAS_PAUSA': 3,       # 3 pérdidas seguidas →
    'PAUSA_MINUTOS':        45,      # → 45 min sin compras
    'RESERVA_PCT':          0.20,    # 20 % de la ganancia del día queda fuera del alcance del bot
    # Escalera: (hasta este capital, % máximo por operación). En cripto reemplaza
    # a MAX_POSICION_PCT. Con $50, 20 % = $10 por operación.
    'ESCALERA_CRYPTO':      [(1_000, 0.20), (10_000, 0.10), (math.inf, 0.05)],
    'STOP_LIMIT_MARGEN':    0.005,   # si el par no acepta STOP_LOSS, límite 0,5 % bajo el stop
    'ESTADO_BINANCE_FILE':  'estado_binance_bot.json',
    'AUDITORIA_FILE':       'auditoria_rechazos.jsonl',
}


# ══════════════════════════════════════════════════════════════
# KILL SWITCH CORREGIDO
# ══════════════════════════════════════════════════════════════
class KillSwitchBot:
    """
    Versión corregida del Kill Switch para el bot.

    DIFERENCIA CON LA VERSIÓN ANTERIOR:
      Antes: contaba cada análisis como un "trade" → bloqueaba todo
      Ahora: solo cuenta órdenes realmente ejecutadas

    LÍMITES:
      max_trades_hora: 200 (antes era 20, demasiado restrictivo)
      max_drawdown:    20% del portfolio
      max_perdidas_seq: 8 pérdidas consecutivas
    """

    def __init__(self, capital_inicial: float,
                 max_drawdown: float = 0.20,
                 max_perdidas_seq: int = 8,
                 max_trades_hora: int = 200):   # ← subido de 20 a 200
        self.capital_0    = capital_inicial
        self.max_dd       = max_drawdown
        self.max_perd     = max_perdidas_seq
        self.max_th       = max_trades_hora
        self.activado     = False
        self.razon        = ""
        self.perd_seq     = 0
        self.trades_reales = []   # ← solo trades ejecutados, no análisis

    def verificar(self, capital_actual: float) -> tuple:
        """Retorna (bloqueado: bool, razon: str)"""
        if self.activado:
            return True, self.razon

        # Condición 1: Drawdown máximo del portfolio
        if self.capital_0 > 0:
            dd = (self.capital_0 - capital_actual) / self.capital_0
            if dd >= self.max_dd:
                self._activar(f"Drawdown {dd:.0%} alcanzó límite {self.max_dd:.0%}")
                return True, self.razon

        # Condición 2: Pérdidas consecutivas
        if self.perd_seq >= self.max_perd:
            self._activar(f"{self.perd_seq} pérdidas consecutivas")
            return True, self.razon

        # Condición 3: Demasiados trades ejecutados en 1 hora
        ahora = datetime.now()
        # total_seconds(): .seconds ignora los días y contaba trades de ayer
        self.trades_reales = [
            t for t in self.trades_reales
            if (ahora - t).total_seconds() < 3600
        ]
        if len(self.trades_reales) >= self.max_th:
            self._activar(f"{len(self.trades_reales)} trades en 1 hora — posible bug")
            return True, self.razon

        return False, ""

    def registrar_trade_ejecutado(self, ganó: bool = None):
        """
        Llamar SOLO cuando se ejecuta una orden real.
        NO llamar durante el análisis.
        """
        self.trades_reales.append(datetime.now())
        if ganó is not None:
            self.perd_seq = 0 if ganó else self.perd_seq + 1

    def registrar_resultado(self, ganó: bool):
        """Resultado de una posición cerrada (sin contarla como trade nuevo)."""
        self.perd_seq = 0 if ganó else self.perd_seq + 1

    def resetear(self):
        self.activado = False
        self.razon = ""
        self.perd_seq = 0
        logger.info("⚡ Kill switch reseteado")

    def _activar(self, razon: str):
        self.activado = True
        self.razon = razon
        logger.critical(f"\n🛑 KILL SWITCH ACTIVADO: {razon}\n")

    def estado(self) -> str:
        if self.activado:
            return f"🛑 ACTIVO — {self.razon}"
        trades_1h = len(self.trades_reales)
        return (f"✅ Normal │ "
                f"Trades última hora: {trades_1h}/{self.max_th} │ "
                f"Pérdidas consecutivas: {self.perd_seq}/{self.max_perd}")


# ══════════════════════════════════════════════════════════════
# CONECTOR ALPACA
# ══════════════════════════════════════════════════════════════
class AlpacaConnector:
    def __init__(self, api_key, secret_key, base_url):
        self.headers = {
            'APCA-API-KEY-ID':     api_key,
            'APCA-API-SECRET-KEY': secret_key,
            'Content-Type':        'application/json'
        }
        self.base = base_url.rstrip('/')
        self.base_data = 'https://data.alpaca.markets'

    def _get(self, ep):
        try:
            r = requests.get(f"{self.base}{ep}", headers=self.headers, timeout=10)
            r.raise_for_status(); return r.json()
        except Exception as e:
            logger.error(f"Alpaca GET {ep}: {e}"); return {}

    def _post(self, ep, data):
        try:
            r = requests.post(f"{self.base}{ep}", headers=self.headers, json=data, timeout=10)
            r.raise_for_status(); return r.json()
        except Exception as e:
            logger.error(f"Alpaca POST {ep}: {e}"); return {}

    def _delete(self, ep):
        try:
            return requests.delete(f"{self.base}{ep}", headers=self.headers, timeout=10).status_code in [200, 204]
        except:
            return False

    def get_cuenta(self) -> dict:
        d = self._get('/v2/account')
        if not d: return {}
        return {
            'capital':       float(d.get('equity', 0)),
            'cash':          float(d.get('cash', 0)),
            'buying_power':  float(d.get('buying_power', 0)),
            'portfolio_val': float(d.get('portfolio_value', 0)),
            'status':        d.get('status', 'unknown'),
        }

    def mercado_abierto(self) -> bool:
        """Verifica si el mercado de stocks está abierto ahora."""
        d = self._get('/v2/clock')
        return bool(d.get('is_open', False))

    def get_posiciones(self) -> list:
        data = self._get('/v2/positions')
        if not isinstance(data, list): return []
        return [{
            'symbol':  p.get('symbol'),
            'qty':     float(p.get('qty', 0)),
            'side':    p.get('side'),
            'valor':   float(p.get('market_value', 0)),
            'pnl':     float(p.get('unrealized_pl', 0)),
            'pnl_pct': float(p.get('unrealized_plpc', 0)) * 100,
        } for p in data]

    def tiene_posicion(self, symbol: str) -> bool:
        return any(p['symbol'] == symbol for p in self.get_posiciones())

    def get_precio_actual(self, symbol: str) -> float:
        """Obtiene el precio actual apuntando al servidor de Market Data."""
        try:
            # Usamos la URL base de datos externa para que no de 404
            url = f"{self.base_data}/v2/stocks/{symbol}/quotes/latest"
            r = requests.get(url, headers=self.headers, timeout=5)
            r.raise_for_status()
            
            data = r.json()
            # Estructura oficial de Alpaca Data v2: data['quote']['ap'] (Ask Price)
            precio = float(data.get('quote', {}).get('ap', 0))
            
            if precio == 0:
                # Si viene en 0 por falta de liquidez instantánea, probamos con el Bid Price (bp)
                precio = float(data.get('quote', {}).get('bp', 0))
                
            return precio
        except Exception as e:
            logger.error(f"Error al obtener precio Alpaca para {symbol}: {e}")
            return 0.0

    def enviar_bracket_order(self, symbol, qty, side, sl_pct, tp_pct) -> dict:
        """Envía orden con stop loss y take profit automáticos (Versión Blindada)."""
        precio = self.get_precio_actual(symbol)
        if precio == 0:
            logger.error(f"No se pudo obtener precio de {symbol}")
            return {}

        # ── BLINDAJE 1: Forzar enteros o máximo 2 decimales para acciones ──
        # Si la acción vale más de $100, compramos solo unidades enteras para evitar problemas de fracciones en Alpaca
        if precio > 100:
            qty_limpia = int(qty)
        else:
            qty_limpia = round(qty, 2)

        # Si el redondeo da cero (porque el capital asignado era muy chico), compramos mínimo 1 acción
        if qty_limpia <= 0:
            qty_limpia = 1

        # ── BLINDAJE 2: Recalcular P&L con los datos reales limpios ──
        sl = round(precio * (1 - sl_pct) if side == 'buy' else precio * (1 + sl_pct), 2)
        tp = round(precio * (1 + tp_pct) if side == 'buy' else precio * (1 - tp_pct), 2)

        orden = {
            'symbol':        symbol,
            'qty':           str(qty_limpia),  # Pasamos el número limpio convertido a texto
            'side':          side,
            'type':          'market',
            'time_in_force': 'gtc',
            'order_class':   'bracket',
            'stop_loss':     {'stop_price': str(sl)},
            'take_profit':   {'limit_price': str(tp)},
        }

        monto_estimado = qty_limpia * precio
        logger.info(f"📤 [CORREGIDA] BRACKET {side.upper()} {qty_limpia} {symbol} "
                    f"@ ${precio:.2f} │ Total Est: ${monto_estimado:.2f} │ SL=${sl} TP=${tp}")
        
        return self._post('/v2/orders', orden)

    def cerrar_posicion(self, symbol: str) -> bool:
        logger.info(f"🔒 Cerrando posición: {symbol}")
        return self._delete(f'/v2/positions/{symbol}')


# ══════════════════════════════════════════════════════════════
# CONECTOR BINANCE
# ══════════════════════════════════════════════════════════════
class BinanceConnector:
    BASE_TESTNET = 'https://testnet.binance.vision/api'
    BASE_REAL    = 'https://api.binance.com/api'

    def __init__(self, api_key, secret_key, testnet=True):
        import hmac, hashlib
        self._hmac = hmac; self._sha = hashlib
        self.api_key = api_key; self.secret = secret_key.encode()
        self.base = self.BASE_TESTNET if testnet else self.BASE_REAL
        self.headers = {'X-MBX-APIKEY': api_key}
        self._info_cache = {}

    def _sign(self, params):
        params['timestamp'] = int(time.time() * 1000)
        q = '&'.join(f"{k}={v}" for k, v in params.items())
        params['signature'] = self._hmac.new(self.secret, q.encode(), self._sha.sha256).hexdigest()
        return params

    def _request(self, metodo, ep, params=None, signed=False):
        """Devuelve el JSON, o {'error': ...} con el mensaje de Binance (antes se perdía)."""
        p = dict(params or {})
        if signed: p = self._sign(p)
        try:
            r = requests.request(metodo, f"{self.base}{ep}", headers=self.headers,
                                 params=p, timeout=10)
        except Exception as e:
            logger.error(f"Binance {metodo} {ep}: {e}"); return {'error': str(e)}
        try:
            d = r.json()
        except ValueError:
            d = {}
        if r.status_code >= 400:
            logger.error(f"Binance {metodo} {ep} → {r.status_code}: {d or r.text[:200]}")
            return {'error': d or r.text[:200]}
        return d

    def _get(self, ep, params=None, signed=False):
        d = self._request('GET', ep, params, signed)
        return {} if isinstance(d, dict) and 'error' in d else d

    def _post(self, ep, params):
        return self._request('POST', ep, params, signed=True)

    # ── Datos del par en ESTE entorno (testnet o real) ─────────
    def info_simbolo(self, symbol: str) -> dict:
        if symbol not in self._info_cache:
            d = self._get('/v3/exchangeInfo', {'symbol': symbol})
            if not d.get('symbols'):
                return {}
            self._info_cache[symbol] = d['symbols'][0]
        return self._info_cache[symbol]

    def get_balance(self, asset: str) -> tuple:
        """(libre, bloqueado) de un activo."""
        d = self._get('/v3/account', signed=True)
        for b in d.get('balances', []):
            if b['asset'] == asset:
                return float(b['free']), float(b['locked'])
        return 0.0, 0.0

    # ── Órdenes ────────────────────────────────────────────────
    def comprar_market_usdt(self, symbol: str, usdt: float) -> dict:
        """Compra MARKET por monto en USDT (quoteOrderQty): Binance calcula la cantidad."""
        logger.info(f" BINANCE BUY {symbol} por ${usdt:.2f} USDT")
        return self._post('/v3/order', {
            'symbol': symbol, 'side': 'BUY', 'type': 'MARKET',
            'quoteOrderQty': f"{usdt:.2f}", 'newOrderRespType': 'FULL',
        })

    def vender_market(self, symbol: str, cantidad: Decimal) -> dict:
        logger.info(f" BINANCE SELL {formato(cantidad)} {symbol}")
        return self._post('/v3/order', {
            'symbol': symbol, 'side': 'SELL', 'type': 'MARKET',
            'quantity': formato(cantidad), 'newOrderRespType': 'FULL',
        })

    def colocar_oco_venta(self, symbol: str, cantidad: Decimal, take_profit: Decimal,
                          stop: Decimal, stop_limite: Decimal = None) -> dict:
        """OCO de salida: LIMIT_MAKER arriba (take profit) + stop abajo.
        Si stop_limite es None usa STOP_LOSS (sale a mercado al tocar el stop)."""
        p = {
            'symbol': symbol, 'side': 'SELL', 'quantity': formato(cantidad),
            'aboveType': 'LIMIT_MAKER', 'abovePrice': formato(take_profit),
            'belowStopPrice': formato(stop),
        }
        if stop_limite is None:
            p['belowType'] = 'STOP_LOSS'
        else:
            p.update({'belowType': 'STOP_LOSS_LIMIT', 'belowPrice': formato(stop_limite),
                      'belowTimeInForce': 'GTC'})
        logger.info(f" BINANCE OCO {symbol}: TP {formato(take_profit)} / SL {formato(stop)}")
        return self._post('/v3/orderList/oco', p)

    def estado_oco(self, order_list_id) -> dict:
        return self._get('/v3/orderList', {'orderListId': order_list_id}, signed=True)

    def get_orden(self, symbol: str, order_id) -> dict:
        return self._get('/v3/order', {'symbol': symbol, 'orderId': order_id}, signed=True)

    def cancelar_oco(self, symbol: str, order_list_id) -> dict:
        return self._request('DELETE', '/v3/orderList',
                             {'symbol': symbol, 'orderListId': order_list_id}, signed=True)

    def get_cuenta(self) -> dict:
        d = self._get('/v3/account', signed=True)
        return {b['asset']: float(b['free']) for b in d.get('balances', []) if float(b['free']) > 0}

    def get_precio(self, symbol: str) -> float:
        d = self._get('/v3/ticker/price', {'symbol': symbol})
        return float(d.get('price', 0)) if d else 0.0

    def enviar_orden_market(self, symbol, lado, usdt_cantidad) -> dict:
        precio = self.get_precio(symbol)
        if precio <= 0: return {}
        qty = round(usdt_cantidad / precio, 5)
        logger.info(f" BINANCE {lado} {qty:.5f} {symbol} ≈ ${usdt_cantidad:.2f} USDT")
        return self._post('/v3/order', {
            'symbol':   symbol,
            'side':     lado,
            'type':     'MARKET',
            'quantity': qty,
        })

    def get_posicion(self, symbol: str) -> float:
        asset = symbol.replace('USDT', '')
        return self.get_cuenta().get(asset, 0.0)


# ══════════════════════════════════════════════════════════════
# GESTOR DE RIESGO
# ══════════════════════════════════════════════════════════════
class GestorRiesgo:
    def __init__(self, capital_total, max_pct=0.10, stop_global=0.20, cooldown_horas=4):
        self.capital   = capital_total
        self.capital_0 = capital_total
        self.max_pct   = max_pct
        self.stop      = stop_global
        self.cooldown  = timedelta(hours=cooldown_horas)
        self.ultimo_trade = {}

    def actualizar_capital(self, c): self.capital = c

    def puede_operar(self, ticker) -> tuple:
        # Stop global del portfolio
        if self.capital_0 > 0:
            dd = (self.capital_0 - self.capital) / self.capital_0
            if dd >= self.stop:
                return False, f"Stop global activado (DD={dd:.0%})"

        # Cooldown por activo
        if ticker in self.ultimo_trade:
            rest = self.cooldown - (datetime.now() - self.ultimo_trade[ticker])
            if rest.total_seconds() > 0:
                horas = rest.total_seconds() / 3600
                return False, f"Cooldown activo ({horas:.1f}h restantes)"

        # Capital mínimo
        if self.capital < 100:
            return False, "Capital insuficiente (< $100)"

        return True, "OK"

    def calcular_size(self, ticker, precio, volatilidad=None) -> float:
        m = self.capital * self.max_pct
        if volatilidad and volatilidad > 0:
            ajuste = np.clip(0.20 / volatilidad, 0.2, 2.0)
            m *= ajuste
        return min(m, self.capital * self.max_pct)

    def registrar_trade(self, ticker):
        self.ultimo_trade[ticker] = datetime.now()


# ══════════════════════════════════════════════════════════════
# REGISTRO DE TRADES
# ══════════════════════════════════════════════════════════════
class RegistroTrades:
    def __init__(self, archivo):
        self.archivo = archivo
        self.trades = json.load(open(archivo)) if Path(archivo).exists() else []

    def _guardar(self):
        with open(self.archivo, 'w') as f:
            json.dump(self.trades, f, indent=2, default=str)

    def registrar(self, ticker, accion, cantidad, precio, monto, prob, broker='alpaca'):
        t = {
            'timestamp':   datetime.now().isoformat(),
            'ticker':      ticker,
            'accion':      accion,
            'cantidad':    cantidad,
            'precio':      precio,
            'monto':       monto,
            'prob_modelo': prob,
            'broker':      broker,
        }
        self.trades.append(t)
        self._guardar()
        logger.info(f"📋 Trade registrado: {accion} {ticker} ${monto:.2f} @ ${precio:.2f}")

    def resumen(self) -> str:
        if not self.trades: return "Sin trades registrados"
        total = len(self.trades)
        compras = sum(1 for t in self.trades if t['accion'] == 'BUY')
        ventas  = sum(1 for t in self.trades if t['accion'] == 'SELL')
        return f"Total: {total} │ Compras: {compras} │ Ventas: {ventas}"


# ══════════════════════════════════════════════════════════════
# BOT PRINCIPAL
# ══════════════════════════════════════════════════════════════
class PaperTradingBot:
    def __init__(self, config=CONFIG):
        self.cfg     = config
        self.alpaca  = AlpacaConnector(
            config['ALPACA_API_KEY'],
            config['ALPACA_SECRET_KEY'],
            config['ALPACA_BASE_URL']
        )
        self.binance = BinanceConnector(
            config['BINANCE_API_KEY'],
            config['BINANCE_SECRET_KEY'],
            testnet=config['BINANCE_TESTNET']
        )
        self.dl       = get_data_layer()
        self.riesgo   = GestorRiesgo(
            config['CAPITAL_PAPER'],
            config['MAX_POSICION_PCT'],
            cooldown_horas=config['COOLDOWN_HORAS']
        )
        self.registro       = RegistroTrades(config['TRADES_FILE'])
        self.kill           = KillSwitchBot(config['CAPITAL_PAPER'])  # ← Kill Switch corregido
        self.sistema_agentes = None

        # Cripto: compuertas con datos REALES de Binance (aunque se opere en testnet)
        self.mercado    = MercadoPublicoBinance()
        self.compuertas = CompuertasBinance(self.mercado,
                                            ConfigCompuertas.desde_dict(config.get('COMPUERTAS')))
        self.auditoria  = AuditoriaRechazos(config.get('AUDITORIA_FILE', 'auditoria_rechazos.jsonl'))
        self.cuenta_b   = ControlRiesgoCuenta(
            ConfigRiesgoCuenta(
                capital_inicial    = config.get('CAPITAL_BINANCE', 50),
                perdida_diaria_max = config.get('PERDIDA_DIARIA_MAX', 0.05),
                racha_pausa        = config.get('RACHA_PERDIDAS_PAUSA', 3),
                pausa_minutos      = config.get('PAUSA_MINUTOS', 45),
                reserva_pct        = config.get('RESERVA_PCT', 0.20),
                escalera           = tuple(tuple(x) for x in config.get(
                    'ESCALERA_CRYPTO', [(1_000, 0.20), (10_000, 0.10), (math.inf, 0.05)])),
            ),
            archivo=config.get('ESTADO_BINANCE_FILE', 'estado_binance_bot.json'),
        )

    def _init_agentes(self):
        todos = self.cfg['STOCKS_PAPER'] + self.cfg['CRYPTO_PAPER']
        self.sistema_agentes = SistemaAgentesAdaptativo(
            todos,
            capital_inicial = self.cfg['CAPITAL_PAPER'],
            kelly_fraccion  = 0.25,
            max_drawdown    = 0.20,
        )
        # IMPORTANTE: resetear el kill switch interno del SistemaAgentes
        # para que no cuente los análisis como trades
        self.sistema_agentes.kill.max_th = 999999

    def ciclo_completo(self):
        """
        Ciclo principal — se ejecuta cada N minutos.

        FLUJO:
          1. Verificar kill switch
          2. Analizar todos los activos con agentes
          3. Por cada señal activa → verificar riesgo → ejecutar orden
          4. Loggear resultado
        """
        hora = datetime.now().strftime('%H:%M:%S')
        logger.info(f"\n{'─'*50}")
        logger.info(f" CICLO — {hora}")
        logger.info(f"{'─'*50}")

        # Verificar kill switch del bot
        cuenta_alpaca = self.alpaca.get_cuenta()
        capital_actual = cuenta_alpaca.get('portfolio_val', self.cfg['CAPITAL_PAPER'])
        self.riesgo.actualizar_capital(capital_actual)

        bloqueado, razon = self.kill.verificar(capital_actual)
        if bloqueado:
            logger.warning(f" Bot bloqueado: {razon}")
            return

        # Verificar horario de mercado para stocks
        mercado_abierto = self.alpaca.mercado_abierto()
        if not mercado_abierto:
            logger.info(" Mercado de stocks cerrado — crypto sigue activo")

        # Cuenta Binance del bot: cierres por stop/TP, día nuevo, pérdida diaria
        try:
            self._conciliar_posiciones_crypto()
            equity_b = self._equity_binance()
            self.cuenta_b.actualizar_dia(equity_b)
            logger.info(f" Binance bot: equity ${equity_b:,.2f} │ {self.cuenta_b.estado()}")
        except Exception as e:
            logger.error(f" Error revisando la cuenta Binance del bot: {e}")

        # Inicializar agentes si es necesario
        if not self.sistema_agentes:
            self._init_agentes()
        # Posiciones del bot (no los saldos de regalo del testnet)
        n_pos = len(self.alpaca.get_posiciones()) + len(self.cuenta_b.posiciones)
        if hasattr(self.sistema_agentes, 'actualizar_posiciones'):
            self.sistema_agentes.actualizar_posiciones(n_pos)
            logger.info(f" Posiciones abiertas: {n_pos}")

        # Obtener señales de los agentes
        logger.info(" Analizando activos...")
        decisiones = self.sistema_agentes.analizar_todos(verbose=True)

        # Contadores para el resumen
        ejecutadas = 0
        rechazadas = 0
        sin_señal  = 0

        for d in decisiones:
            # Saltar esperas y vetados
            if d.vetado or d.accion == 'ESPERAR':
                sin_señal += 1
                continue

            # Filtrar por confianza mínima
            if d.confianza < self.cfg['MIN_CONFIANZA']:
                logger.debug(f"  {d.ticker}: confianza {d.confianza:.2f} < {self.cfg['MIN_CONFIANZA']} → descartado")
                rechazadas += 1
                continue

            info = normalizar_ticker(d.ticker)

            # Verificar horario para stocks
            if not info['es_crypto'] and not mercado_abierto:
                logger.info(f"  {d.ticker}: mercado cerrado — orden pendiente para apertura")
                continue

            # Verificar gestor de riesgo
            puede, razon_riesgo = self.riesgo.puede_operar(d.ticker)
            if not puede:
                logger.info(f"  {d.ticker}: {razon_riesgo}")
                rechazadas += 1
                continue

            # Ejecutar orden
            logger.info(f"  ▶ Ejecutando: {d.accion} {d.ticker} (conf={d.confianza:.2f})")
            if info['es_crypto']:
                exito = self._ejecutar_crypto(d)
            else:
                exito = self._ejecutar_stock(d)

            if exito:
                ejecutadas += 1
                self.kill.registrar_trade_ejecutado()  # ← solo si realmente se ejecutó
            else:
                rechazadas += 1

        # Resumen del ciclo
        logger.info(f"\n  RESUMEN CICLO:")
        logger.info(f"  Ejecutadas: {ejecutadas}")
        logger.info(f"  Sin señal:  {sin_señal}")
        logger.info(f"   Rechazadas: {rechazadas}")
        logger.info(f"  Kill Switch:  {self.kill.estado()}")
        logger.info(f"  Trades total: {self.registro.resumen()}")

    def _ejecutar_stock(self, d) -> bool:
        """Ejecuta una orden en Alpaca. Retorna True si fue exitosa."""
        tiene   = self.alpaca.tiene_posicion(d.ticker)
        precio  = self.alpaca.get_precio_actual(d.ticker)
        if precio == 0:
            logger.error(f"  {d.ticker}: precio 0, no se puede operar")
            return False

        # Calcular el tamaño en dinero permitido por tu Gestor de Riesgo
        monto_permitido = self.riesgo.calcular_size(d.ticker, precio)
        
        # CORRECCIÓN 1: Forzamos a que el tamaño de la orden respete estrictamente el precio actual
        qty = monto_permitido / precio
        
        # CORRECCIÓN 2: Redondear a 2 decimales máximo. 
        # Alpaca rechaza 4 decimales (422) en la mayoría de las acciones comunes.
        qty = round(qty, 2) 
        
        # Recalculamos el monto real final tras el redondeo de piezas
        monto_real = qty * precio

        if qty <= 0:
            logger.warning(f"  {d.ticker}: Cantidad calculada es 0 tras redondeo. Monto permitido insuficiente.")
            return False

        if d.accion == 'COMPRAR' and not tiene:
            # Enviamos la orden utilizando la cantidad corregida
            r = self.alpaca.enviar_bracket_order(
                d.ticker, qty, 'buy',
                self.cfg['STOP_LOSS_PCT'],
                self.cfg['TAKE_PROFIT_PCT']
            )
            if r.get('id'):
                self.riesgo.registrar_trade(d.ticker)
                self.registro.registrar(d.ticker, 'BUY', qty, precio, monto_real, d.confianza, 'alpaca')
                return True
            else:
                logger.error(f"  {d.ticker}: orden rechazada por Alpaca → {r}")
                return False

        elif d.accion == 'VENDER' and tiene:
            ok = self.alpaca.cerrar_posicion(d.ticker)
            if ok:
                self.riesgo.registrar_trade(d.ticker)
                self.registro.registrar(d.ticker, 'SELL', 0, precio, 0, d.confianza, 'alpaca')
                return True
            return False

        else:
            if d.accion == 'COMPRAR' and tiene:
                logger.info(f"  {d.ticker}: ya tengo posición, no compro de nuevo")
            elif d.accion == 'VENDER' and not tiene:
                logger.info(f"  {d.ticker}: no tengo posición para vender")
            return False

    # ══════════════════════════════════════════════════════════
    # CRIPTO EN BINANCE
    # ══════════════════════════════════════════════════════════
    def _ejecutar_crypto(self, d) -> bool:
        """Ejecuta una orden en Binance con el capital propio del bot. True si se ejecutó."""
        symbol_b = normalizar_ticker(d.ticker)['binance']
        if not symbol_b: return False
        tiene = symbol_b in self.cuenta_b.posiciones   # lo que abrió el bot, no el saldo del testnet

        if d.accion == 'COMPRAR' and not tiene:
            return self._comprar_crypto(d, symbol_b)
        if d.accion == 'VENDER' and tiene:
            return self._cerrar_crypto(symbol_b, motivo='señal VENDER', ticker=d.ticker,
                                       confianza=d.confianza)
        if d.accion == 'COMPRAR':
            logger.info(f"  {d.ticker}: ya tengo posición en {d.ticker}")
        else:
            logger.info(f"  {d.ticker}: no tengo posición para vender en {d.ticker}")
        return False

    def _precio_senal(self, ticker) -> tuple:
        """(precio, timestamp) del contexto con el que los agentes decidieron."""
        precios = getattr(self.sistema_agentes, 'precios_senal', None) or {}
        return precios.get(ticker, (None, None))

    def _equity_binance(self) -> float:
        precios = {}
        for s in self.cuenta_b.posiciones:
            p = self.binance.get_precio(s)
            if p > 0: precios[s] = p
        return self.cuenta_b.equity(precios)

    def _comprar_crypto(self, d, symbol) -> bool:
        puede, motivo = self.cuenta_b.puede_abrir()
        if not puede:
            logger.info(f"  {d.ticker}: {motivo}")
            return False

        equity = self._equity_binance()
        monto = math.floor(self.cuenta_b.monto_maximo(equity) * 100) / 100

        # ── Compuertas: un solo NO alcanza para no comprar ──
        precio_senal, ts_senal = self._precio_senal(d.ticker)
        ev = self.compuertas.evaluar_compra(symbol, monto, precio_senal, ts_senal)
        self.auditoria.registrar(ev, ticker=d.ticker, confianza=d.confianza)
        if not ev.aprobada:
            f = ev.fallida
            logger.info(f"  {d.ticker}: 🚧 compuerta '{f.nombre}' → {f.motivo}")
            return False

        # ── Compra ──
        r = self.binance.comprar_market_usdt(symbol, monto)
        ejecutada = Decimal(str(r.get('executedQty', '0') or '0'))
        if not r.get('orderId') or ejecutada <= 0:
            logger.error(f"  {d.ticker}: orden rechazada por Binance → {r}")
            return False

        costo = float(r.get('cummulativeQuoteQty', 0))
        precio_entrada = costo / float(ejecutada)
        info = self.binance.info_simbolo(symbol)
        base = info.get('baseAsset') or symbol.replace('USDT', '')
        # si la comisión se cobró en el activo comprado, tengo menos de lo ejecutado
        comision = sum((Decimal(f['commission']) for f in r.get('fills', [])
                        if f.get('commissionAsset') == base), Decimal('0'))
        cantidad = cuantizar_abajo(ejecutada - comision, paso_cantidad(info, market=False))

        self.cuenta_b.registrar_compra(symbol, float(cantidad), costo, precio_entrada)
        self.riesgo.registrar_trade(d.ticker)
        self.registro.registrar(d.ticker, 'BUY', float(cantidad), precio_entrada, costo,
                                d.confianza, 'binance')

        # ── Stop + take profit en el mismo ciclo. Sin stop, no hay posición ──
        if not self._proteger_posicion(symbol):
            logger.critical(f"  {d.ticker}: 🛑 no se pudo poner el stop → cierro la posición")
            self._cerrar_crypto(symbol, motivo='sin stop', ticker=d.ticker, cancelar_oco=False)
        return True

    def _proteger_posicion(self, symbol) -> bool:
        pos = self.cuenta_b.posiciones.get(symbol)
        info = self.binance.info_simbolo(symbol)
        if not pos or not info:
            return False
        cantidad = Decimal(str(pos['cantidad']))
        tick = paso_precio(info)
        entrada = Decimal(str(pos['precio_entrada']))
        tp = cuantizar_abajo(entrada * Decimal(str(1 + self.cfg['TAKE_PROFIT_PCT'])), tick)
        stop = cuantizar_abajo(entrada * Decimal(str(1 - self.cfg['STOP_LOSS_PCT'])), tick)
        minimo = min_nocional_limite(info)
        if cantidad <= 0 or float(cantidad * stop) < minimo:
            logger.error(f"  {symbol}: posición demasiado chica para el stop (mínimo ${minimo:.2f})")
            return False
        stop_limite = None
        if 'STOP_LOSS' not in info.get('orderTypes', []):
            margen = Decimal(str(1 - self.cfg.get('STOP_LIMIT_MARGEN', 0.005)))
            stop_limite = cuantizar_abajo(stop * margen, tick)
        r = self.binance.colocar_oco_venta(symbol, cantidad, tp, stop, stop_limite)
        oco_id = r.get('orderListId')
        if oco_id is None:
            return False
        self.cuenta_b.asignar_oco(symbol, oco_id)
        return True

    def _cerrar_crypto(self, symbol, motivo='', ticker=None, confianza=0.0,
                       cancelar_oco=True) -> bool:
        """Venta a mercado de lo que compró el bot. Nunca pasa por las compuertas."""
        pos = self.cuenta_b.posiciones.get(symbol)
        if not pos:
            return False
        if cancelar_oco and pos.get('oco_id') is not None:
            if self._conciliar_simbolo(symbol):        # el stop o el TP ya la cerró
                return True
            self.binance.cancelar_oco(symbol, pos['oco_id'])
        info = self.binance.info_simbolo(symbol)
        base = info.get('baseAsset') or symbol.replace('USDT', '')
        libre, _ = self.binance.get_balance(base)
        cantidad = cuantizar_abajo(min(Decimal(str(pos['cantidad'])), Decimal(str(libre))),
                                   paso_cantidad(info, market=True))
        if cantidad <= 0:
            logger.error(f"  {symbol}: no hay saldo libre para vender")
            return False
        r = self.binance.vender_market(symbol, cantidad)
        ingreso = float(r.get('cummulativeQuoteQty', 0) or 0)
        if not r.get('orderId') or ingreso <= 0:
            logger.error(f"  {symbol}: venta rechazada por Binance → {r}")
            return False
        pnl = self.cuenta_b.registrar_cierre(symbol, ingreso, motivo)
        self.kill.registrar_resultado(pnl >= 0)
        self.riesgo.registrar_trade(ticker or symbol)
        self.registro.registrar(ticker or symbol, 'SELL', float(cantidad),
                                ingreso / float(cantidad), ingreso, confianza, 'binance')
        logger.info(f"  {symbol}: cerrada ({motivo}) │ P&L ${pnl:+.2f}")
        return True

    def _conciliar_simbolo(self, symbol) -> bool:
        """Si el OCO ya terminó (saltó el stop o el TP), registra el cierre. True si cerró."""
        pos = self.cuenta_b.posiciones.get(symbol)
        if not pos or pos.get('oco_id') is None:
            return False
        est = self.binance.estado_oco(pos['oco_id'])
        if est.get('listOrderStatus') != 'ALL_DONE':
            return False
        ingreso, cantidad, tipo = 0.0, 0.0, ''
        for o in est.get('orders', []):
            od = self.binance.get_orden(symbol, o['orderId'])
            if float(od.get('executedQty', 0) or 0) > 0:
                ingreso += float(od.get('cummulativeQuoteQty', 0))
                cantidad += float(od['executedQty'])
                tipo = od.get('type', '')
        if ingreso <= 0:
            # OCO cancelado sin ejecutarse (p. ej. a mano): la posición quedó sin stop
            logger.warning(f"  {symbol}: el OCO terminó sin ejecutarse → vuelvo a poner el stop")
            self.cuenta_b.asignar_oco(symbol, None)
            if not self._proteger_posicion(symbol):
                self._cerrar_crypto(symbol, motivo='sin stop', cancelar_oco=False)
            return symbol not in self.cuenta_b.posiciones
        motivo = 'take profit' if tipo == 'LIMIT_MAKER' else 'stop loss'
        pnl = self.cuenta_b.registrar_cierre(symbol, ingreso, motivo)
        self.kill.registrar_resultado(pnl >= 0)
        self.registro.registrar(symbol, 'SELL', cantidad, ingreso / cantidad, ingreso, 0.0, 'binance')
        logger.info(f"  {symbol}: cerrada por {motivo} │ P&L ${pnl:+.2f}")
        return True

    def _conciliar_posiciones_crypto(self):
        for symbol in list(self.cuenta_b.posiciones):
            pos = self.cuenta_b.posiciones[symbol]
            if pos.get('oco_id') is None:
                # quedó sin stop (p. ej. el bot se cortó entre la compra y el OCO)
                if not self._proteger_posicion(symbol):
                    self._cerrar_crypto(symbol, motivo='sin stop', cancelar_oco=False)
            else:
                self._conciliar_simbolo(symbol)

    def reporte_posiciones(self):
        """Muestra el estado actual del portfolio."""
        logger.info(f"\n{'═'*50}")
        logger.info("📊 REPORTE DE POSICIONES")
        logger.info(f"{'═'*50}")

        # Alpaca
        cuenta = self.alpaca.get_cuenta()
        if cuenta:
            logger.info(f"ALPACA PAPER:")
            logger.info(f"  Portfolio: ${cuenta.get('portfolio_val',0):,.2f}")
            logger.info(f"  Cash:      ${cuenta.get('cash',0):,.2f}")
            logger.info(f"  Status:    {cuenta.get('status','?')}")
            posiciones = self.alpaca.get_posiciones()
            if posiciones:
                logger.info("  Posiciones:")
                for p in posiciones:
                    e = '🟢' if p['pnl'] >= 0 else '🔴'
                    logger.info(f"    {e} {p['symbol']}: ${p['valor']:,.2f} │ "
                                f"P&L: ${p['pnl']:+.2f} ({p['pnl_pct']:+.1f}%)")
            else:
                logger.info("  Sin posiciones abiertas")
        else:
            logger.warning("  No se pudo conectar a Alpaca")

        # Binance
        cuenta_b = self.binance.get_cuenta()
        if cuenta_b:
            logger.info(f"BINANCE TESTNET:")
            for asset, cantidad in cuenta_b.items():
                logger.info(f"  {asset}: {cantidad:.6f}")
        else:
            logger.warning("  No se pudo conectar a Binance")

        logger.info("BINANCE — CUENTA DEL BOT:")
        logger.info(f"  {self.cuenta_b.estado()}")
        for s, p in self.cuenta_b.posiciones.items():
            logger.info(f"    {s}: {p['cantidad']} @ ${p['precio_entrada']:,.4f} │ "
                        f"OCO {p.get('oco_id') if p.get('oco_id') is not None else '⚠️ sin stop'}")

        logger.info(f"\n  {self.registro.resumen()}")
        logger.info(f"  Kill Switch: {self.kill.estado()}")

    def modo_señales_solamente(self):
        """Muestra señales sin ejecutar órdenes. Para probar sin API keys."""
        logger.info("\n👁️  MODO SOLO SEÑALES — No se ejecutan órdenes")
        if not self.sistema_agentes:
            self._init_agentes()
        decisiones = self.sistema_agentes.analizar_todos(verbose=True)
        activas = [d for d in decisiones if not d.vetado and d.accion != 'ESPERAR']
        logger.info(f"\nSeñales activas (confianza > {self.cfg['MIN_CONFIANZA']}):")
        for d in activas:
            if d.confianza >= self.cfg['MIN_CONFIANZA']:
                emoji = '🟢' if d.accion == 'COMPRAR' else '🔴'
                logger.info(f"  {emoji} {d.ticker}: {d.accion} (conf={d.confianza:.2f})")
        if not activas:
            logger.info("  Sin señales activas hoy — confianza insuficiente en todos los activos")
        return decisiones

    def correr(self, intervalo_min: int = 60):
        """
        Inicia el bot en loop infinito.

        HORARIOS IMPORTANTES (hora Argentina):
          Mercado stocks USA:
            Verano:   10:30am — 5:00pm
            Invierno: 11:30am — 6:00pm
          Crypto (Binance): 24/7

        El bot analiza cada 'intervalo_min' minutos.
        Para stocks, las órdenes solo se ejecutan cuando el mercado está abierto.
        Para crypto, siempre opera.
        """
        logger.info(f"\n{'═'*55}")
        logger.info(f"🚀 PAPER TRADING BOT INICIADO")
        logger.info(f"   Intervalo análisis: cada {intervalo_min} minutos")
        logger.info(f"   Stocks: {', '.join(self.cfg['STOCKS_PAPER'])}")
        logger.info(f"   Crypto: {', '.join(self.cfg['CRYPTO_PAPER'])}")
        logger.info(f"   MIN_CONFIANZA: {self.cfg['MIN_CONFIANZA']}")
        logger.info(f"   MAX_POSICION: {self.cfg['MAX_POSICION_PCT']*100:.0f}% del capital")
        logger.info(f"   Ctrl+C para detener")
        logger.info(f"{'═'*55}\n")

        # Programar ciclos
        schedule.every(intervalo_min).minutes.do(self.ciclo_completo)
        schedule.every(4).hours.do(self.reporte_posiciones)

        # Ejecutar inmediatamente al arrancar
        self.ciclo_completo()
        self.reporte_posiciones()

        try:
            while True:
                schedule.run_pending()
                time.sleep(30)
        except KeyboardInterrupt:
            logger.info("\n⏹️  Bot detenido por el usuario")
            self.reporte_posiciones()


# ══════════════════════════════════════════════════════════════
# ARRANCAR
# ══════════════════════════════════════════════════════════════
if __name__ == '__main__':
    bot = PaperTradingBot(CONFIG)

    # ── OPCIÓN 1: Solo señales (descomentar para probar sin ejecutar) ──
    # bot.modo_señales_solamente()

    # ── OPCIÓN 2: Bot completo con ejecución automática ───────────────
    bot.correr(intervalo_min=60)
