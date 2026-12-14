"""Tests de las compuertas pre-trade y del riesgo de la cuenta (sin red)."""

from __future__ import annotations

import copy
from decimal import Decimal

import pytest

from compuertas_binance import (
    CompuertasBinance,
    ConfigCompuertas,
    ConfigRiesgoCuenta,
    ControlRiesgoCuenta,
    cuantizar_abajo,
    formato,
    min_nocional_market,
    paso_cantidad,
    paso_precio,
)

INFO = {
    'symbol': 'SOLUSDT', 'status': 'TRADING', 'baseAsset': 'SOL', 'quoteAsset': 'USDT',
    'isSpotTradingAllowed': True, 'ocoAllowed': True,
    'orderTypes': ['LIMIT', 'LIMIT_MAKER', 'MARKET', 'STOP_LOSS', 'STOP_LOSS_LIMIT',
                   'TAKE_PROFIT', 'TAKE_PROFIT_LIMIT'],
    'filters': [
        {'filterType': 'PRICE_FILTER', 'minPrice': '0.01', 'maxPrice': '10000', 'tickSize': '0.01'},
        {'filterType': 'LOT_SIZE', 'minQty': '0.0001', 'maxQty': '9000', 'stepSize': '0.0001'},
        {'filterType': 'MARKET_LOT_SIZE', 'minQty': '0', 'maxQty': '100', 'stepSize': '0.00000000'},
        {'filterType': 'NOTIONAL', 'minNotional': '5.00', 'applyMinToMarket': True,
         'maxNotional': '9000000', 'applyMaxToMarket': False},
    ],
}


class Reloj:
    def __init__(self, t=1_800_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeMercado:
    """Mercado sano por defecto; cada test rompe una cosa."""

    def __init__(self, reloj, ask=100.0):
        self.reloj = reloj
        self.info = copy.deepcopy(INFO)
        self.bids = [(ask - 0.01, 50.0)]
        self.asks = [(ask, 50.0), (ask + 0.05, 200.0), (ask + 0.10, 500.0)]
        self.velas_btc = [[0, '100000', '100500', '99800', '100200']] * 60
        self.ticker = {'quoteVolume': '500000000', 'count': 900000}
        self.llamadas = {'info': 0, 'libro': 0, 'ticker': 0, 'velas': 0}
        self.demora_ticker = 0.0
        self.falla_libro = False

    def info_simbolo(self, symbol):
        self.llamadas['info'] += 1
        return self.info

    def libro(self, symbol, limite=100):
        self.llamadas['libro'] += 1
        if self.falla_libro:
            raise TimeoutError('read timed out')
        return {'bids': self.bids, 'asks': self.asks, 'ts': self.reloj()}

    def ticker_24h(self, symbol):
        self.llamadas['ticker'] += 1
        self.reloj.t += self.demora_ticker
        return {**self.ticker, '_ts': self.reloj()}

    def velas(self, symbol, intervalo='1m', limite=60, inicio_ms=None):
        self.llamadas['velas'] += 1
        return self.velas_btc


@pytest.fixture
def reloj():
    return Reloj()


@pytest.fixture
def mercado(reloj):
    return FakeMercado(reloj)


@pytest.fixture
def compuertas(mercado, reloj):
    return CompuertasBinance(mercado, ConfigCompuertas(), reloj=reloj)


def evaluar(c, reloj, monto=200.0, precio_senal=99.8, edad_s=60):
    return c.evaluar_compra('SOLUSDT', monto, precio_senal, reloj() - edad_s)


# ── Redondeos y filtros ──────────────────────────────────────
def test_cuantizar_y_formato():
    assert cuantizar_abajo('0.0000999', '0.00001') == Decimal('0.00009')
    assert cuantizar_abajo(1.23456, '0.01') == Decimal('1.23')
    assert formato(Decimal('0.00009000')) == '0.00009'
    assert formato(Decimal('1E+1')) == '10'
    assert formato(Decimal('0.000')) == '0'


def test_filtros_del_par():
    assert min_nocional_market(INFO) == 5.0
    assert paso_cantidad(INFO, market=True) == Decimal('0.0001')   # MARKET_LOT_SIZE en 0 → LOT_SIZE
    assert paso_precio(INFO) == Decimal('0.01')


# ── Compuertas ───────────────────────────────────────────────
def test_mercado_sano_pasa_todas(compuertas, reloj):
    ev = evaluar(compuertas, reloj)
    assert ev.aprobada, ev.resumen()
    assert [r.nombre for r in ev.resultados] == list(CompuertasBinance.ORDEN)
    assert ev.precio_ref == 100.0


def test_senal_sin_precio_corta_antes_de_pedir_datos(compuertas, mercado, reloj):
    ev = compuertas.evaluar_compra('SOLUSDT', 200, None, None)
    assert not ev.aprobada and ev.fallida.nombre == 'senal'
    assert sum(mercado.llamadas.values()) == 0          # lo barato primero


def test_senal_vieja(compuertas, reloj):
    ev = evaluar(compuertas, reloj, edad_s=3600)
    assert ev.fallida.nombre == 'senal'


def test_par_no_trading(compuertas, mercado, reloj):
    mercado.info['status'] = 'BREAK'
    assert evaluar(compuertas, reloj).fallida.nombre == 'estado_par'


def test_par_sin_oco(compuertas, mercado, reloj):
    mercado.info['ocoAllowed'] = False
    assert 'OCO' in evaluar(compuertas, reloj).fallida.motivo


def test_monto_bajo_el_minimo_nocional(compuertas, reloj):
    ev = evaluar(compuertas, reloj, monto=4.0)
    assert ev.fallida.nombre == 'estado_par' and 'mínimo' in ev.fallida.motivo


def test_freno_de_mercado(compuertas, mercado, reloj):
    mercado.velas_btc = [[0, '100000', '100000', '100000', '100000']] * 59 + \
                        [[0, '104000', '104500', '103900', '104200']]
    ev = evaluar(compuertas, reloj)
    assert ev.fallida.nombre == 'freno_mercado'
    assert ev.fallida.datos['mov_pct'] > 3


def test_freno_se_cachea(compuertas, mercado, reloj):
    evaluar(compuertas, reloj)
    reloj.t += 30
    evaluar(compuertas, reloj)
    assert mercado.llamadas['velas'] == 1
    reloj.t += 61
    evaluar(compuertas, reloj)
    assert mercado.llamadas['velas'] == 2


def test_spread_ancho(compuertas, mercado, reloj):
    mercado.bids = [(99.5, 50.0)]
    assert evaluar(compuertas, reloj).fallida.nombre == 'spread'


def test_libro_que_no_alcanza(compuertas, mercado, reloj):
    mercado.asks = [(100.0, 0.5)]
    ev = evaluar(compuertas, reloj)
    assert ev.fallida.nombre == 'impacto' and 'no alcanza' in ev.fallida.motivo


def test_orden_grande_contra_la_profundidad(compuertas, mercado, reloj):
    mercado.asks = [(100.0, 1.0), (100.5, 1.0)]       # $200 cerca del precio
    ev = evaluar(compuertas, reloj, monto=150.0)
    assert ev.fallida.nombre == 'impacto'


def test_lote_que_se_come_la_posicion(compuertas, mercado, reloj):
    mercado.info['filters'][1]['stepSize'] = '0.1'    # lote de $10 a $100
    ev = evaluar(compuertas, reloj, monto=15.0)
    assert ev.fallida.nombre == 'lote'
    assert ev.fallida.datos['perdida_pct'] > 30


def test_persecucion(compuertas, reloj):
    ev = evaluar(compuertas, reloj, precio_senal=97.0)   # el ask ya está 3 % arriba
    assert ev.fallida.nombre == 'persecucion'


def test_volumen_bajo(compuertas, mercado, reloj):
    mercado.ticker = {'quoteVolume': '1000000', 'count': 900000}
    assert evaluar(compuertas, reloj).fallida.nombre == 'volumen'


def test_datos_viejos_fallan_cerrado(compuertas, mercado, reloj):
    mercado.demora_ticker = 15.0                      # API lenta: el libro quedó viejo
    ev = evaluar(compuertas, reloj)
    assert ev.fallida.nombre == 'frescura' and 'libro' in ev.fallida.motivo


def test_error_de_api_falla_cerrado(compuertas, mercado, reloj):
    mercado.falla_libro = True
    ev = evaluar(compuertas, reloj)
    assert not ev.aprobada
    assert ev.fallida.nombre == 'spread'
    assert 'no se pudo verificar' in ev.fallida.motivo
    assert len(ev.resultados) == 4                    # cortó ahí


def test_config_ignora_claves_desconocidas():
    c = ConfigCompuertas.desde_dict({'spread_max_bps': 3, 'no_existe': 1})
    assert c.spread_max_bps == 3


# ── Riesgo de la cuenta ──────────────────────────────────────
@pytest.fixture
def cuenta(reloj):
    return ControlRiesgoCuenta(ConfigRiesgoCuenta(capital_inicial=1000), archivo=None, reloj=reloj)


def test_escalera(cuenta):
    assert cuenta.fraccion_escalera(500) == 0.20
    assert cuenta.fraccion_escalera(5_000) == 0.10
    assert cuenta.fraccion_escalera(50_000) == 0.05
    assert cuenta.monto_maximo(1000) == pytest.approx(100)   # 1000 → segundo escalón


def test_racha_de_perdidas_pausa(cuenta, reloj):
    for i in range(3):
        cuenta.registrar_compra(f'S{i}', 1.0, 100.0, 100.0)
        cuenta.registrar_cierre(f'S{i}', 90.0)
    puede, motivo = cuenta.puede_abrir()
    assert not puede and 'racha' in motivo
    reloj.t += 46 * 60
    assert cuenta.puede_abrir()[0]


def test_ganancia_corta_la_racha(cuenta):
    for s, salida in (('A', 90.0), ('B', 90.0), ('C', 120.0), ('D', 90.0)):
        cuenta.registrar_compra(s, 1.0, 100.0, 100.0)
        cuenta.registrar_cierre(s, salida)
    assert cuenta.puede_abrir()[0]
    assert cuenta.e['racha'] == 1


def test_perdida_diaria_bloquea_hasta_el_dia_siguiente(cuenta, reloj):
    cuenta.actualizar_dia(1000)
    cuenta.actualizar_dia(940)                        # −6 %
    assert not cuenta.puede_abrir()[0]
    reloj.t += 86_400
    cuenta.actualizar_dia(940)
    assert cuenta.puede_abrir()[0]


def test_reserva_de_ganancias(cuenta, reloj):
    cuenta.actualizar_dia(1000)
    reloj.t += 86_400
    cuenta.actualizar_dia(1100)                       # ganó $100 ayer
    assert cuenta.e['reserva'] == pytest.approx(20)
    assert cuenta.capital_operable() == pytest.approx(980)


def test_estado_persiste(tmp_path, reloj):
    archivo = tmp_path / 'estado.json'
    c1 = ControlRiesgoCuenta(ConfigRiesgoCuenta(capital_inicial=50), archivo=archivo, reloj=reloj)
    c1.registrar_compra('SOLUSDT', 0.1, 10.0, 100.0, oco_id=7)
    c2 = ControlRiesgoCuenta(ConfigRiesgoCuenta(capital_inicial=50), archivo=archivo, reloj=reloj)
    assert c2.posiciones['SOLUSDT']['oco_id'] == 7
    assert c2.e['efectivo'] == pytest.approx(40)
