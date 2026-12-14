"""Flujo cripto del bot de paper trading con Binance simulado (sin red)."""

from __future__ import annotations

import importlib
import time
from decimal import Decimal
from types import SimpleNamespace

import pytest
from test_compuertas_binance import INFO, FakeMercado, Reloj

from compuertas_binance import (
    CompuertasBinance,
    ConfigCompuertas,
    ConfigRiesgoCuenta,
    ControlRiesgoCuenta,
    formato,
)


class FakeBinance:
    """Conector Binance (testnet) simulado. Trae saldos de regalo como el testnet real."""

    def __init__(self, precio=100.0, oco_ok=True):
        self.precio = precio
        self.oco_ok = oco_ok
        self.ordenes, self.ocos, self.cancelados = [], {}, []
        self.listas, self.ordenes_por_id = {}, {}
        self.balances = {'SOL': (500.0, 0.0), 'USDT': (10_000.0, 0.0)}

    def info_simbolo(self, s):
        return INFO

    def get_precio(self, s):
        return self.precio

    def get_balance(self, asset):
        return self.balances.get(asset, (0.0, 0.0))

    def comprar_market_usdt(self, s, usdt):
        qty = (Decimal(str(usdt)) / Decimal(str(self.precio))).quantize(Decimal('0.00000001'))
        self.ordenes.append(('BUY', s, usdt))
        return {'orderId': 1, 'status': 'FILLED', 'executedQty': formato(qty),
                'cummulativeQuoteQty': f'{usdt:.8f}',
                'fills': [{'commission': formato(qty * Decimal('0.001')), 'commissionAsset': 'SOL'}]}

    def vender_market(self, s, cantidad):
        self.ordenes.append(('SELL', s, cantidad))
        return {'orderId': 2, 'status': 'FILLED', 'executedQty': formato(cantidad),
                'cummulativeQuoteQty': str(float(cantidad) * self.precio)}

    def colocar_oco_venta(self, s, cantidad, tp, stop, stop_limite=None):
        if not self.oco_ok:
            return {'error': {'code': -2010, 'msg': 'rechazada'}}
        self.ocos[77] = {'cantidad': cantidad, 'tp': tp, 'stop': stop, 'stop_limite': stop_limite}
        return {'orderListId': 77}

    def estado_oco(self, list_id):
        return self.listas.get(list_id, {'listOrderStatus': 'EXECUTING', 'orders': []})

    def get_orden(self, s, order_id):
        return self.ordenes_por_id[order_id]

    def cancelar_oco(self, s, list_id):
        self.cancelados.append(list_id)
        return {}


@pytest.fixture
def modulo(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)                 # el bot crea paper_trading.log al importarse
    return importlib.import_module('paper_trading_bot_fixed')


@pytest.fixture
def bot(modulo, tmp_path):
    reloj = Reloj(time.time())
    b = modulo.PaperTradingBot.__new__(modulo.PaperTradingBot)
    b.cfg = dict(modulo.CONFIG)
    b.binance = FakeBinance()
    b.mercado = FakeMercado(reloj)
    b.compuertas = CompuertasBinance(b.mercado, ConfigCompuertas(), reloj=reloj)
    b.auditoria = modulo.AuditoriaRechazos(tmp_path / 'auditoria.jsonl')
    b.cuenta_b = ControlRiesgoCuenta(ConfigRiesgoCuenta(capital_inicial=1000), archivo=None)
    b.riesgo = modulo.GestorRiesgo(15_000)
    b.registro = modulo.RegistroTrades(tmp_path / 'trades.json')
    b.kill = modulo.KillSwitchBot(15_000)
    b.sistema_agentes = SimpleNamespace(precios_senal={'SOLUSDT': (99.8, reloj() - 30)})
    return b


def decision(accion='COMPRAR', ticker='SOLUSDT'):
    return SimpleNamespace(ticker=ticker, accion=accion, confianza=0.7)


def test_compra_con_stop_y_take_profit(bot):
    assert bot._ejecutar_crypto(decision())
    assert bot.binance.ordenes == [('BUY', 'SOLUSDT', 100.0)]    # $1000 → escalón del 10 %
    oco = bot.binance.ocos[77]
    assert oco['cantidad'] == Decimal('0.999')                   # 1 SOL − comisión, al stepSize
    assert oco['tp'] == Decimal('110.00') and oco['stop'] == Decimal('95.00')
    assert oco['stop_limite'] is None                            # el par acepta STOP_LOSS
    pos = bot.cuenta_b.posiciones['SOLUSDT']
    assert pos['oco_id'] == 77
    assert bot.cuenta_b.e['efectivo'] == pytest.approx(900)
    assert bot.auditoria.leer()[0]['aprobada']


def test_sin_stop_posible_cierra_en_el_acto(bot):
    bot.binance.oco_ok = False
    assert bot._ejecutar_crypto(decision())
    assert [o[0] for o in bot.binance.ordenes] == ['BUY', 'SELL']
    assert 'SOLUSDT' not in bot.cuenta_b.posiciones
    assert bot.cuenta_b.e['cerradas'][-1]['motivo'] == 'sin stop'


def test_compuerta_que_falla_no_compra_y_queda_auditada(bot):
    bot.sistema_agentes.precios_senal = {}
    assert not bot._ejecutar_crypto(decision())
    assert bot.binance.ordenes == []
    fila = bot.auditoria.leer()[0]
    assert not fila['aprobada'] and fila['compuerta'] == 'senal'


def test_no_compra_dos_veces(bot):
    bot._ejecutar_crypto(decision())
    assert not bot._ejecutar_crypto(decision())
    assert len(bot.binance.ordenes) == 1


def test_saldo_de_regalo_del_testnet_no_cuenta_como_posicion(bot):
    # el testnet trae 500 SOL, pero el bot no compró nada: VENDER no hace nada
    assert not bot._ejecutar_crypto(decision('VENDER'))
    assert bot.binance.ordenes == []


def test_vender_cancela_el_oco_y_vende_solo_lo_del_bot(bot):
    bot._ejecutar_crypto(decision())
    assert bot._ejecutar_crypto(decision('VENDER'))
    assert bot.binance.cancelados == [77]
    assert bot.binance.ordenes[-1] == ('SELL', 'SOLUSDT', Decimal('0.999'))
    assert 'SOLUSDT' not in bot.cuenta_b.posiciones


def test_stop_ejecutado_se_concilia(bot):
    bot._ejecutar_crypto(decision())
    bot.binance.listas[77] = {'listOrderStatus': 'ALL_DONE',
                              'orders': [{'orderId': 10}, {'orderId': 11}]}
    bot.binance.ordenes_por_id = {
        10: {'type': 'STOP_LOSS', 'status': 'FILLED', 'executedQty': '0.999',
             'cummulativeQuoteQty': '94.905'},
        11: {'type': 'LIMIT_MAKER', 'status': 'EXPIRED', 'executedQty': '0',
             'cummulativeQuoteQty': '0'},
    }
    bot._conciliar_posiciones_crypto()
    assert 'SOLUSDT' not in bot.cuenta_b.posiciones
    cierre = bot.cuenta_b.e['cerradas'][-1]
    assert cierre['motivo'] == 'stop loss' and cierre['pnl'] < 0
    assert bot.kill.perd_seq == 1


def test_pausa_por_racha_bloquea_compras(bot):
    bot.cuenta_b.e['pausa_hasta'] = time.time() + 600
    assert not bot._ejecutar_crypto(decision())
    assert bot.binance.ordenes == []
