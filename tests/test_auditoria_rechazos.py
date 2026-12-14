"""Tests de la auditoría de rechazos (sin red)."""

from __future__ import annotations

from auditoria_rechazos import AuditoriaRechazos, revisar, texto
from compuertas_binance import Evaluacion, ResultadoCompuerta

T0 = 1_800_000_000.0


def _ev(symbol, aprobada, ts, compuerta=None, precio=100.0):
    res = [ResultadoCompuerta('senal', True, 'ok')]
    if not aprobada:
        res.append(ResultadoCompuerta(compuerta, False, f'{compuerta} no pasa'))
    return Evaluacion(symbol=symbol, monto_usdt=50, precio_senal=precio, resultados=res,
                      aprobada=aprobada, precio_ref=precio, ts=ts)


class MercadoHistorico:
    """Precio 24 h después: según el símbolo."""
    def __init__(self):
        self.precios = {'SUBE': 110.0, 'CAE': 90.0, 'PLANO': 100.5}

    def velas(self, symbol, intervalo='1m', limite=1, inicio_ms=None):
        return [[inicio_ms, str(self.precios[symbol]), '0', '0', '0']]


def test_registrar_y_leer(tmp_path):
    a = AuditoriaRechazos(tmp_path / 'a.jsonl')
    a.registrar(_ev('SUBE', False, T0, 'spread'), ticker='SUBE', confianza=0.7)
    a.registrar(_ev('CAE', True, T0 + 10))
    filas = a.leer()
    assert len(filas) == 2
    assert filas[0]['compuerta'] == 'spread' and filas[0]['confianza'] == 0.7
    assert filas[1]['aprobada'] and filas[1]['compuerta'] is None
    assert len(a.leer(desde_ts=T0 + 5)) == 1


def test_revisar_clasifica(tmp_path):
    a = AuditoriaRechazos(tmp_path / 'a.jsonl')
    a.registrar(_ev('SUBE', False, T0, 'persecucion'))   # rechazada y subió 10 %
    a.registrar(_ev('PLANO', False, T0, 'persecucion'))  # rechazada, se movió poco
    a.registrar(_ev('CAE', True, T0))                    # aprobada y cayó 10 %
    a.registrar(_ev('SUBE', True, T0 + 90_000))          # todavía sin 24 h

    res = revisar(a.leer(), MercadoHistorico(), horizonte_h=24, umbral_pct=3, ahora=T0 + 100_000)
    g = res['por_compuerta']['persecucion']
    assert g['rechazos'] == 2 and g['subieron'] == 1
    assert res['aprobadas'] == {'total': 1, 'cayeron': 1, 'ejemplos': res['aprobadas']['ejemplos']}
    assert res['pendientes'] == 1
    assert 'persecucion' in texto(res)
