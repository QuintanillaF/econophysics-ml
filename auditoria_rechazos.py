"""
╔══════════════════════════════════════════════════════════════════╗
║   AUDITORÍA DE RECHAZOS                                          ║
║   ¿Las compuertas están bien calibradas?                         ║
╚══════════════════════════════════════════════════════════════════╝

Cada evaluación de compra (aprobada o rechazada) queda en un archivo
JSONL. Una vez por semana se mira qué pasó con el precio después:

  - Rechazadas que subieron: las ganancias que te costó el checklist.
    Si una compuerta aparece una y otra vez, puede estar muy ajustada.
  - Aprobadas que cayeron: las filtraciones. Cada una es candidata a un
    control nuevo o a ajustar uno existente.

Uso:
  python auditoria_rechazos.py                      # últimos 7 días, 24 h después, ±3 %
  python auditoria_rechazos.py --dias 14 --horizonte 12 --umbral 2
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path


class AuditoriaRechazos:
    def __init__(self, archivo: str = 'auditoria_rechazos.jsonl'):
        self.archivo = Path(archivo)

    def registrar(self, ev, **extra):
        """Guarda una Evaluacion de compuertas_binance."""
        f = ev.fallida
        fila = {
            'ts': ev.ts,
            'fecha': datetime.fromtimestamp(ev.ts).isoformat(timespec='seconds'),  # noqa: DTZ006 (hora local)
            'symbol': ev.symbol,
            'monto_usdt': ev.monto_usdt,
            'precio_senal': ev.precio_senal,
            'precio_ref': ev.precio_ref,
            'aprobada': ev.aprobada,
            'compuerta': f.nombre if f else None,
            'motivo': f.motivo if f else None,
            'resultados': [{'nombre': r.nombre, 'ok': r.ok, 'motivo': r.motivo}
                           for r in ev.resultados],
            **extra,
        }
        with self.archivo.open('a', encoding='utf-8') as fh:
            fh.write(json.dumps(fila, ensure_ascii=False, default=str) + '\n')

    def leer(self, desde_ts: float | None = None) -> list:
        if not self.archivo.exists():
            return []
        filas = []
        for linea in self.archivo.read_text(encoding='utf-8').splitlines():
            if not linea.strip():
                continue
            try:
                fila = json.loads(linea)
            except json.JSONDecodeError:
                continue
            if desde_ts is None or fila.get('ts', 0) >= desde_ts:
                filas.append(fila)
        return filas


def _precio_en(mercado, symbol: str, ts: float, cache: dict) -> float | None:
    """Precio de apertura de la vela de 1 minuto que arranca en `ts`."""
    clave = (symbol, int(ts // 60))
    if clave not in cache:
        v = mercado.velas(symbol, '1m', 1, inicio_ms=int(ts * 1000))
        cache[clave] = float(v[0][1]) if v else None
    return cache[clave]


def revisar(registros: list, mercado, horizonte_h: float = 24, umbral_pct: float = 3.0,
            ahora: float | None = None) -> dict:
    """Clasifica cada evaluación según lo que hizo el precio `horizonte_h` horas después."""
    ahora = time.time() if ahora is None else ahora
    cache: dict = {}
    por_compuerta = defaultdict(lambda: {'rechazos': 0, 'subieron': 0, 'ejemplos': []})
    aprobadas = {'total': 0, 'cayeron': 0, 'ejemplos': []}
    pendientes = sin_precio = 0

    for r in registros:
        objetivo = r['ts'] + horizonte_h * 3600
        if objetivo > ahora:
            pendientes += 1
            continue
        ref = r.get('precio_ref') or r.get('precio_senal')
        try:
            despues = _precio_en(mercado, r['symbol'], objetivo, cache) if ref else None
        except Exception:  # noqa: BLE001 (sin precio → se cuenta aparte)
            despues = None
        if not despues:
            sin_precio += 1
            continue
        ret = (despues / ref - 1) * 100
        ejemplo = {'fecha': r.get('fecha'), 'symbol': r['symbol'], 'retorno_pct': round(ret, 2)}

        if r['aprobada']:
            aprobadas['total'] += 1
            if ret <= -umbral_pct:
                aprobadas['cayeron'] += 1
                aprobadas['ejemplos'].append(ejemplo)
        else:
            g = por_compuerta[r.get('compuerta') or '?']
            g['rechazos'] += 1
            if ret >= umbral_pct:
                g['subieron'] += 1
                g['ejemplos'].append({**ejemplo, 'motivo': r.get('motivo')})

    return {'horizonte_h': horizonte_h, 'umbral_pct': umbral_pct,
            'por_compuerta': dict(por_compuerta), 'aprobadas': aprobadas,
            'pendientes': pendientes, 'sin_precio': sin_precio}


def texto(res: dict) -> str:
    h, u = res['horizonte_h'], res['umbral_pct']
    lineas = [f"AUDITORÍA DE RECHAZOS — precio {h:g} h después, umbral ±{u:g}%", '─' * 60,
              "Rechazadas que después subieron (lo que te costó cada compuerta):"]
    if not res['por_compuerta']:
        lineas.append("  (sin rechazos revisables todavía)")
    for nombre, g in sorted(res['por_compuerta'].items(), key=lambda kv: -kv[1]['subieron']):
        pct = g['subieron'] / g['rechazos'] * 100 if g['rechazos'] else 0
        aviso = '  ← ¿muy ajustada?' if g['rechazos'] >= 5 and pct >= 50 else ''
        lineas.append(f"  {nombre:<14} {g['rechazos']:>4} rechazos │ "
                      f"{g['subieron']:>3} subieron ≥{u:g}% ({pct:.0f}%){aviso}")
    a = res['aprobadas']
    pct = a['cayeron'] / a['total'] * 100 if a['total'] else 0
    lineas += ['', "Aprobadas que después cayeron (filtraciones):",
               f"  {a['total']} aprobadas │ {a['cayeron']} cayeron ≥{u:g}% ({pct:.0f}%)"]
    for e in a['ejemplos'][:10]:
        lineas.append(f"    {e['fecha']}  {e['symbol']:<10} {e['retorno_pct']:+.2f}%")
    lineas += ['', (f"Todavía sin {h:g} h de historia: {res['pendientes']} │ "
                    f"sin precio: {res['sin_precio']}")]
    return '\n'.join(lineas)


def main():
    from compuertas_binance import MercadoPublicoBinance

    ap = argparse.ArgumentParser(description='Auditoría semanal de las compuertas pre-trade')
    ap.add_argument('--archivo', default='auditoria_rechazos.jsonl')
    ap.add_argument('--dias', type=float, default=7)
    ap.add_argument('--horizonte', type=float, default=24, help='horas después de la señal')
    ap.add_argument('--umbral', type=float, default=3.0, help='movimiento en %% que cuenta')
    a = ap.parse_args()

    regs = AuditoriaRechazos(a.archivo).leer(desde_ts=time.time() - a.dias * 86400)
    print(texto(revisar(regs, MercadoPublicoBinance(), a.horizonte, a.umbral)))


if __name__ == '__main__':
    main()
