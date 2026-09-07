"""
╔══════════════════════════════════════════════════════════════════╗
║   SERVIDOR WEB — FastAPI                                        ║
║   v2.0 — Usa DataLayer (Binance + CoinGecko + yfinance)         ║
╚══════════════════════════════════════════════════════════════════╝

CORRER:
  python server.py
  → http://localhost:8000
  → http://localhost:8000/docs  (API interactiva)

INSTALACIÓN:
  pip install fastapi uvicorn yfinance requests numpy scipy pandas scikit-learn
"""

import sys
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn, json, numpy as np, pandas as pd
from datetime import datetime
from pathlib import Path
import warnings; warnings.filterwarnings('ignore')

# Las consolas de Windows son cp1252 y rompen con los caracteres de caja del banner.
try:
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
except (AttributeError, ValueError):
    pass

from data_layer import get_data_layer, normalizar_ticker, TOP_10_BINANCE, TOP_10_YF, WATCHLIST

# ── App ───────────────────────────────────────────────────────
app = FastAPI(title="Trading Dashboard — Econofísica + ML", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

static_dir = Path("static"); static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")


@app.on_event("startup")
def _precalentar_senales():
    """Calcula la barra de señales en un hilo al arrancar, así la primera carga
    del dashboard la encuentra cacheada."""
    import threading
    threading.Thread(target=lambda: get_señales(""), daemon=True).start()

# ── Modelos de request ────────────────────────────────────────
class AnalisisRequest(BaseModel):
    ticker: str
    periodo: str = "1y"

class PortafolioRequest(BaseModel):
    tickers: list[str]
    periodo: str = "1y"

class StressRequest(BaseModel):
    tickers: list[str]
    periodo: str = "3y"
    valor: float = 1_000_000.0

class VaRRequest(BaseModel):
    ticker: str
    periodo: str = "5y"          # el backtest walk-forward necesita historia larga
    confianza: float = 0.99
    ventana: int = 250           # ventana rodante estándar de Basilea
    valor: float = 1_000_000.0
    incluir_t: bool = True       # el backtest Student-t es lento (ajusta ν en cada ventana)

# ── Cache ─────────────────────────────────────────────────────
_cache: dict = {}
CACHE_MIN = 15

def cache_ok(key: str, mins: float = CACHE_MIN) -> bool:
    if key not in _cache: return False
    edad = (datetime.now() - datetime.fromisoformat(_cache[key].get('timestamp','2000-01-01'))).total_seconds() / 60
    return edad < mins

# ── ML helpers (inline, sin imports externos complejos) ───────
def calcular_features_inline(df: pd.DataFrame) -> pd.DataFrame:
    c = df['close'].squeeze(); r = np.log(c/c.shift(1)); f = pd.DataFrame(index=df.index)
    def hv(s):
        if len(s)<20 or np.std(s)<1e-10: return 0.5
        d=np.cumsum(s-s.mean()); return float(np.clip(np.log((d.max()-d.min())/np.std(s))/np.log(len(s)),0,1))
    f['hurst']      = r.rolling(63).apply(hv, raw=True); f['fractal_dim'] = 2-f['hurst']
    v21=r.rolling(21).std()*np.sqrt(252); v63=r.rolling(63).std()*np.sqrt(252)
    f['vol_ratio']  = v21/(v63+1e-10); f['regimen_vol']=(v21>v63.rolling(63).median()).astype(int)
    f['tsallis_q']  = (1+2/(r.rolling(63).kurt().abs()+3)).clip(1.0,2.5)
    d2=c.diff(); g=d2.clip(lower=0).rolling(14).mean(); p=(-d2.clip(upper=0)).rolling(14).mean()
    f['rsi']        = 100-(100/(1+g/(p+1e-10)))
    m20=c.rolling(20).mean(); s20=c.rolling(20).std()
    f['bb_pos']     = (c-(m20-2*s20))/(4*s20+1e-10)-0.5
    for n in [5,10,21]: f[f'mom_{n}']=r.rolling(n).sum()
    f['vol_5']=r.rolling(5).std(); f['ret_lag1']=r.shift(1); f['ret_lag2']=r.shift(2)
    return f

def entrenar_modelo_inline(df: pd.DataFrame):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.calibration import CalibratedClassifierCV

    precios  = df['close'].squeeze()
    features = calcular_features_inline(df)

    labels = pd.Series(0, index=precios.index)
    p = precios.values; n = len(p); umbral = 0.025; horizonte = 5
    for i in range(n-horizonte):
        p0=p[i]
        for j in range(1,horizonte+1):
            if i+j>=n: break
            if p[i+j]>=p0*(1+umbral): labels.iloc[i]=1; break
            if p[i+j]<=p0*(1-umbral): labels.iloc[i]=-1; break

    idx = features.index.intersection(labels.index)
    X=features.loc[idx].dropna(); y=labels.loc[X.index]
    mask=~y.isna(); X,y=X[mask],y[mask]
    if len(X)<100: return None,None,None

    cols=list(X.columns); scaler=StandardScaler()
    clf=RandomForestClassifier(n_estimators=200,max_depth=4,min_samples_leaf=20,class_weight='balanced',random_state=42,n_jobs=-1)
    modelo=CalibratedClassifierCV(clf,cv=3,method='sigmoid')
    modelo.fit(scaler.fit_transform(X),y)
    return modelo, scaler, cols

_modelos: dict = {}


# ══════════════════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════════════════

@app.get("/", response_class=HTMLResponse)
async def root():
    p = static_dir/"index.html"
    return FileResponse(p) if p.exists() else HTMLResponse("<h1>Copiá index.html en static/</h1>")

@app.get("/api/health")
async def health():
    dl = get_data_layer()
    return {
        "status": "ok",
        "timestamp": datetime.now().isoformat(),
        "fuentes": {
            "yfinance":   dl.yf.disponible,
            "binance":    dl.binance.disponible,
            "coingecko":  dl.coingecko.disponible,
        }
    }

@app.post("/api/analizar")
async def analizar_activo(req: AnalisisRequest):
    """Análisis completo de un activo. Funciona con BTCUSDT, BTC-USD, AAPL, etc."""
    ticker = req.ticker.upper().strip()
    key    = f"{ticker}_{req.periodo}"

    if cache_ok(key, 4): return _cache[key]

    dl   = get_data_layer()
    info = normalizar_ticker(ticker)

    horizonte = 'corto' if req.periodo in ['1mo','3mo'] else 'mediano'
    df = dl.get_ohlcv(ticker, horizonte, req.periodo)
    if df.empty:
        raise HTTPException(404, f"Sin datos para {ticker}")

    c = df['close'].squeeze(); r = np.log(c/c.shift(1)).dropna()

    # Estadísticas
    vol_anual = float(r.std()*np.sqrt(252))
    ret_anual = float((1+r.mean())**252-1)
    sharpe    = float(r.mean()/r.std()*np.sqrt(252))
    peak      = c.cummax(); max_dd = float(((c-peak)/peak).min())
    var_95    = float(np.percentile(r,5))

    # Hurst
    H = dl._hurst(r.values)
    hurst_señal = 'PERSISTENTE' if H>0.55 else 'REVERSIVO' if H<0.45 else 'ALEATORIO'
    hurst_color = 'green' if H>0.55 else 'orange' if H<0.45 else 'gray'
    hurst_desc  = ('Tendencias duraderas — trend following' if H>0.55 else
                   'Mean-reverting — comprar caídas' if H<0.45 else 'Sin edge claro')

    # Régimen
    vol_r   = r.rolling(21).std()*np.sqrt(252)
    vol_act = float(vol_r.iloc[-1]); vol_med = float(vol_r.median())
    regimen = 'ESTRÉS' if vol_act>vol_med else 'CALMA'

    # Señal ML
    señal_ml = {'accion':'CALCULANDO','prob':0.0,'confianza':''}
    if ticker not in _modelos:
        m,s,cols = entrenar_modelo_inline(df)
        if m: _modelos[ticker] = {'modelo':m,'scaler':s,'cols':cols}

    if ticker in _modelos:
        md = _modelos[ticker]
        feat = calcular_features_inline(df)[md['cols']].iloc[-1:].fillna(0)
        pred = int(md['modelo'].predict(md['scaler'].transform(feat))[0])
        prob = md['modelo'].predict_proba(md['scaler'].transform(feat))[0]
        clases = list(md['modelo'].classes_)
        pp = float(prob[clases.index(pred)]) if pred in clases else 0.5
        señal_ml = {
            'accion': {1:'COMPRAR',-1:'VENDER',0:'ESPERAR'}[pred],
            'prob':   round(pp,3),
            'confianza': 'ALTA' if pp>0.65 else 'MEDIA' if pp>0.55 else 'BAJA',
            'color':  'green' if pred==1 else 'red' if pred==-1 else 'gray',
        }

    # Precio actual
    precio_actual = dl.get_precio_actual(ticker)

    # Extra crypto: orderbook + ballenas + Fear&Greed + microestructura de perpetuos
    extra = {}
    if info['es_crypto']:
        if info['binance'] and dl.binance.disponible:
            ob = dl.binance.get_orderbook_ratio(info['binance'])
            extra['orderbook_ratio']  = ob
            extra['presion_orderbook']= 'COMPRADORA' if ob>1.2 else 'VENDEDORA' if ob<0.8 else 'NEUTRAL'
            bw = dl.binance.get_trades_grandes(info['binance'])
            extra['ballenas'] = bw
            micro = dl.binance.get_microestructura_cripto(info['binance'])
            if micro.get('disponible'):
                extra['microestructura'] = micro
        if dl.coingecko.disponible:
            fg = dl.coingecko.fear_and_greed()
            extra['fear_greed'] = fg

    # Series para gráfico (últimos 180 días)
    tail = min(180, len(c))
    ph   = c.tail(tail); vh = vol_r.tail(tail); hh = r.rolling(63).apply(lambda s: dl._hurst(s.values) if len(s)>20 else 0.5, raw=False).tail(tail)
    reg_h = (vh>vol_med).astype(int)

    resultado = {
        'ticker': ticker, 'timestamp': datetime.now().isoformat(), 'periodo': req.periodo,
        'fuente': 'binance' if (info['es_crypto'] and dl.binance.disponible) else 'yfinance',
        'precio_actual': precio_actual,
        'stats': {
            'retorno_anual': round(ret_anual*100,2), 'vol_anual': round(vol_anual*100,2),
            'sharpe': round(sharpe,3), 'max_drawdown': round(max_dd*100,2),
            'var_95_diario': round(var_95*100,2), 'n_dias': len(r),
        },
        'hurst': {'valor':round(H,4),'señal':hurst_señal,'color':hurst_color,'desc':hurst_desc},
        'regimen': {'estado':regimen,'color':'red' if regimen=='ESTRÉS' else 'green',
                    'vol_actual':round(vol_act*100,2),'vol_mediana':round(vol_med*100,2)},
        'señal_ml': señal_ml,
        'extra_crypto': extra,
        'series': {
            'fechas':  [str(d.date()) for d in ph.index],
            'precios': [round(float(p),4) for p in ph.values],
            'vol':     [round(float(v)*100,2) if not np.isnan(v) else 0 for v in vh.values],
            'regimen': [int(rv) for rv in reg_h.values],
            'hurst':   [round(float(hv),3) if not np.isnan(hv) else 0.5 for hv in hh.values],
        }
    }
    _cache[key] = resultado
    return resultado


@app.get("/api/macro")
async def get_macro():
    """Datos macro del mercado crypto: Fear&Greed, dominancia BTC, top 10."""
    dl = get_data_layer()
    return dl.get_macro_crypto()


@app.get("/api/mercado")
def get_mercado():
    """Régimen macro / cross-asset tradicional.

    Curva de tasas, VIX term structure, spread de crédito (proxy), dólar y un
    score de régimen risk-on / risk-off. Distinto de /api/macro, que es
    sentimiento cripto. Los datos macro cambian a diario, así que se cachean
    con TTL largo.
    """
    key = "mercado_macro"
    if cache_ok(key, 30):
        return _cache[key]
    from analisis_macro import AnalisisMacro

    resultado = AnalisisMacro().cargar().to_dict()
    if not resultado.get("disponible"):
        raise HTTPException(503, "No se pudieron descargar los datos macro (yfinance)")
    _cache[key] = resultado
    return resultado


@app.get("/api/señales")
def get_señales(tickers: str = ""):
    """Señales rápidas para múltiples activos.

    Sin el parámetro `tickers` usa la watchlist completa (20 acciones + 20 cripto).
    Endpoint síncrono (`def`) para no bloquear el event loop mientras recorre ~40
    activos; el resultado se cachea 15 min.
    """
    dl    = get_data_layer()
    lista = [t.strip().upper() for t in tickers.split(",") if t.strip()] or list(WATCHLIST)
    lista = lista[:60]

    key = "senales_" + ",".join(lista)
    if cache_ok(key, 4):
        return _cache[key]

    def _una_senal(ticker: str):
        try:
            info = normalizar_ticker(ticker)
            df   = dl.get_ohlcv(ticker, 'corto', '3mo')
            if df.empty: return None

            c = df['close'].squeeze(); r = np.log(c/c.shift(1)).dropna()
            precio = dl.get_precio_actual(ticker) or float(c.iloc[-1])
            H      = dl._hurst(r.values)
            vol    = float(r.std()*np.sqrt(252)*100)
            ret_1m = float(r.tail(21).sum()*100)
            ret_1s = float(r.tail(5).sum()*100)
            v21    = r.rolling(21).std()*np.sqrt(252)
            reg    = 'ESTRÉS' if float(v21.iloc[-1])>float(v21.median()) else 'CALMA'
            señal  = ('↑' if H>0.55 and reg=='CALMA' else '↓' if reg=='ESTRÉS' else '→')

            extra = {}
            if info['es_crypto'] and info['binance'] and dl.binance.disponible:
                t24  = dl.binance.get_ticker_24h(info['binance'])
                if t24.get('cambio_24h'): ret_1m = t24['cambio_24h']
                ob   = dl.binance.get_orderbook_ratio(info['binance'])
                extra['ob_ratio'] = ob
                extra['ob_presion'] = 'COMPRADORA' if ob>1.2 else 'VENDEDORA' if ob<0.8 else 'NEUTRAL'

            return {'ticker':ticker,'precio':round(precio,4),'ret_1s':round(ret_1s,2),
                    'ret_1m':round(ret_1m,2),'vol_anual':round(vol,1),'hurst':round(H,3),
                    'regimen':reg,'señal':señal,'extra':extra}
        except Exception:
            return None

    # Paralelo: el cuello de botella es la descarga por activo (I/O), no la CPU.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=10) as pool:
        por_ticker = dict(zip(lista, pool.map(_una_senal, lista)))
    res = [por_ticker[t] for t in lista if por_ticker[t] is not None]  # conserva el orden

    resultado = {'señales': res, 'timestamp': datetime.now().isoformat()}
    _cache[key] = resultado
    return resultado


@app.post("/api/portfolio")
async def analizar_portfolio(req: PortafolioRequest):
    """Optimización de portafolio con entropía máxima."""
    from scipy.optimize import minimize as sci_min

    dl = get_data_layer()
    tickers = [t.upper().strip() for t in req.tickers]
    rets = {}

    for t in tickers:
        r = dl.get_retornos(t, 'mediano', req.periodo)
        if not r.empty: rets[t] = r

    if len(rets) < 2:
        raise HTTPException(400, "Se necesitan al menos 2 activos válidos")

    df = pd.DataFrame(rets).dropna(); n = len(df.columns)
    cov = df.cov().values; mu = df.mean().values*252

    def obj(w):
        ent = -np.sum(w*np.log(w+1e-10)); rsk = w@cov@w*252
        return -ent + 2.0*rsk

    res = sci_min(obj, np.ones(n)/n, method='SLSQP',
                   bounds=[(0.02,0.60)]*n, constraints=[{'type':'eq','fun':lambda w: np.sum(w)-1}],
                   options={'maxiter':1000})
    pesos = res.x

    corr  = df.corr()
    ret_p = float(np.sum(mu*pesos)); vol_p = float(np.sqrt(pesos@cov@pesos*252))

    return {
        'tickers': tickers, 'timestamp': datetime.now().isoformat(),
        'pesos':   {t:round(float(p),4) for t,p in zip(tickers,pesos)},
        'metricas':{'retorno_anual_est':round(ret_p*100,2),'volatilidad_anual':round(vol_p*100,2),
                    'sharpe_ratio':round(ret_p/vol_p if vol_p>0 else 0,3),
                    'entropia':round(float(-np.sum(pesos*np.log(pesos+1e-10))),3),
                    'entropia_maxima':round(float(np.log(n)),3)},
        'correlacion':{'tickers':list(corr.columns),'matrix':[[round(float(v),3) for v in row] for row in corr.values]}
    }


@app.post("/api/var")
def analizar_var(req: VaRRequest):
    """Value at Risk + backtesting regulatorio para un activo.

    Corre los tres estimadores de VaR (histórico, paramétrico normal/Student-t,
    Monte Carlo), el Expected Shortfall, y un backtest walk-forward con los tests
    supervisores (Kupiec, Christoffersen, cobertura condicional) + semáforo de Basilea.

    Endpoint síncrono (`def`, no `async`): FastAPI lo corre en un threadpool para no
    bloquear el event loop, porque el ajuste de la t en cada ventana es lento.
    El resultado se cachea 15 min.
    """
    from varengine import (
        Portfolio, compare_methods, expected_shortfall, run_full_backtest,
    )

    ticker = req.ticker.upper().strip()
    key = f"var_{ticker}_{req.periodo}_{req.confianza}_{req.ventana}_{req.incluir_t}"
    if cache_ok(key, 60):
        return _cache[key]

    dl = get_data_layer()
    df = dl.get_ohlcv(ticker, 'largo', req.periodo)
    if df.empty:
        raise HTTPException(404, f"Sin datos para {ticker}")

    precios = df[['close']].copy()
    precios.columns = [ticker]
    precios = precios[precios[ticker] > 0].dropna()

    try:
        book = Portfolio(precios, value=req.valor)
    except ValueError as e:
        raise HTTPException(400, f"No se pudo construir la cartera: {e}")

    retornos = book.returns
    if len(retornos) <= req.ventana:
        raise HTTPException(
            400,
            f"Historia insuficiente: {len(retornos)} días de retornos disponibles, "
            f"se necesitan más de {req.ventana} para el backtest walk-forward. "
            f"Probá un período más largo.",
        )

    # ── 1. Comparación de los cinco estimadores ───────────────────────────
    comp = compare_methods(book.asset_returns, book.w, req.confianza,
                           portfolio_value=req.valor)
    metodos = [
        {
            'metodo':    idx,
            'var_pct':   round(float(row['VaR']) * 100, 3),
            'es_pct':    round(float(row['ES']) * 100, 3),
            'var_monto': round(float(row['VaR_amount']), 2),
            'es_monto':  round(float(row['ES_amount']), 2),
            'nota':      row['note'],
        }
        for idx, row in comp.iterrows()
    ]

    # ── componente VaR: ¿de dónde viene el riesgo? ──────────────────────
    try:
        cv = book.component_var(req.confianza, distribution="normal")
        componentes = [
            {
                'activo':         idx,
                'marginal_pct':   round(float(r['marginal']) * 100, 3),
                'componente_pct': round(float(r['component']) * 100, 3),
                'share':          round(float(r['component_pct']) * 100, 1),
            }
            for idx, r in cv.iterrows()
        ]
    except ValueError:
        componentes = []

    # ── modelo de factores (solo equity) ───────────────────────────────
    factor_model = None
    if not normalizar_ticker(ticker)['es_crypto']:
        from varengine import fit_factor_model
        for src in ('fama_french', 'style'):
            try:
                fm = fit_factor_model(retornos, source=src)
                factor_model = {
                    'source':       src,
                    'r_squared':    round(fm.r_squared, 3),
                    'alpha_anual_pct': round(fm.alpha_annual * 100, 2),
                    'alpha_tstat':  round(fm.alpha_tstat, 2),
                    'idiosincratico_pct': round(fm.idiosyncratic_share * 100, 1),
                    'betas': [
                        {'factor': f, 'beta': round(float(fm.betas[f]), 3),
                         'tstat': round(float(fm.tstats[f]), 2),
                         'riesgo_pct': round(float(fm.risk_contribution.get(f, 0)) * 100, 1)}
                        for f in fm.betas.index
                    ],
                }
                break
            except Exception:
                continue

    # ── 2. Backtest walk-forward + tests supervisores (VaR y ES) ─────────
    def _backtest(metodo: str, dist: str, etiqueta: str) -> dict:
        out = run_full_backtest(retornos, window=req.ventana, confidence=req.confianza,
                                method=metodo, distribution=dist)
        k, c, cc, es, b = (out['kupiec'], out['christoffersen'],
                           out['conditional_coverage'], out['es_test'], out['basel'])
        return {
            'modelo':         etiqueta,
            'n_dias':         out['n_days'],
            'n_excepciones':  out['n_exceptions'],
            'tasa_obs_pct':   round(out['exception_rate'] * 100, 3),
            'tasa_esp_pct':   round(out['expected_rate'] * 100, 3),
            'kupiec': {
                'lr': round(k.statistic, 3), 'p_value': round(k.p_value, 4),
                'rechaza': bool(k.reject), 'detalle': k.detail,
            },
            'christoffersen': {
                'lr': round(c.statistic, 3), 'p_value': round(c.p_value, 4),
                'rechaza': bool(c.reject), 'detalle': c.detail,
            },
            'cobertura_condicional': {
                'lr': round(cc.statistic, 3), 'p_value': round(cc.p_value, 4),
                'rechaza': bool(cc.reject),
            },
            'es_test': {
                'z2': round(es.statistic, 3), 'p_value': round(es.p_value, 4),
                'rechaza': bool(es.reject), 'detalle': es.detail,
            },
            'basel': {
                'zona': b['zone'],
                'multiplicador_capital': b['capital_multiplier'],
                'incremento': b['multiplier_increment'],
                'lectura': b['reading'],
            },
        }

    backtests = [
        _backtest('historical', 'normal', 'Simulación histórica'),
        _backtest('parametric', 'normal', 'Paramétrico — normal'),
        _backtest('fhs', 'ewma', 'Filtered historical (EWMA)'),
    ]
    if req.incluir_t:
        backtests.append(_backtest('parametric', 't', 'Paramétrico — Student-t'))

    orden_zona = {'GREEN': 0, 'YELLOW': 1, 'RED': 2}
    peor = max(backtests, key=lambda bt: orden_zona.get(bt['basel']['zona'], 0))

    resultado = {
        'ticker':           ticker,
        'timestamp':        datetime.now().isoformat(),
        'periodo':          req.periodo,
        'confianza':        req.confianza,
        'ventana':          req.ventana,
        'valor_portfolio':  req.valor,
        'n_observaciones':  len(retornos),
        'es_975_pct':       round(expected_shortfall(retornos, 0.975) * 100, 3),
        'metodos':          metodos,
        'componentes':      componentes,
        'factor_model':     factor_model,
        'backtests':        backtests,
        'resumen': {
            'spread_metodos_pct': round((comp['VaR'].max() / comp['VaR'].min() - 1) * 100, 1),
            'peor_zona_basel':    peor['basel']['zona'],
            'peor_modelo':        peor['modelo'],
            'peor_multiplicador': peor['basel']['multiplicador_capital'],
        },
    }
    _cache[key] = resultado
    return resultado


@app.get("/api/agentes")
def agentes_señales(tickers: str = "AAPL,NVDA,MSFT,TSLA,AMZN,META,BTC-USD,ETH-USD,SOL-USD,BNB-USD"):
    """Debate Bull/Bear/Risk para múltiples activos.

    El debate hace análisis real por activo (~3-5 s c/u), así que se limita a 10 y
    el resultado se cachea 15 min. Endpoint síncrono para no bloquear el loop.
    """
    from sistema_agentes import SistemaAgentes
    lista = [t.strip().upper() for t in tickers.split(",") if t.strip()][:10]
    key = "agentes_" + ",".join(lista)
    if cache_ok(key, 10):
        return _cache[key]
    try:
        sistema = SistemaAgentes(lista, capital_inicial=100_000)
        decisiones = sistema.analizar_todos(verbose=False)
        resultado = {
            'decisiones': [
                {'ticker':d.ticker,'accion':d.accion,'confianza':d.confianza,
                 'kelly':d.kelly_fraccion,'vetado':d.vetado,'timestamp':d.timestamp}
                for d in decisiones
            ],
            'macro': sistema.dl.get_macro_crypto() if any(normalizar_ticker(t)['es_crypto'] for t in lista) else {},
            'timestamp': datetime.now().isoformat(),
        }
        _cache[key] = resultado
        return resultado
    except Exception as e:
        raise HTTPException(500, str(e))


@app.post("/api/stress")
def stress_testing(req: StressRequest):
    """Stress testing de una cartera: replay histórico + shocks + reverse stress.

    Usa varengine.stress. La primera corrida baja historia de factores desde 2007
    (SPY, IEF, HYG, DXY, GLD, oil, BTC) y la cachea.
    """
    from varengine import Portfolio, reverse_stress, run_stress_suite

    tickers = [t.upper().strip() for t in req.tickers][:8]
    key = f"stress_{'_'.join(sorted(tickers))}_{req.periodo}_{req.valor}"
    if cache_ok(key, 60):
        return _cache[key]

    dl = get_data_layer()
    series = {}
    for t in tickers:
        s = dl.get_ohlcv(t, 'largo', req.periodo)
        if not s.empty:
            series[t] = s['close'].squeeze()
    if not series:
        raise HTTPException(404, f"Sin datos para {', '.join(tickers)}")

    prices = pd.DataFrame(series).dropna()
    if len(prices) < 60:
        raise HTTPException(400, "Historia insuficiente para estimar betas de factores")
    prices = prices[(prices > 0).all(axis=1)]

    try:
        book = Portfolio(prices, value=req.valor)
        suite = run_stress_suite(book)
        rev = reverse_stress(book, target_loss_pct=0.10, direction="risk_off")
    except (ValueError, ImportError) as e:
        raise HTTPException(400, f"No se pudo correr el stress: {e}")

    escenarios = [
        {
            'escenario':    idx,
            'tipo':         row['kind'],
            'pnl_pct':      round(float(row['pnl_pct']) * 100, 2),
            'pnl_monto':    round(float(row['pnl_amount']), 0) if pd.notna(row['pnl_amount']) else None,
            'peor_dia_pct': round(float(row['worst_day_pct']) * 100, 2) if pd.notna(row['worst_day_pct']) else None,
            'max_dd_pct':   round(float(row['max_drawdown_pct']) * 100, 2) if pd.notna(row['max_drawdown_pct']) else None,
            'detalle':      row['detail'],
        }
        for idx, row in suite.iterrows()
    ]
    resultado = {
        'tickers':    list(series.keys()),
        'valor':      req.valor,
        'timestamp':  datetime.now().isoformat(),
        'escenarios': escenarios,
        'reverse': {
            'objetivo_pct': -10,
            'detalle':      rev.detail,
            'movimientos':  {k: round(v * 100, 1) for k, v in rev.factor_moves.items()},
        },
    }
    _cache[key] = resultado
    return resultado


@app.get("/api/burbuja/{ticker}")
def detectar_burbuja(ticker: str, periodo: str = "2y"):
    """Detección de burbuja por el modelo LPPLS de Sornette.

    Ajusta ln P(t) = A + B(tc-t)^m + C(tc-t)^m cos(w ln(tc-t) + phi) por evolución
    diferencial. Devuelve el score, el tiempo crítico y las series para graficar.
    """
    ticker = ticker.upper().strip()
    key = f"burbuja_{ticker}_{periodo}"
    if cache_ok(key, 60):
        return _cache[key]

    from econofisica_mediano_largo_plazo import DetectorBurbuja

    dl = get_data_layer()
    df = dl.get_ohlcv(ticker, 'largo', periodo)
    if df.empty:
        raise HTTPException(404, f"Sin datos para {ticker}")
    precios = df['close'].squeeze().dropna()
    precios = precios[precios > 0]
    if len(precios) < 120:
        raise HTTPException(400, f"Historia insuficiente ({len(precios)} días, se necesitan >= 120)")

    det = DetectorBurbuja(precios)
    res = det.ajustar(n_intentos=25)
    curva = det.curva_ajustada()

    tail = min(300, len(precios))
    resultado = {
        'ticker':         ticker,
        'periodo':        periodo,
        'timestamp':      datetime.now().isoformat(),
        'es_burbuja':     bool(res['es_burbuja']),
        'confianza':      round(float(res['confianza_burbuja']), 3),
        'tc_dias':        int(res['tc_dias_desde_hoy']),
        'interpretacion': res['interpretacion'].strip(),
        'params': {
            'm':     round(float(res['m']), 4),
            'omega': round(float(res['omega']), 4),
            'B':     round(float(res['B']), 4),
        },
        'series': {
            'fechas':  [str(d.date()) for d in precios.index[-tail:]],
            'precio':  [round(float(p), 4) for p in precios.values[-tail:]],
            'lppls':   [round(float(c), 4) for c in curva[-tail:]] if curva is not None else [],
        },
    }
    _cache[key] = resultado
    return resultado


@app.get("/api/qft/{ticker}")
def analisis_qft(ticker: str, periodo: str = "2y"):
    """QFT / mecánica cuántica aplicada al mercado — EXPERIMENTAL.

    Ajusta un pozo de potencial cuántico a la distribución de retornos: rigidez
    del pozo (omega), qué tan blandas son las paredes (colas gruesas), dónde está
    el precio en el pozo y la fuerza cuántica que lo empuja al centro.
    """
    ticker = ticker.upper().strip()
    key = f"qft_{ticker}_{periodo}"
    if cache_ok(key, 30):
        return _cache[key]

    from qft_analysis import quantum_well_analysis

    dl = get_data_layer()
    df = dl.get_ohlcv(ticker, 'largo', periodo)
    if df.empty:
        raise HTTPException(404, f"Sin datos para {ticker}")
    c = df['close'].squeeze().dropna()
    r = np.log(c / c.shift(1)).dropna().to_numpy().ravel()
    if r.size < 150:
        raise HTTPException(400, f"Historia insuficiente ({r.size} retornos, se necesitan >= 150)")

    try:
        res = quantum_well_analysis(r)
    except ValueError as e:
        raise HTTPException(400, str(e))

    resultado = {'ticker': ticker, 'periodo': periodo,
                 'timestamp': datetime.now().isoformat(), **res}
    _cache[key] = resultado
    return resultado


@app.get("/api/backtest-agentes/{ticker}")
def backtest_agentes_endpoint(ticker: str, periodo: str = "5y", costo_pct: float = 0.0025):
    """Backtest walk-forward del sistema de agentes sobre la historia, con costos,
    Deflated Sharpe y PBO. Lento (~1-2 min); se cachea 60 min."""
    ticker = ticker.upper().strip()
    key = f"btagentes_{ticker}_{periodo}_{costo_pct}"
    if cache_ok(key, 60):
        return _cache[key]

    from backtest_agentes import backtest_agentes, pbo_agentes, resumen_backtest

    dl = get_data_layer()
    df = dl.get_ohlcv(ticker, "largo", periodo)
    if df.empty:
        raise HTTPException(404, f"Sin datos para {ticker}")
    try:
        res = backtest_agentes(df, ticker, costo_pct=costo_pct)
        m = resumen_backtest(res)
        pbo = pbo_agentes(df, ticker, costo_pct)
    except ValueError as e:
        raise HTTPException(400, str(e))

    eq = res.equity
    bh = res.buy_hold
    paso = max(1, len(eq) // 250)
    resultado = {
        "ticker": ticker, "periodo": periodo, "costo_pct": costo_pct,
        "timestamp": datetime.now().isoformat(),
        "metricas": {k: v for k, v in m.items() if k != "deflated_sharpe"},
        "deflated_sharpe": m["deflated_sharpe"],
        "pbo": pbo.get("pbo"),
        "pbo_configs": pbo.get("n_configs"),
        "trades": res.trades.assign(
            entrada=res.trades["entrada"].astype(str) if len(res.trades) else [],
            salida=res.trades["salida"].astype(str) if len(res.trades) else [],
        ).tail(12).to_dict("records") if len(res.trades) else [],
        "curva": {
            "fechas": [str(d.date()) for d in eq.index[::paso]],
            "estrategia": [round(float(v), 4) for v in eq.values[::paso]],
            "buy_hold": [round(float(v), 4) for v in bh.values[::paso]],
        },
    }
    _cache[key] = resultado
    return resultado


@app.get("/api/entrenar/{ticker}")
async def entrenar(ticker: str, background_tasks: BackgroundTasks):
    """Entrena el modelo ML en background."""
    ticker = ticker.upper()
    dl     = get_data_layer()
    def _train():
        df = dl.get_ohlcv(ticker, 'mediano', '2y')
        if not df.empty:
            m,s,cols = entrenar_modelo_inline(df)
            if m: _modelos[ticker] = {'modelo':m,'scaler':s,'cols':cols}
    background_tasks.add_task(_train)
    return {'status':'entrenando','ticker':ticker}


@app.get("/api/trades")
async def get_trades():
    p = Path("trades_log.json")
    if p.exists():
        with open(p) as f: return {"trades": json.load(f)[-50:]}
    return {"trades": []}


# ══════════════════════════════════════════════════════════════
# BOT DE PAPER TRADING (control desde el dashboard)
# ══════════════════════════════════════════════════════════════
import threading

_BOT_CONFIG_FILE = Path("bot_config.json")
_bot = {
    "running": False, "thread": None, "stop": threading.Event(),
    "obj": None, "ultimo_ciclo": None, "intervalo_min": 60, "log": [],
}


def _bot_config_default() -> dict:
    """CONFIG del bot con las keys en blanco (paper / testnet forzados)."""
    return {
        "ALPACA_API_KEY": "", "ALPACA_SECRET_KEY": "",
        "ALPACA_BASE_URL": "https://paper-api.alpaca.markets",
        "BINANCE_API_KEY": "", "BINANCE_SECRET_KEY": "", "BINANCE_TESTNET": True,
        "CAPITAL_PAPER": 15000, "CAPITAL_BINANCE": 50,
        "MAX_POSICION_PCT": 0.10, "STOP_LOSS_PCT": 0.05, "TAKE_PROFIT_PCT": 0.10,
        "MIN_CONFIANZA": 0.55, "COOLDOWN_HORAS": 4,
        "STOCKS_PAPER": ["AAPL", "NVDA", "TSLA", "SPY", "MSFT", "AMZN", "GOOGL", "META", "AMD", "PLTR"],
        "CRYPTO_PAPER": ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT",
                         "DOGEUSDT", "ADAUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT"],
        "LOG_FILE": "paper_trading.log", "TRADES_FILE": "trades_log.json",
        "INTERVALO_MIN": 60,
    }


def _bot_config_cargar() -> dict:
    cfg = _bot_config_default()
    if _BOT_CONFIG_FILE.exists():
        try:
            cfg.update(json.loads(_BOT_CONFIG_FILE.read_text(encoding="utf-8")))
        except Exception:
            pass
    # nunca dejar que el dashboard apunte a real
    cfg["BINANCE_TESTNET"] = True
    cfg["ALPACA_BASE_URL"] = "https://paper-api.alpaca.markets"
    return cfg


def _bot_config_sin_secrets(cfg: dict) -> dict:
    out = dict(cfg)
    for k in ("ALPACA_API_KEY", "ALPACA_SECRET_KEY", "BINANCE_API_KEY", "BINANCE_SECRET_KEY"):
        out[k] = "········" + cfg.get(k, "")[-4:] if cfg.get(k) else ""
    return out


def _bot_log(msg: str):
    _bot["log"].append(f"{datetime.now():%H:%M:%S}  {msg}")
    _bot["log"] = _bot["log"][-40:]


def _bot_loop(bot, stop_event: threading.Event, intervalo_min: int):
    _bot_log(f"bot arrancado, ciclo cada {intervalo_min} min")
    while not stop_event.is_set():
        try:
            bot.ciclo_completo()
            _bot["ultimo_ciclo"] = datetime.now().isoformat()
            _bot_log("ciclo completado")
        except Exception as e:  # el ciclo nunca debe matar el hilo
            _bot_log(f"ERROR en ciclo: {e}")
        stop_event.wait(intervalo_min * 60)
    _bot_log("bot detenido")


class BotConfigRequest(BaseModel):
    config: dict


@app.get("/api/bot/status")
def bot_status():
    cfg = _bot_config_cargar()
    estado = {
        "running": _bot["running"],
        "ultimo_ciclo": _bot["ultimo_ciclo"],
        "intervalo_min": _bot["intervalo_min"],
        "config": _bot_config_sin_secrets(cfg),
        "keys_ok": {
            "alpaca": bool(cfg["ALPACA_API_KEY"] and cfg["ALPACA_SECRET_KEY"]),
            "binance": bool(cfg["BINANCE_API_KEY"] and cfg["BINANCE_SECRET_KEY"]),
        },
        "log": _bot["log"][-15:],
        "alpaca": {}, "binance": {}, "posiciones": [],
    }
    bot = _bot["obj"]
    if bot is not None:
        try:
            estado["alpaca"] = bot.alpaca.get_cuenta() or {}
            estado["posiciones"] = bot.alpaca.get_posiciones() or []
        except Exception:
            pass
        try:
            estado["binance"] = bot.binance.get_cuenta() or {}
        except Exception:
            pass
    p = Path("trades_log.json")
    estado["trades"] = json.loads(p.read_text())[-15:] if p.exists() else []
    return estado


@app.post("/api/bot/config")
def bot_config_guardar(req: BotConfigRequest):
    cfg = _bot_config_cargar()
    # solo campos conocidos; ignorar keys enmascaradas (empiezan con ·)
    for k, v in req.config.items():
        if k not in _bot_config_default():
            continue
        if isinstance(v, str) and v.startswith("·"):
            continue
        cfg[k] = v
    cfg["BINANCE_TESTNET"] = True
    cfg["ALPACA_BASE_URL"] = "https://paper-api.alpaca.markets"
    _BOT_CONFIG_FILE.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return {"status": "guardado", "config": _bot_config_sin_secrets(cfg)}


@app.post("/api/bot/start")
def bot_start():
    if _bot["running"]:
        return {"status": "ya estaba corriendo"}
    cfg = _bot_config_cargar()
    if not (cfg["ALPACA_API_KEY"] or cfg["BINANCE_API_KEY"]):
        raise HTTPException(400, "Cargá al menos las API keys de Alpaca o de Binance testnet primero")

    from paper_trading_bot_fixed import PaperTradingBot

    try:
        bot = PaperTradingBot(cfg)
        bot._init_agentes()
    except Exception as e:
        raise HTTPException(500, f"No se pudo crear el bot: {e}")

    _bot["obj"] = bot
    _bot["intervalo_min"] = int(cfg.get("INTERVALO_MIN", 60))
    _bot["stop"] = threading.Event()
    _bot["thread"] = threading.Thread(
        target=_bot_loop, args=(bot, _bot["stop"], _bot["intervalo_min"]), daemon=True
    )
    _bot["running"] = True
    _bot["thread"].start()
    return {"status": "arrancado", "intervalo_min": _bot["intervalo_min"]}


@app.post("/api/bot/stop")
def bot_stop():
    if not _bot["running"]:
        return {"status": "no estaba corriendo"}
    _bot["stop"].set()
    _bot["running"] = False
    return {"status": "detenido"}


@app.post("/api/bot/ciclo")
def bot_ciclo_manual():
    """Corre un ciclo ahora mismo (sin arrancar el loop)."""
    cfg = _bot_config_cargar()
    if not (cfg["ALPACA_API_KEY"] or cfg["BINANCE_API_KEY"]):
        raise HTTPException(400, "Cargá las API keys primero")
    from paper_trading_bot_fixed import PaperTradingBot
    try:
        bot = _bot["obj"]
        if bot is None:
            bot = PaperTradingBot(cfg); bot._init_agentes(); _bot["obj"] = bot
        bot.ciclo_completo()
        _bot["ultimo_ciclo"] = datetime.now().isoformat()
        _bot_log("ciclo manual completado")
    except Exception as e:
        raise HTTPException(500, str(e))
    return {"status": "ciclo ejecutado"}


# ══════════════════════════════════════════════════════════════
# ARRANCAR
# ══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("\n" + "═"*55)
    print("  TRADING DASHBOARD v2.0")
    print("  Binance REST + CoinGecko + yfinance")
    print("═"*55)
    print("   http://localhost:8000")
    print("   http://localhost:8000/docs")
    print("    Ctrl+C para detener")
    print("═"*55 + "\n")
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=True, log_level="warning")
