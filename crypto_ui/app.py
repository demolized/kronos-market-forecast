"""Minimal multi-asset forecasting UI powered by Kronos.

Flask server that:
  * searches assets across classes — crypto via Binance's full spot universe,
    equities/ETFs/forex/indices/commodities/funds via Yahoo Finance;
  * fetches live OHLCV from the matching provider (Yahoo timestamps shifted to
    exchange-local time; 4h bars resampled from 1h since Yahoo lacks them);
  * runs Kronos (small or base, CPU) for probabilistic candlestick forecasts:
    N sampled paths -> mean candles + p10/p90 close band, with future
    timestamps generated session-aware so stock forecasts skip closed hours;
  * serves a single-page UI. Data is only fetched on explicit user action.
"""
import datetime
import json
import os
import re
import sys
import threading
import time
import urllib.parse
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from flask import Flask, jsonify, request, send_file

REPO_ROOT = Path(__file__).resolve().parent.parent / "Kronos"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "roughness_lab"))

from model import Kronos, KronosTokenizer, KronosPredictor

try:  # surface-roughness texture metric for forecasts (ties into roughness_lab)
    from roughness import roughness_params
except Exception:
    roughness_params = None

BINANCE_HOSTS = [
    "https://data-api.binance.vision",  # public market-data domain
    "https://api.binance.com",
]
# Binance geo-blocks US IPs (HTTP 451) — hosted Spaces run there, so fall back
# to MEXC, whose public /api/v3 mirrors Binance's format and symbol names.
MEXC_HOST = "https://api.mexc.com"
MEXC_INTERVAL = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "60m", "4h": "4h", "1d": "1d"}
YAHOO_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
YAHOO_CLASS = {
    "EQUITY": "Equity", "ETF": "ETF", "INDEX": "Index", "CURRENCY": "Forex",
    "FUTURE": "Commodity", "MUTUALFUND": "Fund", "CRYPTOCURRENCY": "Crypto",
}
INTERVALS = {"1m": 60, "5m": 300, "15m": 15 * 60, "1h": 3600, "4h": 4 * 3600, "1d": 24 * 3600}
YAHOO_FETCH = {  # ui interval -> (yahoo interval, range); 4h is resampled from 1h
    "1m": ("1m", "7d"),
    "5m": ("5m", "60d"),
    "15m": ("15m", "60d"),
    "1h": ("60m", "730d"),
    "4h": ("60m", "730d"),
    "1d": ("1d", "5y"),
}
LOOKBACK = 400      # context bars fed to the model (max_context is 512)
MAX_HORIZON = 96
N_PATHS = 5         # sampled forecast paths per request
ANALYZER_PATHS = 4  # sampled paths per cell in the portfolio analyzer matrix
ANALYZER_T = 1.0
ANALYZER_TOP_P = 0.9
ANALYSES_DIR = Path(__file__).resolve().parent / "analyses"

MODELS = {
    "small": {"model_id": "NeoQuasar/Kronos-small", "tokenizer_id": "NeoQuasar/Kronos-Tokenizer-base"},
    "base": {"model_id": "NeoQuasar/Kronos-base", "tokenizer_id": "NeoQuasar/Kronos-Tokenizer-base"},
}

app = Flask(__name__)
_predict_lock = threading.Lock()
_load_lock = threading.Lock()
_predictors: dict = {}


def get_predictor(name: str) -> KronosPredictor:
    """Return the predictor for a model size, loading it on first use."""
    with _load_lock:
        if name not in _predictors:
            cfg = MODELS[name]
            print(f"Loading Kronos-{name} (CPU)...")
            tok = KronosTokenizer.from_pretrained(cfg["tokenizer_id"])
            mdl = Kronos.from_pretrained(cfg["model_id"])
            tok.eval()
            mdl.eval()
            _predictors[name] = KronosPredictor(mdl, tok, device="cpu", max_context=512)
            print(f"Kronos-{name} ready.")
        return _predictors[name]


get_predictor("small")  # warm the default model at startup; "base" loads lazily


# --------------------------------------------------------------------------
# Asset search
# --------------------------------------------------------------------------
_binance_cache = {"ts": 0.0, "symbols": []}


def binance_universe() -> list:
    """All TRADING spot symbols on Binance, cached for an hour."""
    if time.time() - _binance_cache["ts"] > 3600 or not _binance_cache["symbols"]:
        for host in BINANCE_HOSTS:
            try:
                r = requests.get(f"{host}/api/v3/exchangeInfo", timeout=20)
                r.raise_for_status()
                _binance_cache["symbols"] = [
                    {"symbol": s["symbol"], "base": s["baseAsset"], "quote": s["quoteAsset"]}
                    for s in r.json()["symbols"]
                    if s.get("status") == "TRADING" and s.get("isSpotTradingAllowed")
                ]
                _binance_cache["ts"] = time.time()
                break
            except Exception:
                continue
        if not _binance_cache["symbols"]:  # Binance unreachable (e.g. 451): use MEXC
            try:
                r = requests.get(f"{MEXC_HOST}/api/v3/exchangeInfo", timeout=20)
                r.raise_for_status()
                _binance_cache["symbols"] = [
                    {"symbol": s["symbol"], "base": s["baseAsset"], "quote": s["quoteAsset"]}
                    for s in r.json()["symbols"]
                    if s.get("status") == "1" and s.get("isSpotTradingAllowed")
                ]
                _binance_cache["ts"] = time.time()
            except Exception:
                pass
    return _binance_cache["symbols"]


def search_binance(q: str, limit: int = 8) -> list:
    q = q.upper().replace("/", "")
    quote_rank = {"USDT": 0, "USDC": 1, "FDUSD": 2, "BTC": 3, "ETH": 4}
    scored = []
    for s in binance_universe():
        sym, base = s["symbol"], s["base"]
        if q == base:
            score = 0
        elif base.startswith(q):
            score = 1
        elif q == sym:
            score = 2
        elif sym.startswith(q):
            score = 3
        elif q in sym:
            score = 4
        else:
            continue
        scored.append((score, quote_rank.get(s["quote"], 5), len(sym), s))
    scored.sort(key=lambda t: t[:3])
    return [
        {"provider": "binance", "symbol": s["symbol"], "name": f"{s['base']}/{s['quote']}",
         "klass": "Crypto", "exchange": "Binance"}
        for *_, s in scored[:limit]
    ]


def search_yahoo(q: str, limit: int = 8) -> list:
    try:
        r = requests.get(
            "https://query1.finance.yahoo.com/v1/finance/search",
            params={"q": q, "quotesCount": limit, "newsCount": 0},
            headers=YAHOO_UA, timeout=10,
        )
        r.raise_for_status()
        quotes = r.json().get("quotes", [])
    except Exception:
        return []
    out = []
    for it in quotes:
        sym, qt = it.get("symbol"), it.get("quoteType", "")
        if not sym or qt == "CRYPTOCURRENCY":  # crypto is served by Binance
            continue
        out.append({
            "provider": "yahoo", "symbol": sym,
            "name": it.get("shortname") or it.get("longname") or sym,
            "klass": YAHOO_CLASS.get(qt, qt.title() or "Other"),
            "exchange": it.get("exchDisp") or it.get("exchange") or "Yahoo",
        })
    return out


# --------------------------------------------------------------------------
# Market data
# --------------------------------------------------------------------------
def validate(provider: str, symbol: str, interval: str) -> None:
    if interval not in INTERVALS:
        raise ValueError("Invalid interval")
    if provider == "binance":
        if not re.fullmatch(r"[A-Z0-9]{5,14}", symbol):
            raise ValueError("Invalid symbol")
    elif provider == "yahoo":
        if not re.fullmatch(r"[A-Za-z0-9.^=\-]{1,20}", symbol):
            raise ValueError("Invalid symbol")
    else:
        raise ValueError("Invalid provider")


def fetch_binance(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    n = min(limit + 1, 1000)
    last_err, rows = None, None
    for host in BINANCE_HOSTS:
        try:
            r = requests.get(f"{host}/api/v3/klines",
                             params={"symbol": symbol, "interval": interval, "limit": n},
                             timeout=15)
            if r.status_code == 400:
                raise ValueError(f"Unknown symbol {symbol}")
            r.raise_for_status()
            rows = r.json()
            break
        except ValueError:
            raise
        except Exception as e:
            last_err = e
    if rows is None:  # Binance unreachable (e.g. 451 geo-block): try MEXC
        try:
            r = requests.get(f"{MEXC_HOST}/api/v3/klines",
                             params={"symbol": symbol, "interval": MEXC_INTERVAL[interval], "limit": n},
                             timeout=15)
            if r.status_code == 400:
                raise ValueError(f"Unknown symbol {symbol}")
            r.raise_for_status()
            rows = r.json()
        except ValueError:
            raise
        except Exception:
            raise RuntimeError(f"Market data unavailable: {last_err}")

    df = pd.DataFrame(
        [
            {
                "time": int(row[0] // 1000),
                "open": float(row[1]), "high": float(row[2]),
                "low": float(row[3]), "close": float(row[4]),
                "volume": float(row[5]),
                "amount": float(row[7]),  # quote-asset volume
            }
            for row in rows
        ]
    )
    # Drop the still-forming newest candle so the context is closed bars only.
    if len(df) and df["time"].iloc[-1] + INTERVALS[interval] > time.time():
        df = df.iloc[:-1]
    return df.tail(limit).reset_index(drop=True)


def fetch_yahoo(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    y_itv, y_range = YAHOO_FETCH[interval]
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(symbol)}"
    r = requests.get(
        url,
        params={"interval": y_itv, "range": y_range, "includePrePost": "false"},
        headers=YAHOO_UA, timeout=20,
    )
    if r.status_code in (400, 404):
        raise ValueError(f"Unknown symbol {symbol}")
    r.raise_for_status()
    chart = r.json()["chart"]
    if chart.get("error"):
        raise ValueError(chart["error"].get("description", "Yahoo error"))
    res = chart["result"][0]
    ts = res.get("timestamp") or []
    if not ts:
        raise ValueError(f"No data for {symbol} at this interval")
    quote = res["indicators"]["quote"][0]
    gmtoff = int(res["meta"].get("gmtoffset", 0))

    # Shift to exchange-local time: sessions render sanely and the model's
    # temporal embedding sees natural trading hours.
    df = pd.DataFrame({
        "time": [int(t) + gmtoff for t in ts],
        "open": quote["open"], "high": quote["high"],
        "low": quote["low"], "close": quote["close"],
        "volume": quote["volume"],
    })
    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    df["volume"] = df["volume"].astype(float).fillna(0.0)
    df["amount"] = df["volume"] * df[["open", "high", "low", "close"]].mean(axis=1)

    if interval == "4h":  # Yahoo has no native 4h: aggregate hourly bars
        d = df.set_index(pd.to_datetime(df["time"], unit="s"))
        d = d.resample("4h").agg(
            {"open": "first", "high": "max", "low": "min",
             "close": "last", "volume": "sum", "amount": "sum"}
        ).dropna(subset=["open"])
        d["time"] = d.index.astype("int64") // 10 ** 9
        df = d.reset_index(drop=True)[["time", "open", "high", "low", "close", "volume", "amount"]]

    # Drop the still-forming bar (compare in exchange-local time).
    if len(df) and df["time"].iloc[-1] + INTERVALS[interval] > time.time() + gmtoff:
        df = df.iloc[:-1]

    # Yahoo appends a session-close snapshot (e.g. a 16:00 bar after the
    # 15:30 hourly bar). Its phase is off the bar grid and would corrupt
    # both the chart and the forecast-timestamp pattern, so drop trailing
    # bars that are neither step-spaced nor phase-aligned with the grid.
    step = INTERVALS[interval]
    while len(df) > 1:
        t_last, t_prev = int(df["time"].iloc[-1]), int(df["time"].iloc[-2])
        if t_last - t_prev == step or t_last % step == t_prev % step:
            break
        df = df.iloc[:-1]
    return df.tail(limit).reset_index(drop=True)


def fetch(provider: str, symbol: str, interval: str, limit: int = LOOKBACK) -> pd.DataFrame:
    if provider == "binance":
        return fetch_binance(symbol, interval, limit)
    return fetch_yahoo(symbol, interval, limit)


def future_timestamps(times: pd.Series, horizon: int, step: int, is_247: bool = False) -> list:
    """Continue the series' own session pattern: only emit future times whose
    (weekday, time-of-day) slot occurs in history. 24/7 markets pass through
    unchanged; stock forecasts skip nights, weekends and other closed hours."""
    if is_247:
        t = int(times.iloc[-1])
        return [t + i * step for i in range(1, horizon + 1)]
    dt = pd.to_datetime(times, unit="s")
    counts = pd.Series(list(zip(dt.dt.weekday, dt.dt.hour, dt.dt.minute))).value_counts()
    # Ignore one-off slots (data anomalies, half-days) so they can't skew the pattern.
    slots = set(counts[counts >= 2].index) or set(counts.index)
    out, t = [], int(times.iloc[-1])
    for _ in range(horizon * 80):
        t += step
        d = pd.Timestamp(t, unit="s")
        if (d.weekday(), d.hour, d.minute) in slots:
            out.append(t)
            if len(out) == horizon:
                break
    while len(out) < horizon:  # safety net for sparse/irregular histories
        out.append((out[-1] if out else int(times.iloc[-1])) + step)
    return out


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.route("/")
def index():
    return send_file(Path(__file__).resolve().parent / "index.html")


@app.route("/tracker")
def tracker_page():
    return send_file(Path(__file__).resolve().parent / "tracker.html")


@app.route("/api/search")
def api_search():
    q = request.args.get("q", "").strip()
    if not q:
        return jsonify({"results": []})
    return jsonify({"results": (search_binance(q) + search_yahoo(q))[:14]})


@app.route("/api/klines")
def api_klines():
    provider = request.args.get("provider", "binance")
    symbol = request.args.get("symbol", "").strip()
    interval = request.args.get("interval", "1h")
    try:
        validate(provider, symbol, interval)
        df = fetch(provider, symbol, interval)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 502
    return jsonify({
        "symbol": symbol,
        "interval": interval,
        "candles": df.drop(columns="amount").to_dict("records"),
    })


@app.route("/api/batch-quotes", methods=["POST"])
def api_batch_quotes():
    """Fetch latest price, 24h change, and sparkline data for multiple tickers.

    Accepts {"tickers": [{"provider": ..., "symbol": ...}, ...]}.
    Returns {"quotes": [{"symbol", "provider", "price", "change_pct", "sparkline", "time"}, ...]}.
    Capped at 20 tickers per request to keep latency reasonable.
    """
    body = request.get_json(force=True)
    tickers = body.get("tickers", [])
    results = []
    for t in tickers[:20]:
        prov = str(t.get("provider", ""))
        sym = str(t.get("symbol", ""))
        try:
            validate(prov, sym, "1h")
            df = fetch(prov, sym, "1h", limit=50)
            if len(df) < 2:
                results.append({"symbol": sym, "provider": prov, "error": "insufficient data"})
                continue
            last_close = float(df["close"].iloc[-1])
            t_last = int(df["time"].iloc[-1])
            # 24h-ago reference close
            day_ago_ts = t_last - 86400
            ref = df[df["time"] <= day_ago_ts]
            ref_close = float(ref["close"].iloc[-1]) if len(ref) else float(df["close"].iloc[0])
            chg = (last_close / ref_close - 1.0) * 100.0
            results.append({
                "symbol": sym, "provider": prov,
                "price": last_close,
                "change_pct": round(chg, 4),
                "sparkline": [float(v) for v in df["close"].tolist()],
                "time": t_last,
            })
        except Exception as e:
            results.append({"symbol": sym, "provider": prov, "error": str(e)})
    return jsonify({"quotes": results})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    body = request.get_json(force=True)
    provider = str(body.get("provider", "binance"))
    symbol = str(body.get("symbol", "")).strip()
    interval = str(body.get("interval", "1h"))
    horizon = int(body.get("horizon", 24))
    model_name = str(body.get("model", "small"))

    try:
        validate(provider, symbol, interval)
        if not 1 <= horizon <= MAX_HORIZON:
            raise ValueError(f"Horizon must be 1..{MAX_HORIZON}")
        if model_name not in MODELS:
            raise ValueError(f"Unknown model '{model_name}'")
        df = fetch(provider, symbol, interval)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 502

    if len(df) < 64:
        return jsonify({"error": "Not enough history for this asset/interval"}), 400

    fut = future_timestamps(df["time"], horizon, INTERVALS[interval], is_247=(provider == "binance"))
    x_df = df[["open", "high", "low", "close", "volume", "amount"]]
    x_ts = pd.Series(pd.to_datetime(df["time"], unit="s"))
    y_ts = pd.Series(pd.to_datetime(fut, unit="s"))

    predictor = get_predictor(model_name)  # may download/load on first use
    t0 = time.time()
    with _predict_lock:
        pred_dfs = predictor.predict_batch(
            df_list=[x_df] * N_PATHS,
            x_timestamp_list=[x_ts] * N_PATHS,
            y_timestamp_list=[y_ts] * N_PATHS,
            pred_len=horizon,
            T=1.0,
            top_p=0.9,
            sample_count=1,
            verbose=False,
        )
    elapsed = time.time() - t0

    cols = ["open", "high", "low", "close", "volume"]
    paths = np.stack([p[cols].to_numpy(dtype=np.float64) for p in pred_dfs])  # (N, H, 5)
    paths[:, :, 4] = np.clip(paths[:, :, 4], 0, None)
    mean = paths.mean(axis=0)

    fc_candles = []
    for i in range(horizon):
        o, h, l, c, v = mean[i]
        h, l = max(h, o, c), min(l, o, c)  # keep wicks enclosing the body after averaging
        fc_candles.append({
            "time": fut[i],
            "open": float(o), "high": float(h), "low": float(l),
            "close": float(c), "volume": float(v),
        })

    close_paths = paths[:, :, 3]
    p10 = np.percentile(close_paths, 10, axis=0)
    p90 = np.percentile(close_paths, 90, axis=0)

    last_close = float(df["close"].iloc[-1])
    pct = lambda v: (v / last_close - 1.0) * 100.0

    return jsonify({
        "context": df.drop(columns="amount").to_dict("records"),
        "forecast": {
            "candles": fc_candles,
            "p10": [{"time": t, "value": float(v)} for t, v in zip(fut, p10)],
            "p90": [{"time": t, "value": float(v)} for t, v in zip(fut, p90)],
        },
        "stats": {
            "last_close": last_close,
            "end_close": float(mean[-1, 3]),
            "delta_pct": pct(float(mean[-1, 3])),
            "band_lo_pct": pct(float(p10[-1])),
            "band_hi_pct": pct(float(p90[-1])),
            "paths": N_PATHS,
            "model": model_name,
            "elapsed_s": round(elapsed, 1),
        },
    })


# --------------------------------------------------------------------------
# Portfolio analyzer: forecast a ticker across intervals x horizons x models
# --------------------------------------------------------------------------
_jobs: dict = {}
_jobs_lock = threading.Lock()

# Standalone matrix renderer embedded in saved HTML reports.
_REPORT_JS = r"""
function cellColor(d){const t=Math.max(-1,Math.min(1,d/3));
  const a=(0.10+Math.abs(t)*0.45).toFixed(3);
  return t>=0?`rgba(22,199,132,${a})`:`rgba(234,57,67,${a})`;}
function fp(v){return (v>=0?'+':'')+v.toFixed(2)+'%';}
function render(){const app=document.getElementById('app');const S=DATA.summary||{};let h='';
  if(S.n){h+="<h2>Consensus</h2><div class='meta'>"+S.bullish+" bullish · "+S.bearish+
    " bearish of "+S.n+" · avg "+fp(S.avg_delta_pct)+" · avg band "+S.avg_band_width_pct.toFixed(2)+"%";
    if(S.model_agreement!=null)h+=" · models agree "+Math.round(S.model_agreement*100)+"%";h+="</div>";}
  const idx={};DATA.results.forEach(r=>{idx[r.interval+'|'+r.horizon+'|'+r.model]=r;});
  DATA.models.forEach(m=>{h+="<h2>Kronos-"+m+" — expected move (p10…p90)</h2>";
    h+="<table><tr><th>interval \\ horizon</th>"+DATA.horizons.map(x=>"<th>"+x+" bars</th>").join('')+"</tr>";
    DATA.intervals.forEach(iv=>{h+="<tr><th>"+iv+"</th>";DATA.horizons.forEach(x=>{
      const r=idx[iv+'|'+x+'|'+m];
      if(!r||r.error){h+="<td class='sub'>"+(r&&r.error?'err':'—')+"</td>";return;}
      h+="<td style='background:"+cellColor(r.delta_pct)+"'><div class='cell'>"+fp(r.delta_pct)+
        "</div><div class='sub'>"+fp(r.band_lo_pct)+"…"+fp(r.band_hi_pct)+"</div></td>";});h+="</tr>";});
    h+="</table>";});
  app.innerHTML=h;}
render();
"""


def _texture_pct(close_paths: np.ndarray) -> float:
    """Median surface-roughness Ra (%) across forecast paths — 'predicted
    choppiness'. Falls back to std of per-bar % moves if roughness_lab is
    unavailable or the path is too short."""
    vals = []
    for path in close_paths:
        if roughness_params is not None and len(path) >= 6:
            try:
                vals.append(roughness_params(path, max(4, len(path) // 6)).ra)
                continue
            except Exception:
                pass
        rets = np.diff(path) / path[:-1] * 100.0
        vals.append(float(np.std(rets)) if len(rets) else 0.0)
    return float(np.median(vals)) if vals else 0.0


def _sign(x: float, flat: float = 0.05) -> int:
    return 1 if x > flat else (-1 if x < -flat else 0)


def _summarize(results: list, intervals: list, horizons: list, models: list) -> dict:
    cells = [r for r in results if "delta_pct" in r]
    if not cells:
        return {"n": 0}
    deltas = [r["delta_pct"] for r in cells]
    bull = sum(1 for d in deltas if d > 0.05)
    bear = sum(1 for d in deltas if d < -0.05)
    agreement, max_div = None, None
    if "small" in models and "base" in models:
        idx = {(r["interval"], r["horizon"], r["model"]): r for r in cells}
        agree = comp = 0
        divs = []
        for iv in intervals:
            for h in horizons:
                a, b = idx.get((iv, h, "small")), idx.get((iv, h, "base"))
                if a and b:
                    comp += 1
                    if _sign(a["delta_pct"]) == _sign(b["delta_pct"]):
                        agree += 1
                    divs.append({"interval": iv, "horizon": h,
                                 "small": a["delta_pct"], "base": b["delta_pct"],
                                 "gap": abs(a["delta_pct"] - b["delta_pct"])})
        agreement = (agree / comp) if comp else None
        max_div = max(divs, key=lambda d: d["gap"]) if divs else None
    most_bull = max(cells, key=lambda r: r["delta_pct"])
    most_bear = min(cells, key=lambda r: r["delta_pct"])
    return {
        "n": len(cells), "bullish": bull, "bearish": bear,
        "avg_delta_pct": float(np.mean(deltas)),
        "median_delta_pct": float(np.median(deltas)),
        "avg_band_width_pct": float(np.mean([r["band_hi_pct"] - r["band_lo_pct"] for r in cells])),
        "model_agreement": agreement,
        "max_divergence": max_div,
        "most_bullish": {k: most_bull[k] for k in ("interval", "horizon", "model", "delta_pct")},
        "most_bearish": {k: most_bear[k] for k in ("interval", "horizon", "model", "delta_pct")},
    }


def _run_analysis(job_id, provider, symbol, intervals, horizons, models):
    job = _jobs[job_id]
    try:
        max_h = max(horizons)
        # Fetch each interval once; record per-interval failures without aborting.
        data, fetch_err = {}, {}
        for iv in intervals:
            try:
                df = fetch(provider, symbol, iv)
                if len(df) < 64:
                    raise ValueError("not enough history")
                data[iv] = df
            except Exception as e:
                fetch_err[iv] = str(e)

        for iv in intervals:
            if iv not in data:
                for model_name in models:
                    job["results"].append({"interval": iv, "model": model_name,
                                           "error": fetch_err.get(iv, "unavailable")})
                    job["done_forecasts"] += 1
                continue
            df = data[iv]
            last_close = float(df["close"].iloc[-1])
            fut = future_timestamps(df["time"], max_h, INTERVALS[iv], is_247=(provider == "binance"))
            x_df = df[["open", "high", "low", "close", "volume", "amount"]]
            x_ts = pd.Series(pd.to_datetime(df["time"], unit="s"))
            y_ts = pd.Series(pd.to_datetime(fut, unit="s"))

            for model_name in models:
                job["current"] = f"{symbol} · {iv} · Kronos-{model_name}"
                try:
                    predictor = get_predictor(model_name)
                    t0 = time.time()
                    with _predict_lock:
                        preds = predictor.predict_batch(
                            df_list=[x_df] * ANALYZER_PATHS,
                            x_timestamp_list=[x_ts] * ANALYZER_PATHS,
                            y_timestamp_list=[y_ts] * ANALYZER_PATHS,
                            pred_len=max_h, T=ANALYZER_T, top_p=ANALYZER_TOP_P,
                            sample_count=1, verbose=False,
                        )
                    elapsed = time.time() - t0
                    # (paths, max_h) close matrix; slice the prefix for each horizon
                    closes = np.stack([p["close"].to_numpy(dtype=np.float64) for p in preds])
                    for h in horizons:
                        sub = closes[:, :h]
                        mean_close = sub.mean(axis=0)
                        end = float(mean_close[-1])
                        lo, hi = np.percentile(sub[:, -1], [10, 90])
                        delta = (end / last_close - 1.0) * 100.0
                        job["results"].append({
                            "interval": iv, "horizon": h, "model": model_name,
                            "last_close": last_close, "end_close": end,
                            "delta_pct": delta,
                            "band_lo_pct": (lo / last_close - 1.0) * 100.0,
                            "band_hi_pct": (hi / last_close - 1.0) * 100.0,
                            "texture_pct": _texture_pct(sub),
                            "trend": "up" if delta > 0.05 else ("down" if delta < -0.05 else "flat"),
                        })
                    job["done_forecasts"] += 1
                    job["elapsed_total"] += elapsed
                except Exception as e:
                    for h in horizons:
                        job["results"].append({"interval": iv, "horizon": h,
                                               "model": model_name, "error": str(e)})
                    job["done_forecasts"] += 1

        job["summary"] = _summarize(job["results"], intervals, horizons, models)
        job["status"] = "done"
        job["current"] = "complete"
    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)


@app.route("/analyzer")
def analyzer_page():
    return send_file(Path(__file__).resolve().parent / "analyzer.html")


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    body = request.get_json(force=True)
    provider = str(body.get("provider", "binance"))
    symbol = str(body.get("symbol", "")).strip()
    intervals = [i for i in body.get("intervals", []) if i in INTERVALS]
    horizons = sorted({int(h) for h in body.get("horizons", []) if 1 <= int(h) <= MAX_HORIZON})
    models = [m for m in body.get("models", []) if m in MODELS]

    if not symbol or not intervals or not horizons or not models:
        return jsonify({"error": "Need a symbol and at least one interval, horizon, and model"}), 400
    try:
        for iv in intervals:
            validate(provider, symbol, iv)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400

    job_id = uuid.uuid4().hex[:12]
    _jobs[job_id] = {
        "id": job_id, "status": "running", "provider": provider, "symbol": symbol,
        "intervals": intervals, "horizons": horizons, "models": models,
        "total_forecasts": len(intervals) * len(models),
        "done_forecasts": 0, "results": [], "summary": None, "error": None,
        "current": "starting…", "elapsed_total": 0.0,
        "started": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    threading.Thread(target=_run_analysis,
                     args=(job_id, provider, symbol, intervals, horizons, models),
                     daemon=True).start()
    return jsonify({"job_id": job_id, "total_forecasts": _jobs[job_id]["total_forecasts"]})


@app.route("/api/analyze/<job_id>")
def api_analyze_status(job_id):
    job = _jobs.get(job_id)
    if not job:
        return jsonify({"error": "unknown job"}), 404
    return jsonify({k: job[k] for k in (
        "id", "status", "symbol", "provider", "intervals", "horizons", "models",
        "total_forecasts", "done_forecasts", "results", "summary", "error",
        "current", "elapsed_total", "started")})


@app.route("/analyses/<path:name>")
def serve_analysis(name):
    """Serve a previously saved analysis (HTML report or JSON)."""
    target = (ANALYSES_DIR / name).resolve()
    if ANALYSES_DIR.resolve() not in target.parents or not target.exists():
        return jsonify({"error": "not found"}), 404
    return send_file(target)


@app.route("/api/analyze/<job_id>/save", methods=["POST"])
def api_analyze_save(job_id):
    job = _jobs.get(job_id)
    if not job:
        return jsonify({"error": "unknown job"}), 404
    if job["status"] != "done":
        return jsonify({"error": "analysis not finished"}), 400
    ANALYSES_DIR.mkdir(exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    base = f"{job['symbol']}_{stamp}"
    payload = {k: job[k] for k in (
        "id", "symbol", "provider", "intervals", "horizons", "models",
        "results", "summary", "started")}
    payload["saved"] = datetime.datetime.now().isoformat(timespec="seconds")
    (ANALYSES_DIR / f"{base}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (ANALYSES_DIR / f"{base}.html").write_text(_render_report(payload), encoding="utf-8")
    return jsonify({"saved": f"{base}.json", "html": f"{base}.html",
                    "dir": str(ANALYSES_DIR)})


# --------------------------------------------------------------------------
# Leverage trade optimizer: turn a forecast cell into risk-tiered setups
# --------------------------------------------------------------------------
# Each tier sets how much margin you accept losing at the stop, the stop
# width (in multiples of the forecast's adverse edge), and a leverage cap.
# Leverage falls out as accept_loss / stop_distance, so wider stops or higher
# uncertainty automatically reduce leverage, and the stop is always inside
# liquidation by construction (accept_loss < 100%).
TIERS = [
    {"name": "Conservative", "stop_mult": 1.6, "accept_loss": 8.0,  "max_lev": 3.0,  "entry": "limit"},
    {"name": "Balanced",     "stop_mult": 1.1, "accept_loss": 18.0, "max_lev": 10.0, "entry": "limit"},
    {"name": "Aggressive",   "stop_mult": 0.8, "accept_loss": 30.0, "max_lev": 20.0, "entry": "market"},
]
MIN_STOP_PCT = 0.30
MAINT_MARGIN = 0.005
FLAT_PCT = 0.10  # |expected move| below this = no directional edge


def _signal_for(job: dict, interval: str, horizon: int) -> dict:
    """Model-averaged forecast for one (interval, horizon) cell of a job."""
    cells = [r for r in job["results"]
             if r.get("interval") == interval and r.get("horizon") == horizon and "delta_pct" in r]
    if not cells:
        return None
    avg = lambda k: float(np.mean([c[k] for c in cells]))
    models = sorted({c["model"] for c in cells})
    agree = None
    if len(models) > 1:
        signs = {_sign(c["delta_pct"]) for c in cells}
        # conflict only when signs are strictly opposite (one up, one down);
        # flat-vs-directional is weak agreement, not a conflict.
        agree = not (1 in signs and -1 in signs)
    return {
        "interval": interval, "horizon": horizon,
        "last_close": avg("last_close"), "mv": avg("delta_pct"),
        "lo": avg("band_lo_pct"), "hi": avg("band_hi_pct"), "texture": avg("texture_pct"),
        "models": models, "agree": agree,
        "per_model": {c["model"]: c["delta_pct"] for c in cells},
    }


def _optimize_trade(sig: dict) -> dict:
    mv, lo, hi, last = sig["mv"], sig["lo"], sig["hi"], sig["last_close"]

    # Two models pointing strictly opposite ways: the average masks a real
    # conflict, so refuse to emit leveraged directional setups — that would be
    # false confidence at exactly the wrong moment.
    if sig["agree"] is False:
        parts = ", ".join(f"{m} {d:+.2f}%" for m, d in sig["per_model"].items())
        return {"direction": "conflict", "disagree": True, "tiers": [],
                "headline": f"Models disagree on direction ({parts}) — no consensus. Leveraged setups "
                            "are suppressed; stand aside, pick a forecast where the models agree, or "
                            "run a single model."}

    if abs(mv) < FLAT_PCT:
        return {"direction": "neutral", "tiers": [],
                "headline": f"Expected move {mv:+.2f}% is within noise (±{FLAT_PCT:.2f}%). "
                            "No directional edge — stand aside."}

    long = mv > 0
    edge = abs(mv)                       # expected move magnitude (%)
    vol = max((hi - lo) / 2.0, 0.10)     # half p10–p90 band ≈ 1.28σ, volatility proxy
    adverse = max((-lo) if long else hi, 0.0)   # distance to the unfavorable band edge
    base_stop = max(adverse, vol)
    favorable = max(hi if long else -lo, edge)  # distance to the favorable band edge (p90/p10)
    sq = edge / vol                       # edge-to-noise ("forecast Sharpe")
    conf = "High" if sq >= 1.0 else "Medium" if sq >= 0.5 else "Low"

    def price(pct):  # +pct in the trade's favor
        return last * (1 + pct / 100) if long else last * (1 - pct / 100)

    def adverse_price(entry, pct):
        return entry * (1 - pct / 100) if long else entry * (1 + pct / 100)

    tiers = []
    for t in TIERS:
        stop_dist = max(t["stop_mult"] * base_stop, MIN_STOP_PCT)
        lev = round(min(max(t["accept_loss"] / stop_dist, 1.0), t["max_lev"]), 1)
        if t["entry"] == "limit":
            pull = 0.25 * vol
            entry = last * (1 - pull / 100) if long else last * (1 + pull / 100)
            entry_kind = f"limit · wait for {pull:.2f}% pullback"
        else:
            entry, pull, entry_kind = last, 0.0, "market"
        sl = adverse_price(entry, stop_dist)
        margin_loss = lev * stop_dist
        liq_dist = (100.0 / lev) * (1 - MAINT_MARGIN)
        liq = adverse_price(entry, liq_dist)

        # ---- targets: enforce minimum 2:1 reward-to-risk ratio ----
        min_rr = 2.0  # hard floor — no target below 2:1
        if t["name"] == "Conservative":
            rr_goals = [min_rr, 3.0]          # 2:1  /  3:1
        elif t["name"] == "Balanced":
            rr_goals = [2.5, 3.5]             # 2.5:1 / 3.5:1
        else:
            rr_goals = [3.0, 4.0]             # 3:1  /  4:1

        # candidate targets from the forecast move
        if t["name"] == "Conservative":
            tps_pct_raw = [0.7 * edge, edge]
        elif t["name"] == "Balanced":
            tps_pct_raw = [edge, favorable]
        else:
            tps_pct_raw = [favorable, favorable * 1.4]

        targets = []
        for idx_tp, tp_raw in enumerate(tps_pct_raw):
            # target prices are forecast levels (anchored to last_close); R:R is
            # measured from the actual entry, which may carry a small pullback.
            tp_from_entry_raw = (last * (1 + tp_raw / 100) / entry - 1) * 100 if long else (1 - last * (1 - tp_raw / 100) / entry) * 100
            rr_raw = tp_from_entry_raw / stop_dist if stop_dist else 0

            # enforce minimum R:R
            rr_goal = rr_goals[idx_tp] if idx_tp < len(rr_goals) else min_rr
            rr_used = max(rr_raw, rr_goal, min_rr)
            tp_from_entry = rr_used * stop_dist

            # map the entry-relative distance back to a last_close-relative %
            if long:
                tp_price = entry * (1 + tp_from_entry / 100)
                tp_pct = (tp_price / last - 1) * 100
            else:
                tp_price = entry * (1 - tp_from_entry / 100)
                tp_pct = (1 - tp_price / last) * 100

            targets.append({
                "pct": tp_pct, "price": tp_price,
                "rr": rr_used,
                "gain_margin_pct": lev * tp_from_entry,
            })

        reasoning = [
            f"{t['name']} risk budget: accept ~{t['accept_loss']:.0f}% of margin lost at the stop, "
            f"leverage capped at {t['max_lev']:g}× → sized to {lev:g}× here.",
            f"Stop {stop_dist:.2f}% from entry — {t['stop_mult']:.1f}× the forecast's unfavorable edge "
            f"(p{10 if long else 90} sits {adverse:.2f}% away). "
            + ("Wide, so ordinary noise won't trip it." if t["stop_mult"] >= 1.2
               else "Tight, so it cuts losers fast but is easier to whipsaw."),
            f"At {lev:g}× a stop-out costs ≈ {margin_loss:.0f}% of margin; liquidation is ~{liq_dist:.1f}% "
            f"away — the stop sits comfortably inside it.",
            f"Targets R:R {targets[0]['rr']:.1f}:1 / {targets[1]['rr']:.1f}:1 (min 2:1 enforced); "
            f"at {lev:g}× that is +{targets[0]['gain_margin_pct']:.0f}% / +{targets[1]['gain_margin_pct']:.0f}% of margin.",
        ]
        tiers.append({
            "name": t["name"], "direction": "long" if long else "short", "leverage": lev,
            "entry": entry, "entry_kind": entry_kind,
            "stop": sl, "stop_pct": stop_dist, "stop_margin_loss_pct": margin_loss,
            "liq": liq, "liq_pct": liq_dist, "targets": targets, "reasoning": reasoning,
        })

    headline = (f"{'LONG' if long else 'SHORT'} bias — model-average expected move {mv:+.2f}% over "
                f"{sig['horizon']}×{sig['interval']} bars, p10–p90 band {lo:+.2f}%…{hi:+.2f}% "
                f"(edge/uncertainty {sq:.2f}).")
    return {"direction": "long" if long else "short", "confidence": conf,
            "signal_quality": sq, "disagree": False, "headline": headline, "tiers": tiers}


@app.route("/api/optimize", methods=["POST"])
def api_optimize():
    body = request.get_json(force=True)
    job = _jobs.get(body.get("job_id"))
    if not job:
        return jsonify({"error": "unknown job"}), 404
    if job["status"] != "done":
        return jsonify({"error": "analysis not finished"}), 400
    interval = str(body.get("interval", ""))
    try:
        horizon = int(body.get("horizon"))
    except (TypeError, ValueError):
        return jsonify({"error": "bad horizon"}), 400
    sig = _signal_for(job, interval, horizon)
    if not sig:
        return jsonify({"error": "no forecast for that interval/horizon"}), 404
    return jsonify({"signal": sig, "optimizer": _optimize_trade(sig)})


def _render_report(p: dict) -> str:
    """Self-contained HTML snapshot of an analysis (embeds the data + a
    standalone copy of the matrix renderer)."""
    return (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<title>Kronos analysis — {p['symbol']}</title>"
        "<style>body{background:#0a0b10;color:#e8eaf2;font:14px/1.5 system-ui,sans-serif;"
        "margin:0;padding:28px}h1{font-size:18px;font-weight:600}h2{font-size:13px;color:#767d96;"
        "text-transform:uppercase;letter-spacing:.1em;margin-top:28px}table{border-collapse:collapse;"
        "margin-top:10px}td,th{border:1px solid #1b1e2a;padding:8px 12px;text-align:center;"
        "font-variant-numeric:tabular-nums}th{color:#767d96;font-weight:500}.cell{font-weight:600}"
        ".sub{font-size:11px;color:#9aa0b4;font-weight:400}.meta{color:#767d96;font-size:12px}</style>"
        "</head><body>"
        f"<h1>Kronos portfolio analysis — {p['symbol']}</h1>"
        f"<div class='meta'>{p['provider']} · started {p['started']} · saved {p.get('saved','')}</div>"
        "<div id='app'></div>"
        f"<script>const DATA={json.dumps(p)};</script>"
        "<script>" + _REPORT_JS + "</script>"
        "</body></html>"
    )


# --------------------------------------------------------------------------
# Demo Trading Terminal: simulated 2:1 R:R execution with breakeven tracking
# --------------------------------------------------------------------------
_demo_positions: dict = {}  # id -> position dict
_demo_lock = threading.Lock()
_demo_log: list = []  # event log (max 100 entries)
_demo_id = 0


def _next_demo_id():
    global _demo_id
    _demo_id += 1
    return f"DT-{_demo_id:04d}"


def _demo_log_event(event_type, pos_id, message):
    _demo_log.append({
        "time": datetime.datetime.now().isoformat(timespec="seconds"),
        "event": event_type,
        "pos_id": pos_id,
        "message": message,
    })
    while len(_demo_log) > 100:
        _demo_log.pop(0)


def _close_demo_position(pid, exit_price, reason):
    with _demo_lock:
        pos = _demo_positions.get(pid)
        if not pos or pos["status"] != "open":
            return
        pos["status"] = "closed"
        pos["exit_price"] = exit_price
        pos["exit_reason"] = reason
        pos["exit_time"] = datetime.datetime.now().isoformat(timespec="seconds")
        entry = pos["entry"]
        if pos["direction"] == "long":
            pnl_pct = (exit_price / entry - 1) * 100
        else:
            pnl_pct = (1 - exit_price / entry) * 100
        pos["pnl_pct"] = pnl_pct
        pos["pnl_leveraged_pct"] = pnl_pct * pos.get("leverage", 1)
        emoji = "\u2705" if pnl_pct > 0 else "\u274c"
        _demo_log_event(reason, pid,
            f"{emoji} {pos['symbol']} closed ({reason}): {pnl_pct:+.2f}% @ ${exit_price:.2f}")


def _demo_breakeven_loop():
    """Background thread: moves stop to breakeven at +1% profit, auto-closes at stop/TP."""
    while True:
        try:
            with _demo_lock:
                open_ids = [pid for pid, p in _demo_positions.items()
                            if p["status"] == "open"]
            for pid in open_ids:
                with _demo_lock:
                    pos = _demo_positions.get(pid)
                    if not pos or pos["status"] != "open":
                        continue
                    provider = pos["provider"]
                    symbol = pos["symbol"]
                    entry = pos["entry"]
                    stop = pos["stop"]
                    direction = pos["direction"]
                    be_done = pos["breakeven_triggered"]
                    targets = pos.get("targets", [])
                try:
                    df = fetch(provider, symbol, "1m", limit=3)
                    if len(df) < 1:
                        continue
                    price = float(df["close"].iloc[-1])
                except Exception:
                    continue
                # Update current price
                with _demo_lock:
                    if _demo_positions.get(pid):
                        _demo_positions[pid]["current_price"] = price
                # Breakeven check at +1%
                if not be_done:
                    reached = False
                    if direction == "long" and price >= entry * 1.01:
                        reached = True
                    elif direction == "short" and price <= entry * 0.99:
                        reached = True
                    if reached:
                        with _demo_lock:
                            p = _demo_positions.get(pid)
                            if p and p["status"] == "open":
                                old_stop = p["stop"]
                                p["breakeven_triggered"] = True
                                p["original_stop"] = old_stop
                                p["stop"] = entry
                                stop = entry  # update local var
                                _demo_log_event("breakeven", pid,
                                    f"\U0001f6e1\ufe0f {symbol} stop \u2192 breakeven: ${old_stop:.2f} \u2192 ${entry:.2f}")
                # Stop-out / TP check
                last_tp = targets[-1]["price"] if targets else None
                if direction == "long":
                    if price <= stop:
                        _close_demo_position(pid, price, "stopped")
                    elif last_tp and price >= last_tp:
                        _close_demo_position(pid, price, "tp_hit")
                else:
                    if price >= stop:
                        _close_demo_position(pid, price, "stopped")
                    elif last_tp and price <= last_tp:
                        _close_demo_position(pid, price, "tp_hit")
        except Exception:
            pass
        time.sleep(3)


threading.Thread(target=_demo_breakeven_loop, daemon=True).start()


@app.route("/terminal")
def terminal_page():
    return send_file(Path(__file__).resolve().parent / "terminal.html")


@app.route("/api/demo/positions")
def api_demo_positions():
    with _demo_lock:
        positions = {pid: dict(p) for pid, p in _demo_positions.items()}
        log = list(_demo_log[-20:])
    # live P&L for open positions (price already updated by breakeven loop)
    for pid, pos in positions.items():
        if pos["status"] == "open":
            price = pos.get("current_price", pos["entry"])
            entry = pos["entry"]
            if pos["direction"] == "long":
                pos["pnl_pct"] = (price / entry - 1) * 100
            else:
                pos["pnl_pct"] = (1 - price / entry) * 100
            pos["pnl_leveraged_pct"] = pos["pnl_pct"] * pos.get("leverage", 1)
    all_pos = list(positions.values())
    open_pos = [p for p in all_pos if p["status"] == "open"]
    closed_pos = [p for p in all_pos if p["status"] == "closed"]
    stats = {
        "total": len(all_pos), "open": len(open_pos), "closed": len(closed_pos),
        "breakeven_count": sum(1 for p in all_pos if p.get("breakeven_triggered")),
        "open_pnl": round(sum(p.get("pnl_pct", 0) for p in open_pos), 4),
        "total_pnl": round(sum(p.get("pnl_pct", 0) for p in closed_pos), 4),
        "wins": sum(1 for p in closed_pos if p.get("pnl_pct", 0) > 0),
        "losses": sum(1 for p in closed_pos if p.get("pnl_pct", 0) <= 0),
    }
    return jsonify({"positions": positions, "stats": stats, "log": log})


@app.route("/api/demo/execute", methods=["POST"])
def api_demo_execute():
    body = request.get_json(force=True)
    symbol = str(body.get("symbol", "")).strip()
    provider = str(body.get("provider", "binance"))
    direction = str(body.get("direction", "long")).lower()
    entry = float(body.get("entry", 0))
    stop = float(body.get("stop", 0))
    targets = body.get("targets", [])  # [{price, rr}, ...]
    leverage = float(body.get("leverage", 1))
    qty = float(body.get("qty", 1))
    name = body.get("name", symbol)
    if not symbol or not entry or not stop:
        return jsonify({"error": "symbol, entry, and stop are required"}), 400
    if direction not in ("long", "short"):
        return jsonify({"error": "direction must be long or short"}), 400
    stop_dist = abs(entry - stop)
    if stop_dist == 0:
        return jsonify({"error": "stop cannot equal entry"}), 400
    for tp in targets:
        tp_dist = abs(float(tp["price"]) - entry)
        rr = tp_dist / stop_dist
        if rr < 1.95:  # tiny tolerance for float math
            return jsonify({"error": f"TP ${tp['price']} R:R is {rr:.1f}:1, need \u22652:1"}), 400
    pid = _next_demo_id()
    pos = {
        "id": pid, "symbol": symbol, "provider": provider, "name": name,
        "direction": direction, "entry": entry, "stop": stop,
        "targets": [{"price": float(t["price"]), "rr": float(t.get("rr", 0))} for t in targets],
        "leverage": leverage, "qty": qty,
        "status": "open", "breakeven_triggered": False,
        "open_time": datetime.datetime.now().isoformat(timespec="seconds"),
        "current_price": entry, "pnl_pct": 0.0, "pnl_leveraged_pct": 0.0,
    }
    with _demo_lock:
        _demo_positions[pid] = pos
        _demo_log_event("execute", pid,
            f"\U0001f4ca Opened {direction.upper()} {symbol} @ ${entry:,.2f} | SL ${stop:,.2f} | {leverage}\u00d7")
    return jsonify({"position_id": pid, "position": pos})


@app.route("/api/demo/close/<pid>", methods=["POST"])
def api_demo_close(pid):
    with _demo_lock:
        pos = _demo_positions.get(pid)
    if not pos:
        return jsonify({"error": "unknown position"}), 404
    if pos["status"] != "open":
        return jsonify({"error": "already closed"}), 400
    price = pos.get("current_price", pos["entry"])
    _close_demo_position(pid, price, "manual")
    return jsonify({"status": "closed", "exit_price": price})


@app.route("/api/demo/liquidate", methods=["POST"])
def api_demo_liquidate():
    with _demo_lock:
        open_ids = [pid for pid, p in _demo_positions.items() if p["status"] == "open"]
    for pid in open_ids:
        with _demo_lock:
            pos = _demo_positions.get(pid)
        if pos:
            price = pos.get("current_price", pos["entry"])
            _close_demo_position(pid, price, "liquidated")
    with _demo_lock:
        _demo_log_event("liquidate", "ALL", f"\U0001f525 Emergency liquidation: {len(open_ids)} position(s) closed")
    return jsonify({"status": "done", "closed": len(open_ids)})


@app.route("/webhook", methods=["POST"])
def api_webhook():
    data = request.get_json(force=True)
    expected = os.getenv("WEBHOOK_SECRET", "")
    if expected and data.get("secret") != expected:
        return jsonify({"status": "unauthorized"}), 401
    with _demo_lock:
        _demo_log_event("webhook", None,
            f"\U0001f4e1 Webhook: {data.get('strategy', '?')} {data.get('ticker', '?')}")
    strategy = str(data.get("strategy", "")).lower()
    ticker = str(data.get("ticker", ""))
    entry = float(data.get("entry", 0))
    stop = float(data.get("stop", 0))
    tp = float(data.get("take_profit", 0))
    if strategy in ("long", "short") and entry and stop and tp:
        stop_dist = abs(entry - stop)
        rr = abs(tp - entry) / stop_dist if stop_dist else 0
        if rr >= 1.95:
            pid = _next_demo_id()
            with _demo_lock:
                _demo_positions[pid] = {
                    "id": pid, "symbol": ticker, "provider": data.get("provider", "binance"),
                    "name": ticker, "direction": strategy, "entry": entry, "stop": stop,
                    "targets": [{"price": tp, "rr": round(rr, 2)}],
                    "leverage": float(data.get("leverage", 1)), "qty": float(data.get("qty", 1)),
                    "status": "open", "breakeven_triggered": False,
                    "open_time": datetime.datetime.now().isoformat(timespec="seconds"),
                    "current_price": entry, "pnl_pct": 0.0, "pnl_leveraged_pct": 0.0,
                }
                _demo_log_event("execute", pid,
                    f"\U0001f4ca Webhook \u2192 {strategy.upper()} {ticker} @ ${entry:,.2f}")
            return jsonify({"status": "executed", "position_id": pid})
    return jsonify({"status": "logged"})


if __name__ == "__main__":
    # Local default 127.0.0.1:8765; hosts like Hugging Face Spaces set HOST/PORT.
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8765"))
    print(f"Kronos forecast UI -> http://{host}:{port}")
    print(f"Portfolio analyzer -> http://{host}:{port}/analyzer")
    print(f"Portfolio tracker  -> http://{host}:{port}/tracker")
    print(f"Demo terminal     -> http://{host}:{port}/terminal")
    app.run(host=host, port=port, debug=False, threaded=True)
