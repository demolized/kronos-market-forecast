"""Fetch the calibration datasets:

  * BTCUSDT 1h, ~3 years, paginated from Binance public market data
  * AAPL 1h, ~2 years (Yahoo's hourly history limit), exchange-local time,
    off-grid session-close snapshot bars dropped

Saved to roughness_lab/data/<NAME>.csv with columns
timestamps, open, high, low, close, volume, amount.
"""
import time
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).resolve().parent / "data"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
BINANCE = "https://data-api.binance.vision/api/v3/klines"
HOUR_MS = 3_600_000


def fetch_btc(years: float = 3.0) -> pd.DataFrame:
    end = int(time.time() * 1000)
    start = end - int(years * 365.25 * 24 * HOUR_MS)
    rows = []
    cursor = start
    while cursor < end:
        r = requests.get(
            BINANCE,
            params={"symbol": "BTCUSDT", "interval": "1h", "startTime": cursor, "limit": 1000},
            timeout=20,
        )
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        rows.extend(batch)
        cursor = batch[-1][0] + HOUR_MS
        print(f"  BTC: {len(rows)} bars (up to {pd.Timestamp(batch[-1][0], unit='ms')})")
        time.sleep(0.15)  # stay well under rate limits
    df = pd.DataFrame(
        {
            "timestamps": pd.to_datetime([b[0] for b in rows], unit="ms"),
            "open": [float(b[1]) for b in rows],
            "high": [float(b[2]) for b in rows],
            "low": [float(b[3]) for b in rows],
            "close": [float(b[4]) for b in rows],
            "volume": [float(b[5]) for b in rows],
            "amount": [float(b[7]) for b in rows],
        }
    )
    df = df.drop_duplicates(subset="timestamps").sort_values("timestamps").reset_index(drop=True)
    return df.iloc[:-1]  # drop the still-forming bar


def fetch_aapl() -> pd.DataFrame:
    r = requests.get(
        "https://query1.finance.yahoo.com/v8/finance/chart/AAPL",
        params={"interval": "60m", "range": "730d", "includePrePost": "false"},
        headers=UA, timeout=30,
    )
    r.raise_for_status()
    res = r.json()["chart"]["result"][0]
    ts = res["timestamp"]
    q = res["indicators"]["quote"][0]
    off = int(res["meta"].get("gmtoffset", 0))
    df = pd.DataFrame(
        {
            "timestamps": pd.to_datetime([t + off for t in ts], unit="s"),
            "open": q["open"], "high": q["high"], "low": q["low"],
            "close": q["close"], "volume": q["volume"],
        }
    ).dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    df["volume"] = df["volume"].astype(float).fillna(0.0)
    df["amount"] = df["volume"] * df[["open", "high", "low", "close"]].mean(axis=1)

    # Drop the still-forming bar, then any trailing off-grid close-print bars
    # (Yahoo stamps a 16:00 snapshot after the 15:30 hourly bar).
    now_local = pd.Timestamp.now("UTC").tz_localize(None) + pd.Timedelta(seconds=off)
    if len(df) and df["timestamps"].iloc[-1] + pd.Timedelta(hours=1) > now_local:
        df = df.iloc[:-1]
    while len(df) > 1:
        d = (df["timestamps"].iloc[-1] - df["timestamps"].iloc[-2]).total_seconds()
        same_phase = df["timestamps"].iloc[-1].minute == df["timestamps"].iloc[-2].minute
        if d == 3600 or same_phase:
            break
        df = df.iloc[:-1]
    return df.reset_index(drop=True)


if __name__ == "__main__":
    DATA_DIR.mkdir(exist_ok=True)

    print("Fetching BTCUSDT 1h (~3y, paginated)...")
    btc = fetch_btc()
    btc.to_csv(DATA_DIR / "BTCUSDT_1h.csv", index=False)
    print(f"BTC saved: {len(btc)} bars, {btc['timestamps'].iloc[0]} .. {btc['timestamps'].iloc[-1]}")

    print("Fetching AAPL 1h (~2y)...")
    aapl = fetch_aapl()
    aapl.to_csv(DATA_DIR / "AAPL_1h.csv", index=False)
    print(f"AAPL saved: {len(aapl)} bars, {aapl['timestamps'].iloc[0]} .. {aapl['timestamps'].iloc[-1]}")
