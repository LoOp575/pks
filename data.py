"""data.py — ambil & normalisasi OHLCV dari Binance. Data asli, tanpa mock."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

from config import CACHE_DIR, MAX_KLINES

BINANCE = "https://api.binance.com/api/v3/klines"
INTERVAL_MS = {"1d": 86_400_000, "5m": 300_000}
USER_AGENT = "cyt-5m/1.0"

FIELD_MAP = {
    "openTime": 0, "open": 1, "high": 2, "low": 3, "close": 4,
    "volume": 5, "closeTime": 6, "quoteVolume": 7, "trades": 8,
    "takerBuyBase": 9, "takerBuyQuote": 10,
}


def parse_kline(row: list[Any]) -> dict[str, Any]:
    g = FIELD_MAP
    return {
        "openTime": int(row[g["openTime"]]),
        "closeTime": int(row[g["closeTime"]]),
        "open": float(row[g["open"]]),
        "high": float(row[g["high"]]),
        "low": float(row[g["low"]]),
        "close": float(row[g["close"]]),
        "volume": float(row[g["volume"]]),
        "quoteVolume": float(row[g["quoteVolume"]]),
        "trades": int(row[g["trades"]]),
        "takerBuyBase": float(row[g["takerBuyBase"]]),
        "takerBuyQuote": float(row[g["takerBuyQuote"]]),
    }


def drop_unclosed(candles, interval, now_ms=None):
    """Buang candle yang belum tutup. Guard anti-lookahead, bukan test."""
    if not candles:
        return []
    now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    return [c for c in candles if c["closeTime"] < now_ms]


def validate(candles):
    if not candles:
        return []
    candles = sorted(candles, key=lambda c: c["openTime"])
    dedup, seen = [], set()
    for c in candles:
        if c["openTime"] in seen:
            continue
        seen.add(c["openTime"])
        if not (c["low"] <= c["open"] <= c["high"]):
            raise ValueError(f"OHLC rusak @ {c['openTime']}: open di luar high/low")
        if not (c["low"] <= c["close"] <= c["high"]):
            raise ValueError(f"OHLC rusak @ {c['openTime']}: close di luar high/low")
        if c["volume"] < 0 or c["quoteVolume"] < 0:
            raise ValueError(f"volume negatif @ {c['openTime']}")
        dedup.append(c)
    return dedup


def _cache_path(symbol, interval):
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"{symbol}_{interval}.json")


def save_cache(symbol, interval, candles):
    tmp = _cache_path(symbol, interval) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(candles, f)
    os.replace(tmp, _cache_path(symbol, interval))


def load_cache(symbol, interval):
    p = _cache_path(symbol, interval)
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return json.load(f)


def fetch_klines(symbol, interval, limit=MAX_KLINES, use_cache=True, timeout=15):
    """Ambil OHLCV asli. use_cache=True hanya baca cache; fetch baru pakai use_cache=False."""
    if interval not in INTERVAL_MS:
        raise ValueError(f"interval tidak didukung: {interval}")

    if use_cache:
        cached = load_cache(symbol, interval)
        if cached:
            return drop_unclosed(cached, interval)

    url = f"{BINANCE}?symbol={symbol}&interval={interval}&limit={limit}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Binance HTTP {e.code} untuk {symbol} {interval}: {e.reason}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Gagal konek Binance: {e.reason}") from e

    candles = validate([parse_kline(row) for row in raw])
    candles = drop_unclosed(candles, interval)
    save_cache(symbol, interval, candles)
    return candles
