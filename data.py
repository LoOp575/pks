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

# Urutan host per market (geografis: Binance blokir sebagian region — cyt pakai
# mirror data-api.binance.vision lebih dulu; di sini binance.com tetap prioritas
# karena punya riwayat paling lengkap, vision & us jadi fallback).
HOSTS = {
    "spot": [
        ("binance", "https://api.binance.com/api/v3/klines"),
        ("binance-vision", "https://data-api.binance.vision/api/v3/klines"),
        ("binance-us", "https://api.binance.us/api/v3/klines"),
    ],
    "futures": [
        ("binance-fapi", "https://fapi.binance.com/fapi/v1/klines"),
    ],
}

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


def _cache_path(symbol, interval, market="spot"):
    os.makedirs(CACHE_DIR, exist_ok=True)
    suffix = "" if market == "spot" else f"_{market}"
    return os.path.join(CACHE_DIR, f"{symbol}_{interval}{suffix}.json")


def save_cache(symbol, interval, candles, market="spot"):
    tmp = _cache_path(symbol, interval, market) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(candles, f)
    os.replace(tmp, _cache_path(symbol, interval, market))


def load_cache(symbol, interval, market="spot"):
    p = _cache_path(symbol, interval, market)
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return json.load(f)


def _get_json(url, timeout):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def _fetch_page(symbol, interval, limit=1000, start_ms=None, market="spot", timeout=15):
    """Satu halaman klines dengan fallback antar-host. Mengembalikan raw rows."""
    if market not in HOSTS:
        raise ValueError(f"market tidak didukung: {market}")
    errors = []
    for name, base in HOSTS[market]:
        url = f"{base}?symbol={symbol}&interval={interval}&limit={limit}"
        if start_ms is not None:
            url += f"&startTime={int(start_ms)}"
        try:
            raw = _get_json(url, timeout)
        except urllib.error.HTTPError as e:
            if e.code == 400:
                raise RuntimeError(
                    f"Binance HTTP 400 untuk {symbol} {interval}: simbol/time invalid"
                ) from e
            errors.append(f"{name}: HTTP {e.code}")
            continue
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            errors.append(f"{name}: {e}")
            continue
        if not isinstance(raw, list):
            errors.append(f"{name}: respons bukan list")
            continue
        if raw:
            return raw
        errors.append(f"{name}: 0 candle (tidak terlisting)")
    if errors:
        raise RuntimeError(f"Gagal ambil {symbol} {interval} ({market}) — " + "; ".join(errors))
    return []


def fetch_klines(symbol, interval, limit=MAX_KLINES, use_cache=True, timeout=15,
                 market="spot"):
    """Ambil OHLCV asli. use_cache=True hanya baca cache; fetch baru pakai use_cache=False."""
    if interval not in INTERVAL_MS:
        raise ValueError(f"interval tidak didukung: {interval}")

    if use_cache:
        cached = load_cache(symbol, interval, market)
        if cached:
            return drop_unclosed(cached, interval)

    raw = _fetch_page(symbol, interval, limit=limit, market=market, timeout=timeout)
    candles = validate([parse_kline(row) for row in raw])
    candles = drop_unclosed(candles, interval)
    save_cache(symbol, interval, candles, market)
    return candles


def fetch_klines_range(symbol, interval, start_ms, end_ms, market="spot", timeout=15):
    """Ambil semua candle tertutup dalam [start_ms, end_ms) — pagination 1000 bar
    per request (Binance membatasi limit per halaman). Tanpa cache; selalu fetch."""
    if interval not in INTERVAL_MS:
        raise ValueError(f"interval tidak didukung: {interval}")
    step = INTERVAL_MS[interval]
    out = []
    cursor = int(start_ms)
    while cursor < end_ms:
        raw = _fetch_page(symbol, interval, limit=1000, start_ms=cursor,
                          market=market, timeout=timeout)
        if not raw:
            break
        page = [parse_kline(row) for row in raw]
        out.extend(c for c in page if c["openTime"] < end_ms)
        last_open = page[-1]["openTime"]
        if last_open + step <= cursor or len(page) < 1000:
            break
        cursor = last_open + step
    candles = validate(sorted(out, key=lambda c: c["openTime"]))
    return drop_unclosed(candles, interval, now_ms=end_ms)
