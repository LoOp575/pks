"""data.py — ambil & normalisasi OHLCV. Tanpa I/O jaringan saat self-test."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from typing import Any, Optional

from config import CACHE_DIR, MAX_KLINES

BINANCE = "https://api.binance.com/api/v3/klines"
INTERVAL_MS = {"1d": 86_400_000, "5m": 300_000}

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
    with open(_cache_path(symbol, interval), "w") as f:
        json.dump(candles, f)


def load_cache(symbol, interval):
    p = _cache_path(symbol, interval)
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return json.load(f)


def fetch_klines(symbol, interval, limit=MAX_KLINES, use_cache=True, timeout=10):
    if use_cache:
        cached = load_cache(symbol, interval)
        if cached:
            return cached
    url = f"{BINANCE}?symbol={symbol}&interval={interval}&limit={limit}"
    with urllib.request.urlopen(url, timeout=timeout) as r:
        raw = json.loads(r.read().decode())
    candles = validate([parse_kline(row) for row in raw])
    candles = drop_unclosed(candles, interval)
    if use_cache:
        save_cache(symbol, interval, candles)
    return candles


def synthetic_candles(n, interval="5m", start=100.0, drift=0.0002,
                      base_vol=1000.0, taker_ratio=0.55, seed=42):
    import random
    rnd = random.Random(seed)
    step = INTERVAL_MS[interval]
    t0 = 1_700_000_000_000
    out, price = [], start
    for i in range(n):
        o = price
        price = max(0.01, price * (1.0 + drift + rnd.gauss(0, 0.002)))
        c = price
        h = max(o, c) * (1.0 + abs(rnd.gauss(0, 0.001)))
        lo = min(o, c) * (1.0 - abs(rnd.gauss(0, 0.001)))
        v = base_vol * max(0.1, 1.0 + rnd.gauss(0, 0.3))
        tb = v * taker_ratio
        out.append({
            "openTime": t0 + i * step,
            "closeTime": t0 + (i + 1) * step - 1,
            "open": o, "high": h, "low": lo, "close": c,
            "volume": v, "quoteVolume": v * c,
            "trades": int(v * 0.5) + 1,
            "takerBuyBase": tb, "takerBuyQuote": tb * c,
        })
    return out


def _self_test():
    row = [1_700_000_000_000, "100", "101", "99", "100.5", "10",
           1_700_000_299_999, "1005", 42, "6", "603"]
    c = parse_kline(row)
    assert c["open"] == 100.0 and c["close"] == 100.5
    assert c["quoteVolume"] == 1005.0 and c["takerBuyBase"] == 6.0

    cs = synthetic_candles(10, "5m")
    now = cs[-1]["openTime"] + 1000
    kept = drop_unclosed(cs, "5m", now_ms=now)
    assert len(kept) == 9, f"harus 9, dapat {len(kept)}"

    mixed = [cs[2], cs[0], cs[1], cs[0]]
    assert len(validate(mixed)) == 3

    bad = synthetic_candles(3, "5m")
    bad[1]["high"] = bad[1]["low"] - 1.0
    try:
        validate(bad)
        raise AssertionError("OHLC rusak tidak terdeteksi")
    except ValueError:
        pass

    assert synthetic_candles(20, "5m", seed=7) == synthetic_candles(20, "5m", seed=7)

    a = synthetic_candles(5, "5m", seed=1)
    save_cache("TESTUSDT", "5m", a)
    assert load_cache("TESTUSDT", "5m") == a
    os.remove(_cache_path("TESTUSDT", "5m"))

    print("SELF-TEST OK — data.py (parse, closed-filter, validate, cache)")


if __name__ == "__main__":
    _self_test()
