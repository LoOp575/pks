"""main.py — tinjau data asli. Nanti jadi orkestrator penuh."""

import sys
import time

from data import fetch_klines


def show(symbol="BTCUSDT", interval="1d", limit=30, refresh=True):
    t0 = time.time()
    candles = fetch_klines(symbol, interval, limit=limit, use_cache=not refresh)
    dt = time.time() - t0

    if not candles:
        print("tidak ada candle")
        return

    print(f"{symbol} {interval} — {len(candles)} candle — fetch {dt:.2f}s\n")
    print(f"{'openTime (UTC)':<20}{'open':>11}{'high':>11}{'low':>11}{'close':>11}{'vol':>13}")
    print("-" * 77)
    for c in candles[-12:]:
        ts = time.strftime("%Y-%m-%d %H:%M", time.gmtime(c["openTime"] / 1000))
        print(
            f"{ts:<20}{c['open']:>11.2f}{c['high']:>11.2f}"
            f"{c['low']:>11.2f}{c['close']:>11.2f}{c['volume']:>13.2f}"
        )

    last = candles[-1]
    print("\nterakhir tutup:", time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(last["closeTime"] / 1000)))
    print("umur candle   :", f"{(time.time()*1000 - last['closeTime'])/60000:.1f} menit")


if __name__ == "__main__":
    sym = sys.argv[1] if len(sys.argv) > 1 else "BTCUSDT"
    iv = sys.argv[2] if len(sys.argv) > 2 else "1d"
    lim = int(sys.argv[3]) if len(sys.argv) > 3 else 30
    show(sym, iv, lim)
