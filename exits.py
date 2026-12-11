#!/usr/bin/env python3
"""exits.py — TP/SL adaptif: ikut pasar, bukan ikut menit.

Ide user (diskusi): exit berbasis menit = "squeeze" (keluar buta). Yang dipakai:
  ATR14 (5m) = volatilitas terkini — semua level mengikuti ke sana.
  level   = pivot terkonfirmasi (butuh k bar di kanan → no repaint):
            resistance = pivot-high, support = pivot-low, prominence ≥0.5·ATR
  SL LONG = support terdekat di BAWAH entry, di pagar ATR: tak lebih jauh
            dari entry −1.5·ATR (tanpa pivot → ATR penuh)
  TP LONG = resistance terdekat di ATAS entry, di pagar entry +2·ATR
            (floor +0.5·ATR; tanpa pivot → fallback swing 8 jam)
  SHORT   = kebalikan: SL = resistance di atas, TP = support di bawah
  tekanan = 2 close berturut di luar pita VWAP ∓ 0.3·ATR (≥5 menit) atau
            taker-sell ≥55% pada bar terakhir → keluar cepat sebelum SL kena
  pra-dump (LONG) = jejak pasar SEBELUM "kabar" (jujur: API gratis tidak bisa
            baca berita — yang dibaca jejak pra-dump-nya): pump (ret24/ext)
            + taker-buy climax → D ≥ 0.6 percepat TP · D ≥ 0.85 market exit
  momentum mati (cadangan) = ≥20 menit belum bergeser ≥0.5·ATR → keluar datar
  LQ (opsional) = TP 2·ATR/s0 · SL 1.5·ATR/s0 bila param diisi 0
            (default gt tetap TP 1.5% / SL 1.0% — keputusan user)

Murni perhitungan di atas bar — tanpa jaringan. Dipakai: _lean_signal (kartu
scanner) & paper.py (Demo Desk); LQ opsional lewat exits.lq_atr_pct (param 0).
Selftest: python3 exits.py --selftest
"""
from __future__ import annotations

import math
from typing import Any

ATR_PERIOD = 14
SL_ATR = 1.5
TP_ATR = 2.0
BAND_ATR = 0.3             # pita tekanan: VWAP ∓ 0.3·ATR
TAKER_SELL = 0.55          # taker-sell share minimal → tekanan
D_TIGHTEN, D_EXIT = 0.6, 0.85
MOMENTUM_MIN_MS = 20 * 60_000
MOMENTUM_ATR = 0.5
SWING_MS = 8 * 3_600_000   # swing8h = fallback bila tak ada pivot
PIVOT_K = 3               # konfirmasi 3 bar (15 mnt) → no repaint
PIVOT_PROM_ATR = 0.5      # prominence minimum pivot (buang yang receh)
PRESSURE_HOLD_MS = 300_000  # "2 close" ≈ tahan ≥5 menit di luar pita


def atr(bars: list[dict], period: int = ATR_PERIOD) -> float:
    """ATR sederhana: rata-rata True Range `period` bar terakhir."""
    if len(bars) < 2:
        return 0.0
    trs = []
    for i in range(1, len(bars)):
        h, l, pc = bars[i]["high"], bars[i]["low"], bars[i - 1]["close"]
        trs.append(max(h - l, abs(h - pc), abs(l - pc)))
    n = min(period, len(trs))
    return sum(trs[-n:]) / n if n else 0.0


def vwap20(bars: list[dict]) -> float:
    """VWAP HLC/3 berbobot volume 20 bar terakhir (rumus sama kayak sig5m)."""
    seg = bars[-20:]
    if not seg:
        return 0.0
    den = sum(float(b.get("volume") or 0.0) for b in seg)
    if den <= 1e-9:
        return seg[-1]["close"]
    return sum(((b["high"] + b["low"] + b["close"]) / 3.0)
               * float(b.get("volume") or 0.0) for b in seg) / den


def _bar_ms(bars: list[dict]) -> int:
    b = bars[-1]
    return max(1, int(b["closeTime"]) - int(b["openTime"]) + 1)


def swing8h(bars: list[dict]) -> tuple[float, float]:
    """(low, high) dari ±8 jam bar terakhir — support/resistance terdekat."""
    k = max(1, int(SWING_MS / _bar_ms(bars)))
    seg = bars[-k:]
    return (min(b["low"] for b in seg), max(b["high"] for b in seg))


def pivots(bars: list[dict], k: int = PIVOT_K
           ) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    """Pivot terkonfirmasi tanpa repaint (butuh k bar di kanan).

    Returns (highs, lows): [(idx, price)] — high/low menonjol (prominence
    ≥ PIVOT_PROM_ATR·ATR) dibanding k bar di kiri & kanan.
    """
    n = len(bars)
    a = atr(bars)
    if n < 2 * k + 1 or a <= 0:
        return [], []
    hs: list[tuple[int, float]] = []
    ls: list[tuple[int, float]] = []
    for i in range(k, n - k):
        win = bars[i - k:i + k + 1]
        others = win[:k] + win[k + 1:]
        h, l = bars[i]["high"], bars[i]["low"]
        if h > max(b["high"] for b in others) and \
                (h - min(b["low"] for b in win)) >= PIVOT_PROM_ATR * a:
            hs.append((i, h))
        if l < min(b["low"] for b in others) and \
                (max(b["high"] for b in win) - l) >= PIVOT_PROM_ATR * a:
            ls.append((i, l))
    return hs, ls


def _taker_share(b: dict) -> float | None:
    qv = b.get("quoteVolume") or 0.0
    tb = b.get("takerBuyQuote")
    if qv <= 0 or tb is None:
        return None
    return float(tb) / float(qv)


def dump_score(bars: list[dict]) -> float:
    """Skor pra-dump D∈[0,1] (LONG): pump + taker-buy climax.

    Jejak yang selalu mendahului headline besar — bukan baca berita.
    """
    if len(bars) < 30:
        return 0.0
    closes = [b["close"] for b in bars]
    v = vwap20(bars)
    look = min(288, len(closes) - 2)          # 24j = 288 bar 5m; jendela tersedia
    ret = (closes[-1] / closes[-1 - look] - 1.0) if look >= 2 and closes[-1 - look] else 0.0
    ext = (closes[-1] / v - 1.0) if v > 0 else 0.0
    pump = (0.6 * max(0.0, math.tanh(ret / 0.05))
            + 0.4 * max(0.0, math.tanh(ext / 0.04)))
    shares = [s for s in (_taker_share(b) for b in bars[-3:]) if s is not None]
    climax = 0.0
    if shares:
        s = sum(shares) / len(shares)
        climax = max(0.0, min(1.0, (s - 0.60) / 0.20))
    return max(0.0, min(1.0, 0.55 * min(1.0, pump / 0.7) + 0.45 * climax))


def guard_action(d: float) -> str:
    if d >= D_EXIT:
        return "EXIT"
    if d >= D_TIGHTEN:
        return "TIGHTEN"
    return "HOLD"


def pressure(bars: list[dict], side: str = "LONG") -> bool:
    """Tekanan awal: 2 close di luar pita VWAP∓0.3·ATR, atau taker ekstrem."""
    if len(bars) < 3:
        return False
    a, v = atr(bars), vwap20(bars)
    if a <= 0 or v <= 0:
        return False
    if side == "LONG":
        band = v - BAND_ATR * a
        if bars[-1]["close"] < band and bars[-2]["close"] < band:
            return True
        s = _taker_share(bars[-1])
        return s is not None and (1.0 - s) >= TAKER_SELL   # sell ≥55%
    band = v + BAND_ATR * a
    if bars[-1]["close"] > band and bars[-2]["close"] > band:
        return True
    s = _taker_share(bars[-1])
    return s is not None and s >= TAKER_SELL               # buy ≥55%


def plan_long(entry: float, bars: list[dict]) -> dict[str, Any]:
    """Rencana exit LONG: TP di resistance, SL di support (pivot + pagar ATR)."""
    a = atr(bars)
    if a <= 0 or entry <= 0 or len(bars) < 15:
        return {"tp": None, "sl": None, "atr": 0.0,
                "guard": "HOLD", "dump": 0.0, "pressure": False}
    hs, ls = pivots(bars)
    above = sorted(p for _, p in hs if p > entry)              # resistance
    below = sorted((p for _, p in ls if p < entry), reverse=True)  # support
    # TP: resistance pivot terdekat di atas (fallback swing 8j), pagar +2·ATR
    _lo, hi = swing8h(bars)
    tp = max(min(entry + TP_ATR * a, above[0] if above else hi),
             entry + 0.5 * a)                    # selalu > entry
    # SL: support pivot terdekat di bawah — maksimal sejauh −1.5·ATR
    sl = max(below[0], entry - SL_ATR * a) if below else entry - SL_ATR * a
    d = dump_score(bars)
    return {"tp": tp, "sl": sl, "atr": a, "guard": guard_action(d),
            "dump": d, "pressure": pressure(bars, "LONG")}


def plan_short(entry: float, bars: list[dict]) -> dict[str, Any]:
    """Rencana exit SHORT: SL di resistance, TP di support (kebalikan LONG)."""
    a = atr(bars)
    if a <= 0 or entry <= 0 or len(bars) < 15:
        return {"tp": None, "sl": None, "atr": 0.0,
                "guard": "HOLD", "dump": 0.0, "pressure": False}
    hs, ls = pivots(bars)
    above = sorted(p for _, p in hs if p > entry)
    below = sorted((p for _, p in ls if p < entry), reverse=True)
    # SL: resistance pivot terdekat di atas — maksimal sejauh +1.5·ATR
    sl = min(above[0], entry + SL_ATR * a) if above else entry + SL_ATR * a
    # TP: support pivot terdekat di bawah (fallback swing 8j), pagar −2·ATR
    lo, _hi = swing8h(bars)
    tp = min(max(entry - TP_ATR * a, below[0] if below else lo),
             entry - 0.5 * a)                    # selalu < entry
    return {"tp": tp, "sl": sl, "atr": a, "guard": "HOLD",
            "dump": dump_score(bars), "pressure": pressure(bars, "SHORT")}


def lq_atr_pct(bars: list[dict], tp_atr: float = TP_ATR,
               sl_atr: float = SL_ATR) -> tuple[float, float]:
    """TP/SL LQ dalam persen dari ATR 1 jam (param 0 = auto → hasil ini)."""
    a = atr(bars)
    s0 = bars[-1]["close"] if bars else 0.0
    if a <= 0 or s0 <= 0:
        return 1.5, 1.0  # fallback netral = parameter lama
    tp = max(0.2, min(10.0, tp_atr * a / s0 * 100.0))
    sl = max(0.2, min(10.0, sl_atr * a / s0 * 100.0))
    return round(tp, 3), round(sl, 3)


def momentum_dead(entry_ms: int, now_ms: int, max_move: float,
                  a: float) -> bool:
    """Cadangan: ≥20 menit belum bergeser ≥0.5·ATR → keluar datar."""
    return (now_ms - entry_ms >= MOMENTUM_MIN_MS
            and a > 0 and max_move < MOMENTUM_ATR * a)


def _flat_bars(n: int, close: float = 100.0) -> list[dict]:
    return [{"openTime": i * 300_000, "closeTime": i * 300_000 + 299_999,
             "open": close, "high": close + 0.5, "low": close - 0.5,
             "close": close, "volume": 10.0, "quoteVolume": 10.0 * close,
             "takerBuyQuote": 5.0 * close} for i in range(n)]


def _structure_bars() -> list[dict]:
    """96 bar berstruktur (uji pivot): turun ke ~99.5 (support), naik ke
    ~100.5 (resistance pertama), pullback, rally ke ~101.1 (swing), balik100."""
    closes = []
    for i in range(96):
        if i < 24:
            c = 100.0 - 0.5 * i / 24            # turun → 99.5
        elif i < 36:
            c = 99.5 + 0.01 * (i - 24)          # sideways bawah → 99.62
        elif i < 56:
            c = 99.62 + 0.88 * (i - 36) / 20    # rally → 100.5
        elif i < 64:
            c = 100.5 - 0.3 * (i - 56) / 8      # pullback → 100.2
        elif i < 74:
            c = 100.2 + 0.9 * (i - 64) / 10     # rally → 101.1
        else:
            c = 101.1 - 1.1 * (i - 74) / 21     # turun → 100.0
        closes.append(c)
    peaks = {56, 74}                             # wick ekstra → pivot ketat
    bars = []
    prev = 100.0
    for i, c in enumerate(closes):
        o = prev
        bars.append({"openTime": i * 300_000, "closeTime": i * 300_000 + 299_999,
                     "open": o,
                     "high": max(o, c) + 0.3 + (0.06 if i in peaks else (i % 5) * 0.002),
                     "low": min(o, c) - 0.3 - (0.06 if i == 24 else (i % 4) * 0.002),
                     "close": c, "volume": 10.0, "quoteVolume": 10.0 * c,
                     "takerBuyQuote": 5.0 * c})
        prev = c
    return bars


def selftest() -> None:
    # ATR: TR diketahui → rata-rata jalan
    b3 = [
        {"openTime": 0, "closeTime": 299_999, "open": 100, "high": 100,
         "low": 100, "close": 100, "volume": 10, "quoteVolume": 1000,
         "takerBuyQuote": 500},
        {"openTime": 300_000, "closeTime": 599_999, "open": 100, "high": 102,
         "low": 99, "close": 101, "volume": 10, "quoteVolume": 1010,
         "takerBuyQuote": 505},
        {"openTime": 600_000, "closeTime": 899_999, "open": 101, "high": 103,
         "low": 100, "close": 102, "volume": 10, "quoteVolume": 1020,
         "takerBuyQuote": 510},
    ]
    assert abs(atr(b3) - 3.0) < 1e-9, atr(b3)

    # plan_long datar: SL = 100−1.5, TP = swing100.5 (bukan2ATR=102)
    flat = _flat_bars(20)
    pl = plan_long(100.0, flat)
    assert abs(pl["sl"] - 98.5) < 1e-9 and abs(pl["tp"] - 100.5) < 1e-9, pl
    assert pl["guard"] == "HOLD" and not pl["pressure"]

    # plan_short mirror: SL = 101.5, TP = swing99.5
    ps = plan_short(100.0, flat)
    assert abs(ps["sl"] - 101.5) < 1e-9 and abs(ps["tp"] - 99.5) < 1e-9, ps

    # struktur: pivot resistance/support dipakai (bukan cuma ATR/swing)
    sb = _structure_bars()
    ph, pl = pivots(sb)
    assert ph and pl, (ph, pl)
    a_s = atr(sb)
    res = min(p for _, p in ph if p > 100.0)    # resistance terdekat
    sup = max(p for _, p in pl if p < 100.0)    # support terdekat
    L = plan_long(100.0, sb)
    S = plan_short(100.0, sb)
    assert abs(L["tp"] - res) < 1e-9, (L, res)          # TP = resistance
    assert abs(L["sl"] - sup) < 1e-9, (L, sup)          # SL = support
    assert L["sl"] > 100.0 - SL_ATR * a_s + 1e-9        # menang dari pagar ATR
    assert L["tp"] + 1e-9 < min(100.0 + TP_ATR * a_s, swing8h(sb)[1])
    assert abs(S["sl"] - min(res, 100.0 + SL_ATR * a_s)) < 1e-9, S
    assert abs(S["tp"] - min(max(100.0 - TP_ATR * a_s, sup),
                             100.0 - 0.5 * a_s)) < 1e-9, S

    # pra-dump: pump ekstrem + climax beli → TIGHTEN lalu EXIT
    hot = []
    px = 100.0
    for i in range(96):
        px *= 1.02
        qv = 1000.0
        hot.append({"openTime": i * 300_000, "closeTime": i * 300_000 + 299_999,
                    "open": px / 1.02, "high": px * 1.01, "low": px / 1.02 / 1.01,
                    "close": px, "volume": qv / px, "quoteVolume": qv,
                    "takerBuyQuote": qv * 0.70})
    d = dump_score(hot)
    assert 0.6 <= d < 0.85 and guard_action(d) == "TIGHTEN", d
    for b in hot[-3:]:
        b["takerBuyQuote"] = b["quoteVolume"] * 0.85
    d2 = dump_score(hot)
    assert d2 >= D_EXIT and guard_action(d2) == "EXIT", d2
    assert plan_long(100.0, hot)["guard"] == "EXIT"

    # tekanan: 2 close di bawah pita → True; taker-sell 60% → True
    br = _flat_bars(20)
    assert not pressure(br, "LONG")
    br[-1]["close"] = br[-2]["close"] = 99.0
    assert pressure(br, "LONG")
    br = _flat_bars(20)
    br[-1]["takerBuyQuote"] = br[-1]["quoteVolume"] * 0.40   # sell 60%
    assert pressure(br, "LONG")
    br2 = _flat_bars(20)
    br2[-1]["close"] = br2[-2]["close"] = 101.0
    br2[-1]["takerBuyQuote"] = br2[-1]["quoteVolume"] * 0.60  # buy 60%
    assert pressure(br2, "SHORT")

    # LQ auto %: ATR=3, s0=100 → TP 6% / SL 4.5%; clamp atas 10%
    tp, sl = lq_atr_pct(b3)  # ATR=3, s0=102 → tp≈5.88% / sl≈4.41%
    assert 5.5 < tp < 6.2 and 4.0 < sl < 4.7, (tp, sl)
    tp2, sl2 = lq_atr_pct([{"high": 10_000, "low": 0.0, "close": 100.0}] * 15)
    assert tp2 == 10.0 and sl2 == 10.0, (tp2, sl2)   # di-clamp ke hi=10

    # momentum mati
    assert momentum_dead(0, MOMENTUM_MIN_MS, 0.0, 1.0)
    assert not momentum_dead(0, MOMENTUM_MIN_MS, 0.6, 1.0)
    assert not momentum_dead(0, 60_000, 0.0, 1.0)
    assert not momentum_dead(0, MOMENTUM_MIN_MS, 0.0, 0.0)

    print("exits selftest OK")
    print(f"  SL=struktur(support)∧∓{SL_ATR}·ATR · TP=struktur(resisten)∧±{TP_ATR}·ATR "
          f"(pivot ✓) · tekanan ✓ · pra-dump ✓ · momentum ✓ · LQ auto% ✓")


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="TP/SL adaptif (exits.py)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        selftest()
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
