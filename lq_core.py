"""lq_core.py — LQ-Short Hunter (port rumus repo LoOp575/gt ke Python stdlib).

Repo gt (Next.js) isinya README + rumus saja (kode aslinya belum di-push);
ini port setia rumusnya:

  LiquidityPressure : L = 0.4*SpotFlow + 0.3*OIFlow + 0.3*LiquidationMagnet
  LiquidationMagnet : (ShortLiqAbove - LongLiqBelow) / (sum)
                      → di sini dipakai PROXY GRATIS (funding + rasio
                        long/short) karena data likuiditas asli berbayar;
                        hasilnya dilabeli "magnet (proxy)" — bukan data asli.
  AdjustedDrift     : muAdjusted = mu + λ·L
  MonteCarlo GBM    : S_T = S0·exp((muAdjusted − ½σ²)·T + σ·√T·Z)
  ExpectedValue     : EV = P_TP·Gain − P_SL·Loss

Horizon: intraday 4–12 jam (user pilih). Market: FUTURES (data OI/funding/
long-short ratio hanya ada di sana — Binance public API, gratis).

Data per koin (5 request, gratis):
  - klines 1h×168  → mu (48 jam), sigma (168 jam), SpotFlow taker 24h, harga
  - openInterestHist (1h×25) → OIFlow
  - fundingRate (×4) → komponen magnet
  - globalLongShortAccountRatio + topLongShortPositionRatio → magnet

Self-test: python3 lq_core.py --selftest   (tanpa jaringan — demo_raw)
CLI satu koin : python3 lq_core.py BTCUSDT --tp 1.5 --sl 1.0 -t 8
"""
from __future__ import annotations

import json
import math
import random
import time
from typing import Any

import data as d

FAPI = "https://fapi.binance.com"

# Ambang verdict (transparan — semua angka ditampilkan di dashboard):
MIN_P_DOWN = 0.55     # P(turun) minimal
OI_SCALE = 0.05       # skala normalisasi ΔOI 24 jam (5% = "besar")
FUND_SCALE = 1e-4     # skala funding wajar (0.01%/8h = 1e-4)
MC_PATHS = 1500       # jalur Monte Carlo

# ── racikan "Pump-Fade" (diskusi user: pump/funding tinggi → titik short) ──
PUMP_GATE = 0.55          # syarat "pump agresif"
PUMP_GATE_FUND = 0.35     # syarat minimum pump kalau funding tinggi
FUND_HIGH = 3e-4          # funding dianggap tinggi (0.03% per interval)
KAPPA_DEFAULT = 0.0015    # tarikan regresi per unit Pump (per jam)
MU_WINDOW = 6             # jam — mu pasca-pump (48j masih kebawa euforia)
W_SPOT, W_OI, W_MAGNET = 0.40, 0.25, 0.35  # bobot L hasil racikan


# ---------------------------------------------------------------------------#
# Fetch (5 endpoint futures — semuanya public/gratis)
# ---------------------------------------------------------------------------#

def _fapi(path: str, **params: Any) -> Any:
    q = "&".join(f"{k}={v}" for k, v in params.items())
    return d._get_json(f"{FAPI}{path}?{q}", 15)


def fetch_raw(symbol: str, market: str = "futures") -> dict:
    """Ambil semua bahan mentah 1 koin. Sebagian gagal = komponen netral
    (0) + dicatat di 'partial' — tidak pernah berhenti total."""
    partial: list[str] = []
    now = int(time.time() * 1000)

    try:
        raw = d._fetch_page(symbol, "1h", limit=168, market=market, timeout=15)
        bars = d.drop_unclosed(d.validate([d.parse_kline(r) for r in raw]), "1h")
        if len(bars) < 50:
            raise RuntimeError(f"klines 1h kurang ({len(bars)})")
    except Exception:
        raise  # klines wajib — tanpa ini nggak ada mu/sigma/harga
    try:
        oi = _fapi("/futures/data/openInterestHist",
                   symbol=symbol, period="1h", limit=30)
    except Exception as exc:  # noqa: BLE001
        oi, _ = [], f"OI: {exc}"
        partial.append("OI")
    try:
        fund = _fapi("/fapi/v1/fundingRate", symbol=symbol, limit=4)
    except Exception:
        fund, _ = [], "funding"
        partial.append("funding")
    try:
        gls = _fapi("/futures/data/globalLongShortAccountRatio",
                    symbol=symbol, period="1h", limit=24)
    except Exception:
        gls, _ = [], "gls"
        partial.append("LS-akun")
    try:
        tls = _fapi("/futures/data/topLongShortPositionRatio",
                    symbol=symbol, period="1h", limit=24)
    except Exception:
        tls, _ = [], "tls"
        partial.append("LS-top")
    return {"symbol": symbol, "bars": bars, "oi": oi, "funding": fund,
            "g_ls": gls, "t_ls": tls, "partial": partial, "ts": now}


def demo_raw(symbol: str, seed: int | None = None) -> dict:
    """Bahan mentah sintetis deterministik (selftest / mode demo dashboard)."""
    rnd = random.Random(seed if seed is not None else abs(hash(symbol)) % 10_000)
    px = 50_000.0
    bars = []
    t0 = int(time.time() * 1000) - 168 * 3_600_000
    for i in range(168):
        ret = rnd.gauss(0.0002, 0.004)
        o = px
        px = px * math.exp(ret)
        qv = 1_000 + rnd.random() * 500
        bars.append({
            "openTime": t0 + i * 3_600_000, "closeTime": t0 + (i + 1) * 3_600_000,
            "open": o, "high": max(o, px) * 1.001, "low": min(o, px) * 0.999,
            "close": px, "volume": qv / px, "quoteVolume": qv,
            "trades": 1000, "takerBuyQuote": qv * (0.5 + rnd.gauss(0, 0.03)),
            "takerBuyBase": qv * 0.5 / px, "quoteVolume": qv,
        })
    oi0 = 1e8
    oi = [{"sumOpenInterest": oi0 * (1 + i * 0.001 + rnd.gauss(0, 0.01)),
           "sumOpenInterestValue": oi0, "timestamp": t0 + i * 3_600_000}
          for i in range(30)]
    fund = [{"fundingRate": rnd.gauss(0.0001, 0.00005)} for _ in range(4)]
    gls = [{"longShortRatio": 1 + rnd.gauss(0, 0.1)} for _ in range(24)]
    tls = [{"longShortRatio": 1 + rnd.gauss(0, 0.15)} for _ in range(24)]
    return {"symbol": symbol, "bars": bars, "oi": oi, "funding": fund,
            "g_ls": gls, "t_ls": tls, "partial": [], "ts": int(time.time() * 1000)}


# ---------------------------------------------------------------------------#
# Rumus gt
# ---------------------------------------------------------------------------#

def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _clamp(x: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def score(raw: dict, *, tp_pct: float = 1.5, sl_pct: float = 1.0,
          t_hours: float = 8.0, lam: float = 0.0008,
          kappa: float = KAPPA_DEFAULT) -> dict:
    """Hitung gerbang pump + L + adjusted drift + Monte Carlo GBM → EV (SHORT)."""
    bars = raw["bars"]
    closes = [b["close"] for b in bars]
    s0 = closes[-1]

    # mu 6 JAM terakhir (pasca-pump) & sigma 168 jam — per jam
    rets = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
    mu_h = _mean(rets[-MU_WINDOW:])
    sigma_h = math.sqrt(_mean([(r - _mean(rets)) ** 2 for r in rets[-168:]]))
    sigma_h = max(sigma_h, 1e-6)

    # ── gerbang Pump-Fade: "koin sudah naik / funding tinggi" ──
    vwap_num = sum((b["high"] + b["low"] + b["close"]) / 3 * b.get("volume", 0.0)
                   for b in bars[-20:])
    vwap_den = sum(b.get("volume", 0.0) for b in bars[-20:])
    vwap20 = (vwap_num / vwap_den) if vwap_den > 0 else s0
    high24 = max(b["high"] for b in bars[-24:])
    ret24 = (closes[-1] / closes[-25] - 1.0) if len(closes) >= 25 else 0.0
    ext = (s0 / vwap20 - 1.0) if vwap20 > 0 else 0.0
    pump = (0.6 * max(0.0, math.tanh(ret24 / 0.05))
            + 0.4 * max(0.0, math.tanh(ext / 0.04)))
    fund = raw.get("funding") or []
    fund_avg = (_mean([float(f.get("fundingRate", 0) or 0) for f in fund])
                if fund else 0.0)
    gate = bool(pump >= PUMP_GATE
                or (fund_avg >= FUND_HIGH and pump >= PUMP_GATE_FUND))

    # SpotFlow 24h: 2·takerShare − 1 ∈ [−1, 1]  (spot flow gt)
    tb = sum(b.get("takerBuyQuote", 0.0) for b in bars[-24:])
    qv = sum(b.get("quoteVolume", 0.0) for b in bars[-24:])
    spot = (2.0 * tb / qv - 1.0) if qv > 0 else 0.0

    # OIFlow: ΔOI 24h diarahkan arah harga (gt: OI flow)
    oi_flow = 0.0
    oi = raw.get("oi") or []
    if len(oi) >= 25:
        o0 = float(oi[-25].get("sumOpenInterest", 0) or 0)
        o1 = float(oi[-1].get("sumOpenInterest", 0) or 0)
        if o0 > 0:
            dp = closes[-1] / closes[-25] - 1.0 if len(closes) >= 25 else 0.0
            oi_flow = math.tanh((o1 - o0) / o0 / OI_SCALE) * (
                1.0 if dp > 1e-4 else -1.0 if dp < -1e-4 else 0.0)

    # LiquidationMagnet PROXY (data liq asli tidak gratis):
    # funding tinggi + long menumpuk → long di bawah dominan → magnet < 0
    fund_s = math.tanh(fund_avg / FUND_SCALE)
    g = raw.get("g_ls") or []
    t_ = raw.get("t_ls") or []
    g_s = math.tanh(float(g[-1].get("longShortRatio", 1)) - 1.0) if g else 0.0
    t_s = math.tanh(float(t_[-1].get("longShortRatio", 1)) - 1.0) if t_ else 0.0
    crowd_long = _clamp((fund_s + g_s + t_s) / 3.0)
    magnet = -crowd_long

    # L (bobot racikan: 0.40 spot / 0.25 OI / 0.35 magnet) + drift sadar pump
    L = W_SPOT * spot + W_OI * oi_flow + W_MAGNET * magnet
    mu_adj = mu_h + lam * L - kappa * pump

    # Monte Carlo GBM (rumus gt 4) — terminal, sesuai README
    rnd = random.Random(raw["symbol"])
    tp, sl = tp_pct / 100.0, sl_pct / 100.0
    sqrt_t = math.sqrt(t_hours)
    p_down = p_tp = p_sl = 0
    for _ in range(MC_PATHS):
        z = rnd.gauss(0.0, 1.0)
        st = s0 * math.exp((mu_adj - 0.5 * sigma_h ** 2) * t_hours
                           + sigma_h * sqrt_t * z)
        if st < s0:
            p_down += 1
        if st <= s0 * (1.0 - tp):
            p_tp += 1
        if st >= s0 * (1.0 + sl):
            p_sl += 1
    p_down /= MC_PATHS
    p_tp /= MC_PATHS
    p_sl /= MC_PATHS

    # EV (rumus gt 5) — gain/loss dalam pecahan harga
    ev = p_tp * tp - p_sl * sl

    verdict = ("SIAP SHORT"
               if (gate and L < 0 and p_down >= MIN_P_DOWN and ev > 0)
               else "—")
    return {
        "symbol": raw["symbol"], "price": s0,
        "change24": (closes[-1] / closes[-25] - 1.0) if len(closes) >= 25 else 0.0,
        "L": round(L, 4), "spot": round(spot, 4), "oi_flow": round(oi_flow, 4),
        "magnet": round(magnet, 4), "crowd_long": round(crowd_long, 4),
        "mu_h": round(mu_h, 6), "sigma_h": round(sigma_h, 6),
        "p_down": round(p_down, 4), "p_tp": round(p_tp, 4), "p_sl": round(p_sl, 4),
        "ev_pct": round(ev * 100, 4), "verdict": verdict,
        "pump": round(pump, 4), "gate": gate, "funding_avg": fund_avg,
        "ret24": ret24, "ext": ext, "vwap20": vwap20, "high24": high24,
        "tp_pct": tp_pct, "sl_pct": sl_pct, "t_hours": t_hours, "lam": lam,
        "kappa": kappa, "partial": raw.get("partial", []),
    }


# ---------------------------------------------------------------------------#
# Self-test & CLI
# ---------------------------------------------------------------------------#

def selftest() -> None:
    raw = demo_raw("BTCUSDT", seed=7)
    r = score(raw, tp_pct=1.5, sl_pct=1.0, t_hours=8.0, lam=0.0008)
    for k in ("L", "spot", "oi_flow", "magnet", "p_down", "p_tp", "p_sl", "ev_pct"):
        assert k in r, k
    for k in ("spot", "oi_flow", "magnet", "crowd_long"):
        assert -1.0 <= r[k] <= 1.0, (k, r[k])
    assert 0 <= r["p_down"] <= 1 and 0 <= r["p_tp"] <= 1 and 0 <= r["p_sl"] <= 1
    assert r["verdict"] in ("SIAP SHORT", "—")
    # deterministik: raw sama → hasil sama (MC di-seed per simbol)
    r2 = score(raw, tp_pct=1.5, sl_pct=1.0, t_hours=8.0, lam=0.0008)
    assert r == r2, "MC harus deterministik"
    # κ besar → mu_adj turun → P_turun naik (monoton, MC di-seed sama)
    r3 = score(raw, tp_pct=1.5, sl_pct=1.0, t_hours=8.0, kappa=0.02)
    assert r3["p_down"] >= r["p_down"], (r3["p_down"], r["p_down"])
    # gerbang pump: +8% dalam 24 jam → lolos
    raw_p = demo_raw("PUMPUSDT", seed=11)
    n = len(raw_p["bars"])
    for i in range(n - 24, n):
        for k in ("open", "high", "low", "close"):
            raw_p["bars"][i][k] *= 1.08
    rp = score(raw_p)
    assert rp["pump"] >= PUMP_GATE and rp["gate"] is True, rp["pump"]
    # funding tinggi (0.05%) + pump sedang (+4%) → tetap lolos gerbang
    raw_f = demo_raw("FUNDUSDT", seed=13)
    m = len(raw_f["bars"])
    for i in range(m - 12, m):
        for k in ("open", "high", "low", "close"):
            raw_f["bars"][i][k] *= 1.04
    raw_f["funding"] = [{"fundingRate": 0.0005}] * 4
    rf = score(raw_f)
    assert rf["gate"] is True and rf["pump"] < PUMP_GATE, (rf["pump"], rf["gate"])
    # harga datar total → gerbang tertutup, verdict "—"
    raw_s = demo_raw("FLATUSDT", seed=17)
    px = raw_s["bars"][0]["close"]
    for b in raw_s["bars"]:
        b["open"] = b["high"] = b["low"] = b["close"] = px
    rs = score(raw_s)
    assert rs["gate"] is False and rs["verdict"] == "—", (rs["gate"], rs["verdict"])
    # partial: bahan hilang → komponen netral, tetap jalan
    raw_bad = demo_raw("XRPUSDT", seed=9)
    raw_bad["oi"], raw_bad["funding"] = [], []
    raw_bad["partial"] = ["OI", "funding"]
    r4 = score(raw_bad)
    assert r4["oi_flow"] == 0.0 and r4["partial"] == ["OI", "funding"]
    print("lq_core selftest OK")
    print(f"  demo BTCUSDT: L={r['L']:+.3f} (spot {r['spot']:+.3f} · "
          f"OI {r['oi_flow']:+.3f} · magnet {r['magnet']:+.3f})")
    print(f"  P_turun {r['p_down']:.1%} · P_TP {r['p_tp']:.1%} · "
          f"P_SL {r['p_sl']:.1%} · EV {r['ev_pct']:+.3f}% → {r['verdict']}")


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="LQ-Short Hunter (gt) — futures")
    ap.add_argument("symbol", nargs="?")
    ap.add_argument("--tp", type=float, default=1.5)
    ap.add_argument("--sl", type=float, default=1.0)
    ap.add_argument("-t", "--hours", type=float, default=8.0)
    ap.add_argument("--lam", type=float, default=0.0008)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        selftest()
        return 0
    if not a.symbol:
        ap.error("butuh SYMBOL (atau --selftest)")
    raw = demo_raw(a.symbol) if a.demo else fetch_raw(a.symbol)
    r = score(raw, tp_pct=a.tp, sl_pct=a.sl, t_hours=a.hours, lam=a.lam)
    print(json.dumps(r, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
