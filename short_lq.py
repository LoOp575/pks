#!/usr/bin/env python3
"""short_lq.py — mesin SHORT LQ: port Monte Carlo short engine
(https://github.com/LoOp575/Short → monteCarlo.js) ke Python stdlib.

Pipeline (persis source): input → repair level → magnet likuiditas →
liquidity pressure → mu_adj → MC GBM n jalur → probabilitas → score → status.

Status source — angka persis, TIDAK diubah:
  probSL > 0.45             → DANGER_STOP_RISK   (dicek pertama)
  score ≥ 0.70 ∧ EV > 0     → SHORT_VALID        → "SIAP SHORT" di menu
  score ≥ 0.55              → SHORT_WATCH        → "WATCH"
  selainnya                  → NO_SHORT          → "WATCH" bila gerbang pump
score = 0.4·probDown + 0.3·probTP + 0.2·clamp(EV%) − 0.1·probSL → clamp [0,1]

Data-asli (kebijakan repo): cluster likuidasi asli (shortLiqAbove/
longLiqBelow) tidak tersedia di API Binance gratis → memakai PROXY magnet
funding + rasio long/short (sama seperti gt), lalu DIPETAKAN ke bentuk
cluster sa=(1+m)/2 · lb=(1−m)/2 supaya mesin menghitung magnet sendiri.
Histogram chart source tidak dibawa (tabel menu butuh angka, bukan plot).

Bahan mentah dari lq_core.fetch_raw (klines 1h×168, OI, funding, L/S).
mu = return 24 jam annualized · sigma = σ jam × √8760 (annualized).

Selftest: python3 short_lq.py --selftest
"""
from __future__ import annotations

import math
import random
import time
from typing import Any

import lq_core

# ── default source (monteCarlo.js) — jangan diubah ──
DEF_SIMS = 50_000
DEF_DAYS = 7.0
DEF_ANNUAL_VOL = 0.65
DEF_LAMBDA = 0.5
# ── default menu (keputusan user: TP/SL diperlebar) ──
DEF_TP_PCT = 5.0
DEF_SL_PCT = 3.0


def clamp(value: float, lo: float, hi: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(v):
        return 0.0
    return min(max(v, lo), hi)


def to_number(value: Any, fallback: float = 0.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return fallback
    return v if math.isfinite(v) else fallback


def repair_short_levels(price: float, raw_tp: Any, raw_sl: Any
                        ) -> tuple[float, float, float]:
    """Hard repair (port persis): TP wajib di bawah harga, SL di atas."""
    price = max(1e-12, to_number(price, 65000.0))
    tp = to_number(raw_tp, price * 0.96)
    sl = to_number(raw_sl, price * 1.03)
    if not math.isfinite(tp) or tp <= 0 or tp >= price:
        tp = price * 0.96
    if not math.isfinite(sl) or sl <= price:
        sl = price * 1.03
    tp = max(price * 1e-6, min(tp, price * 0.999))
    sl = max(sl, price * 1.001)
    return price, tp, sl


def calc_liquidation_magnet(short_liq_above: float, long_liq_below: float) -> float:
    sa = max(0.0, to_number(short_liq_above, 0.0))
    lb = max(0.0, to_number(long_liq_below, 0.0))
    total = sa + lb
    return 0.0 if total == 0 else (sa - lb) / total


def calc_liquidity_pressure(spot_flow: float, oi_flow: float,
                            liquidation_magnet: float) -> float:
    return (0.4 * clamp(spot_flow, -1, 1)
            + 0.3 * clamp(oi_flow, -1, 1)
            + 0.3 * clamp(liquidation_magnet, -1, 1))


def status_of(prob_sl: float, score: float, ev: float) -> str:
    """Status source — pure function (mudah diuji)."""
    if prob_sl > 0.45:
        return "DANGER_STOP_RISK"
    if score >= 0.7 and ev > 0:
        return "SHORT_VALID"
    if score >= 0.55:
        return "SHORT_WATCH"
    return "NO_SHORT"


def normalize_simulation_input(raw: dict) -> dict:
    price, tp, sl = repair_short_levels(raw.get("currentPrice"),
                                        raw.get("takeProfit"),
                                        raw.get("stopLoss"))
    return {
        "currentPrice": price,
        "takeProfit": tp,
        "stopLoss": sl,
        "mu": clamp(to_number(raw.get("mu"), 0.0), -5, 5),
        "lambda": clamp(to_number(raw.get("lambda"), DEF_LAMBDA), 0, 2),
        "annualVolatility": clamp(to_number(raw.get("annualVolatility"),
                                            DEF_ANNUAL_VOL), 0.01, 5),
        "daysForecast": clamp(to_number(raw.get("daysForecast"), DEF_DAYS), 1, 365),
        "simulations": int(round(clamp(to_number(raw.get("simulations"),
                                                  DEF_SIMS), 1000, 100000))),
        "spotFlow": clamp(to_number(raw.get("spotFlow"), 0.0), -1, 1),
        "oiFlow": clamp(to_number(raw.get("oiFlow"), 0.0), -1, 1),
        "shortLiqAbove": max(0.0, to_number(raw.get("shortLiqAbove"), 0.0)),
        "longLiqBelow": max(0.0, to_number(raw.get("longLiqBelow"), 0.0)),
    }


def validate_short_setup(p: dict) -> list[str]:
    errors = []
    if p["currentPrice"] <= 0:
        errors.append("currentPrice must be greater than 0")
    if p["takeProfit"] >= p["currentPrice"]:
        errors.append("For a short setup, takeProfit should be below currentPrice")
    if p["stopLoss"] <= p["currentPrice"]:
        errors.append("For a short setup, stopLoss should be above currentPrice")
    if p["annualVolatility"] <= 0:
        errors.append("annualVolatility must be greater than 0")
    if p["daysForecast"] <= 0:
        errors.append("daysForecast must be greater than 0")
    if p["simulations"] <= 0:
        errors.append("simulations must be greater than 0")
    return errors


def run_monte_carlo_simulation(raw_params: dict,
                               rnd: random.Random | None = None) -> dict:
    """Port runMonteCarloSimulation — MC GBM terminal (bukan first-passage)."""
    p = normalize_simulation_input(raw_params)
    errors = validate_short_setup(p)
    if errors:
        return {"ok": False, "errors": errors, "repairedInput": p}
    rnd = rnd if rnd is not None else random.Random()

    magnet = calc_liquidation_magnet(p["shortLiqAbove"], p["longLiqBelow"])
    pressure = calc_liquidity_pressure(p["spotFlow"], p["oiFlow"], magnet)
    mu_adj = p["mu"] + p["lambda"] * pressure
    sigma = p["annualVolatility"]
    t_years = p["daysForecast"] / 365.0
    n = p["simulations"]

    drift = (mu_adj - 0.5 * sigma * sigma) * t_years
    vol = sigma * math.sqrt(t_years)
    price = p["currentPrice"]
    tp, sl = p["takeProfit"], p["stopLoss"]

    prices: list[float] = []
    count_down = count_tp = count_sl = 0
    price_sum = 0.0
    for _ in range(n):
        z = rnd.gauss(0.0, 1.0)          # ≈ normalRandom() Box–Muller
        st = price * math.exp(drift + vol * z)
        prices.append(st)
        price_sum += st
        if st < price:
            count_down += 1
        if st <= tp:
            count_tp += 1
        if st >= sl:
            count_sl += 1

    prob_down = count_down / n
    prob_tp = count_tp / n
    prob_sl = count_sl / n
    gain = price - tp
    loss = sl - price
    ev = prob_tp * gain - prob_sl * loss
    ev_pct = ev / price

    score_raw = (0.4 * prob_down + 0.3 * prob_tp
                 + 0.2 * clamp(ev_pct, -1, 1) - 0.1 * prob_sl)
    score = clamp(score_raw, 0, 1)
    status = status_of(prob_sl, score, ev)

    ordered = sorted(prices)

    def percentile(q: float) -> float:
        if not ordered:
            return 0.0
        idx = min(max(int(len(ordered) * q), 0), len(ordered) - 1)
        return ordered[idx]

    return {
        "ok": True,
        "input": p,
        "liquidity": {"pressure": pressure, "magnet": magnet, "muAdjusted": mu_adj},
        "probabilities": {"probDown": prob_down, "probTP": prob_tp,
                          "probSL": prob_sl},
        "trade": {"expectedValue": ev, "expectedValuePct": ev_pct,
                  "gain": gain, "loss": loss,
                  "riskReward": (gain / loss) if loss else 0.0},
        "score": {"score": score, "scoreRaw": score_raw,
                  "scorePercent": round(score * 100), "status": status},
        "stats": {"median": percentile(0.5), "mean": price_sum / n,
                  "worst5": percentile(0.05), "best5": percentile(0.95)},
    }


# ---------------------------------------------------------------------------#
# Bahan dari bar — formula IDENTIK dengan lq_core.score (spot/oi/magnet/pump)
# ---------------------------------------------------------------------------#

def _flows(raw: dict) -> dict:
    """spotFlow, oiFlow, magnet PROXY, pump, gate — salinan formula gt."""
    bars = raw["bars"]
    closes = [b["close"] for b in bars]
    s0 = closes[-1]

    vwap_num = sum((b["high"] + b["low"] + b["close"]) / 3 * b.get("volume", 0.0)
                   for b in bars[-20:])
    vwap_den = sum(b.get("volume", 0.0) for b in bars[-20:])
    vwap20 = (vwap_num / vwap_den) if vwap_den > 0 else s0
    ret24 = (closes[-1] / closes[-25] - 1.0) if len(closes) >= 25 else 0.0
    ext = (s0 / vwap20 - 1.0) if vwap20 > 0 else 0.0
    pump = (0.6 * max(0.0, math.tanh(ret24 / 0.05))
            + 0.4 * max(0.0, math.tanh(ext / 0.04)))
    fund = raw.get("funding") or []
    fund_avg = (sum(float(f.get("fundingRate", 0) or 0) for f in fund) / len(fund)
                if fund else 0.0)
    gate = bool(pump >= lq_core.PUMP_GATE
                or (fund_avg >= lq_core.FUND_HIGH
                    and pump >= lq_core.PUMP_GATE_FUND))

    tb = sum(b.get("takerBuyQuote", 0.0) for b in bars[-24:])
    qv = sum(b.get("quoteVolume", 0.0) for b in bars[-24:])
    spot = (2.0 * tb / qv - 1.0) if qv > 0 else 0.0

    oi_flow = 0.0
    oi = raw.get("oi") or []
    if len(oi) >= 25:
        o0 = float(oi[-25].get("sumOpenInterest", 0) or 0)
        o1 = float(oi[-1].get("sumOpenInterest", 0) or 0)
        if o0 > 0:
            dp = ret24
            oi_flow = math.tanh((o1 - o0) / o0 / lq_core.OI_SCALE) * (
                1.0 if dp > 1e-4 else -1.0 if dp < -1e-4 else 0.0)

    # Magnet PROXY (cluster likuidasi asli = data berbayar): funding + L/S
    fund_s = math.tanh(fund_avg / lq_core.FUND_SCALE)
    g = raw.get("g_ls") or []
    t_ = raw.get("t_ls") or []
    g_s = math.tanh(float(g[-1].get("longShortRatio", 1)) - 1.0) if g else 0.0
    t_s = math.tanh(float(t_[-1].get("longShortRatio", 1)) - 1.0) if t_ else 0.0
    crowd_long = lq_core._clamp((fund_s + g_s + t_s) / 3.0)
    magnet = -crowd_long

    return {"spot": spot, "oiFlow": oi_flow, "magnet": magnet, "pump": pump,
            "gate": gate, "fundAvg": fund_avg, "ret24": ret24,
            "change24": ret24, "vwap20": vwap20}


def evaluate(raw: dict, *, tp_pct: float = DEF_TP_PCT,
             sl_pct: float = DEF_SL_PCT, days: float = DEF_DAYS,
             sims: int = DEF_SIMS, lam: float = DEF_LAMBDA) -> dict:
    """1 koin → hasil mesin + verdict menu.

    verdict: "SIAP SHORT" | "WATCH" | "DANGER" | "NO_SHORT" | "ERROR"
    WATCH = SHORT_WATCH source ∪ gerbang pump (koin pantauan).
    """
    try:
        bars = raw["bars"]
        closes = [b["close"] for b in bars]
        if len(closes) < 30:
            raise RuntimeError(f"klines kurang ({len(closes)})")
        s0 = closes[-1]

        # mu = return 24 jam annualized (keputusan diskusi) — clamp source
        if len(closes) >= 25 and closes[-25] > 0:
            mu = clamp(math.log(closes[-1] / closes[-25]) * 365.0, -5, 5)
        else:
            mu = 0.0
        # sigma annualized dari volatilitas per jam (168 jam terakhir)
        rets = [math.log(closes[i] / closes[i - 1])
                for i in range(1, len(closes)) if closes[i - 1] > 0]
        mean_r = sum(rets) / len(rets) if rets else 0.0
        var = sum((r - mean_r) ** 2 for r in rets[-168:]) / len(rets[-168:])
        sigma_h = max(math.sqrt(var), 1e-6)
        sigma_ann = clamp(sigma_h * math.sqrt(24 * 365), 0.01, 5)

        f = _flows(raw)
        # magnet PROXY → bentuk cluster (roundtrip persis: magnet kembali m)
        m = f["magnet"]
        sa, lb = (1.0 + m) / 2.0, (1.0 - m) / 2.0

        res = run_monte_carlo_simulation({
            "currentPrice": s0,
            "takeProfit": s0 * (1.0 - tp_pct / 100.0),
            "stopLoss": s0 * (1.0 + sl_pct / 100.0),
            "mu": mu, "lambda": lam,
            "annualVolatility": sigma_ann, "daysForecast": days,
            "simulations": sims,
            "spotFlow": f["spot"], "oiFlow": f["oiFlow"],
            "shortLiqAbove": sa, "longLiqBelow": lb,
        }, rnd=random.Random(raw.get("symbol") or "x"))
        if not res.get("ok"):
            return {"symbol": raw.get("symbol"), "verdict": "ERROR",
                    "error": "; ".join(res.get("errors") or ["invalid"])}

        st = res["score"]["status"]
        if st == "DANGER_STOP_RISK":
            verdict = "DANGER"
        elif st == "SHORT_VALID":
            verdict = "SIAP SHORT"
        elif st == "SHORT_WATCH":
            verdict = "WATCH"
        else:
            verdict = "WATCH" if f["gate"] else "NO_SHORT"
        return {
            "symbol": raw["symbol"], "price": s0,
            "verdict": verdict, "status": st,
            "score": round(res["score"]["score"], 4),
            "scorePct": res["score"]["scorePercent"],
            "probDown": round(res["probabilities"]["probDown"], 4),
            "probTP": round(res["probabilities"]["probTP"], 4),
            "probSL": round(res["probabilities"]["probSL"], 4),
            "ev": round(res["trade"]["expectedValue"], 6),
            "evPct": round(res["trade"]["expectedValuePct"] * 100, 4),
            "rr": round(res["trade"]["riskReward"], 3),
            "tpPrice": res["input"]["takeProfit"], "slPrice": res["input"]["stopLoss"],
            "tpPct": tp_pct, "slPct": sl_pct, "days": days, "sims": sims,
            "mu": round(mu, 6), "sigmaAnnual": round(sigma_ann, 4),
            "pressure": round(res["liquidity"]["pressure"], 4),
            "magnet": round(res["liquidity"]["magnet"], 4),
            "muAdj": round(res["liquidity"]["muAdjusted"], 6),
            "spot": round(f["spot"], 4), "oiFlow": round(f["oiFlow"], 4),
            "pump": round(f["pump"], 4), "gate": f["gate"],
            "fundAvg": f["fundAvg"], "change24": f["change24"],
            "median": res["stats"]["median"], "worst5": res["stats"]["worst5"],
            "best5": res["stats"]["best5"],
            "partial": raw.get("partial", []),
        }
    except Exception as exc:  # noqa: BLE001 — satu koin gagal tak boleh matikan scan
        return {"symbol": raw.get("symbol") or "?", "verdict": "ERROR",
                "error": str(exc)[:100]}


def selftest() -> None:
    # magnet & pressure — nilai pasti
    assert calc_liquidation_magnet(3, 1) == 0.5
    assert calc_liquidation_magnet(1, 3) == -0.5
    assert calc_liquidation_magnet(0, 0) == 0.0
    assert abs(calc_liquidity_pressure(1, 0, 0) - 0.4) < 1e-12
    assert abs(calc_liquidity_pressure(-1, -1, -1) + 1.0) < 1e-12

    # repair: TP di atas harga → dipaksa96% · SL di bawah →103%
    pr, tp, sl = repair_short_levels(100.0, 150.0, 90.0)
    assert (round(tp, 6), round(sl, 6)) == (96.0, 103.0), (tp, sl)
    _, tp2, sl2 = repair_short_levels(100.0, None, None)
    assert (round(tp2, 6), round(sl2, 6)) == (96.0, 103.0)

    # status (murni)
    assert status_of(0.5, 0.9, 10) == "DANGER_STOP_RISK"
    assert status_of(0.1, 0.75, 5) == "SHORT_VALID"
    assert status_of(0.1, 0.75, 0) == "SHORT_WATCH"   # EV=0 → bukan VALID
    assert status_of(0.1, 0.6, 5) == "SHORT_WATCH"
    assert status_of(0.1, 0.3, 5) == "NO_SHORT"

    # engine: DANGER terdorong naik · VALID terdorong turun (sigma mini)
    up = run_monte_carlo_simulation({
        "currentPrice": 100.0, "takeProfit": 99.0, "stopLoss": 100.1,
        "mu": 5.0, "lambda": 0.0, "annualVolatility": 0.01, "daysForecast": 7,
        "simulations": 5000, "spotFlow": 0, "oiFlow": 0,
        "shortLiqAbove": 1, "longLiqBelow": 0})
    assert up["ok"] and up["score"]["status"] == "DANGER_STOP_RISK", up["score"]
    down = run_monte_carlo_simulation({
        "currentPrice": 100.0, "takeProfit": 99.0, "stopLoss": 150.0,
        "mu": -5.0, "lambda": 0.0, "annualVolatility": 0.01, "daysForecast": 7,
        "simulations": 5000, "spotFlow": 0, "oiFlow": 0,
        "shortLiqAbove": 1, "longLiqBelow": 0})
    assert down["ok"] and down["score"]["status"] == "SHORT_VALID", down["score"]

    # evaluate (demo) — struktur + konsistensi score vs probabilitas
    raw = lq_core.demo_raw("BTCUSDT")
    r = evaluate(raw, sims=10_000)
    assert r["verdict"] in ("SIAP SHORT", "WATCH", "DANGER", "NO_SHORT"), r
    assert r["tpPrice"] < r["price"] < r["slPrice"], r
    exp = (0.4 * r["probDown"] + 0.3 * r["probTP"]
           + 0.2 * max(-1, min(1, r["evPct"] / 100)) - 0.1 * r["probSL"])
    assert abs(r["score"] - max(0.0, min(1.0, exp))) < 2e-3, (r["score"], exp)

    # kecepatan:50 k simulasi per koin
    t0 = time.perf_counter()
    run_monte_carlo_simulation({
        "currentPrice": 100.0, "takeProfit": 95.0, "stopLoss": 103.0,
        "mu": -0.5, "lambda": 0.5, "annualVolatility": 0.65,
        "daysForecast": 7, "simulations": DEF_SIMS,
        "spotFlow": -0.3, "oiFlow": -0.2, "shortLiqAbove": 1, "longLiqBelow": 0})
    ms = (time.perf_counter() - t0) * 1000
    print("short_lq selftest OK")
    print(f"  status ✓ repair ✓ magnet/pressure ✓ evaluate ✓ · "
          f"MC50k = {ms:.0f} ms/koin")


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="SHORT LQ — Monte Carlo short engine")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        selftest()
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
