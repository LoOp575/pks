"""dashboard.py — dashboard web sederhana untuk analisis fp5m (stdlib only).

Cara jalan di VPS:
    python3 dashboard.py --port 8080
    buka http://<ip-vps>:8080   (atau ssh -L 8080:localhost:8080 vps)

Endpoint:
    GET /                        → dashboard.html
    GET /api/overview?symbol&market&demo
        → bias 1D + trigger 5M + kartu sinyal + candle 1D/5M (chart)
    GET /api/backtest?symbol&days&market&hold&side&fee&slip&demo
        → laporan backtest (teks) + statistik

Data: Binance public API GRATIS (klines spot/futures) lewat data.py
(fallback host binance.com → vision → us / fapi). Bila live gagal
(jaringan/geo), otomatis pakai data sintetis dan DILABELI jujur
"source: synthetic" di response & badge di UI — tidak pernah pura-pura live.

Self-test: python3 dashboard.py --selftest
"""
from __future__ import annotations

import argparse
import json
import math
import re
import threading
import time
import zlib
from dataclasses import asdict, is_dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import data as market_data
import exits
import fp5m
import lq_core
import paper
import short_lq
import sig5m as sg
from config import CACHE_DIR
from fp_core import MIN_CANDLES, analyze_daily

HTML_PATH = Path(__file__).with_name("dashboard.html")
CACHE_TTL = 60.0          # detik cache overview (jangan hajar Binance tiap refresh)
_FORCE_DEMO = False        # di-set oleh flag --demo
MODEL_LOCK = threading.Lock()  # serialisasi baca/tulis global FEE/HOLD/ENTRY
SYMBOL_RE = re.compile(r"^[A-Z0-9]{4,20}$")

_cache: dict[str, tuple[float, dict]] = {}
_last_good: dict[str, tuple[float, dict]] = {}  # overview live terakhir → anti loncat chart
_cache_lock = threading.Lock()


# ---------------------------------------------------------------------------#
# Util
# ---------------------------------------------------------------------------#

def _jsonable(o):
    if is_dataclass(o):
        o = asdict(o)
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None  # inf/NaN tidak valid di JSON
    return o


def _q(qs: dict, name: str, default, cast=str, *, lo=None, hi=None, choices=None):
    raw = qs.get(name, [default])[0]
    try:
        val = cast(raw)
    except (TypeError, ValueError):
        val = default
    if choices and val not in choices:
        val = default
    if lo is not None and val < lo:
        val = lo
    if hi is not None and val > hi:
        val = hi
    return val


def _symbol(qs: dict) -> str:
    sym = str(qs.get("symbol", ["BTCUSDT"])[0]).upper()
    return sym if SYMBOL_RE.match(sym) else "BTCUSDT"


def _cached(key: str, fn):
    with _cache_lock:
        hit = _cache.get(key)
        if hit and time.time() - hit[0] < CACHE_TTL:
            return hit[1]
    val = fn()
    with _cache_lock:
        _cache[key] = (time.time(), val)
    return val


def _candle(c: dict) -> dict:
    return {
        "t": c["openTime"], "o": c["open"], "h": c["high"],
        "l": c["low"], "c": c["close"], "v": c["volume"],
    }


# ---------------------------------------------------------------------------#
# Data loading (live → fallback sintetis berlabel)
# ---------------------------------------------------------------------------#

def _load_overview(symbol: str, market: str, demo: bool,
                   allow_synthetic: bool = True):
    """→ ((daily, bars5), source_label). Live dulu; gagal = sintetis berlabel
    (atau raise bila allow_synthetic=False — jalur last-good)."""
    if demo or _FORCE_DEMO:
        d, b = fp5m._synthetic_universe(
            7, phase0=zlib.crc32(symbol.encode()) % 40)
        return (d, b), "synthetic (demo)"
    try:
        daily = market_data.fetch_klines(symbol, "1d", limit=150,
                                         use_cache=False, market=market)
        bars5 = market_data.fetch_klines(symbol, "5m", limit=1000,
                                         use_cache=False, market=market)
        if len(daily) >= MIN_CANDLES and len(bars5) >= sg.MIN_BARS_5M:
            return (daily, bars5), "live"
        reason = (f"data kurang: {len(daily)} candle 1D / {len(bars5)} bar 5M "
                  f"(butuh {MIN_CANDLES}/{sg.MIN_BARS_5M})")
    except Exception as exc:  # noqa: BLE001 — jaringan/geo/HTTP: jujur, bukan fatal
        reason = str(exc)[:160]
    if not allow_synthetic:
        raise RuntimeError(reason)
    d, b = fp5m._synthetic_universe(7)
    return (d, b), f"synthetic (live gagal: {reason})"


def _load_backtest(symbol: str, market: str, days: int, demo: bool):
    if demo or _FORCE_DEMO:
        return fp5m._synthetic_universe(days), "synthetic (demo)"
    try:
        now = int(time.time() * 1000)
        start = now - days * 86_400_000
        daily = market_data.fetch_klines(symbol, "1d", limit=150,
                                         use_cache=False, market=market)
        bars5 = market_data.fetch_klines_range(symbol, "5m", start, now,
                                               market=market)
        if len(daily) >= MIN_CANDLES and len(bars5) > 100:
            return (daily, bars5), "live"
        reason = f"data kurang ({len(bars5)} bar 5M)"
    except Exception as exc:  # noqa: BLE001
        reason = str(exc)[:160]
    return fp5m._synthetic_universe(days), f"synthetic (live gagal: {reason})"


# ---------------------------------------------------------------------------#
# API payloads
# ---------------------------------------------------------------------------#

def build_overview(symbol: str, market: str, demo: bool) -> dict:
    key = f"ov|{symbol}|{market}|{int(demo)}"
    return _cached(key, lambda: _build_overview_resilient(symbol, market, demo, key))


def _build_overview_resilient(symbol: str, market: str, demo: bool, key: str) -> dict:
    """Live dulu. Gagal → pakai hasil live terakhir (<10 menit) supaya chart
    tidak loncat ke sintetis pas refresh; kalau belum ada → sintetis berlabel."""
    try:
        payload = _build_overview(symbol, market, demo, allow_synthetic=False)
        if payload.get("source") == "live":
            with _cache_lock:
                _last_good[key] = (time.time(), payload)
        return payload
    except Exception as exc:  # noqa: BLE001
        if not (demo or _FORCE_DEMO):
            lg = _last_good.get(key)
            if lg and time.time() - lg[0] < 600:
                stale = json.loads(json.dumps(lg[1]))
                stale["source"] = (f"live (cache {int(time.time() - lg[0])}dtk; "
                                   f"live gagal: {str(exc)[:160]})")
                return stale
        return _build_overview(symbol, market, demo)  # sintetis berlabel jujur


def _build_overview(symbol: str, market: str, demo: bool,
                    allow_synthetic: bool = True) -> dict:
    (daily, bars5), source = _load_overview(symbol, market, demo,
                                            allow_synthetic)
    # Waktu "sekarang": live = jam nyata; sintetis = bar terakhir (biar deadline masuk akal)
    now_ms = (int(time.time() * 1000) if source == "live"
              else bars5[-1]["closeTime"] + 1)

    with MODEL_LOCK:
        bias = analyze_daily(daily)
        if bias is None:
            return {"ok": False,
                    "error": f"riwayat 1D kurang ({len(daily)} candle)"}
        sig = sg.compute_signal(bias, bars5, now_ms=now_ms)

    card = None
    if sig.side != "FLAT":
        card = {
            "action": "BELI" if sig.side == "LONG" else "JUAL",
            "side": sig.side,
            "limit_price": sig.features.vwap20,
            "cancel_price": sig.cancel_level,
            "deadline_ms": sig.entry_ms + sg.PULLBACK_MAX_BARS * 300_000,
            "hold_minutes": sg.HOLD_MINUTES,
        }

    return {
        "ok": True,
        "source": source,
        "symbol": symbol,
        "market": market,
        "generatedAt": int(time.time() * 1000),
        "nowMs": now_ms,
        "bias": _jsonable(bias),
        "trigger": sig.features.to_dict(),
        "signal": {
            "side": sig.side,
            "reasons": sig.reasons,
            "p_final": round(sig.p_final, 4),
            "p_dir_1d": round(sig.p_dir_1d, 4),
            "p_trigger_up": round(sig.p_trigger_up, 4),
            "entry_price": sig.entry_price,
            "entry_ms": sig.entry_ms,
            "exit_ms": sig.exit_ms,
            "cancel_level": sig.cancel_level,
            "break_even_p": round(sig.break_even_p, 4),
            "ev_est_pct": round(sig.ev_est_pct, 4),
            "required_move_pct": round(sig.required_move_pct, 4),
            "card": card,
        },
        "chart": {
            "m5": [_candle(c) for c in bars5[-200:]],
            "d1": [_candle(c) for c in daily[-150:]],
        },
        "stats": {"bars5": len(bars5), "daily": len(daily)},
    }


def build_backtest(symbol: str, market: str, days: int, hold: int,
                   side: str, fee: float, slip: float, demo: bool) -> dict:
    hold = max(5, (int(hold) // 5) * 5)  # floor ke kelipatan 5
    (daily, bars5), source = _load_backtest(symbol, market, days, demo)

    prev = (sg.FEE, sg.SLIP, sg.ROUND_TRIP_COST, sg.HOLD_MINUTES, sg.ENTRY_MODE)
    try:
        with MODEL_LOCK:
            sg.FEE, sg.SLIP = fee, slip
            sg.ROUND_TRIP_COST = 2.0 * (fee + slip)
            sg.HOLD_MINUTES = hold
            sg.ENTRY_MODE = "pullback"
            r = fp5m.run_backtest(daily, bars5, symbol=symbol,
                                  side_filter=side, hold_bars=hold // 5)
            report = fp5m.format_backtest(r, market=market)
            econ = _economics(bars5, hold)
    finally:
        with MODEL_LOCK:
            (sg.FEE, sg.SLIP, sg.ROUND_TRIP_COST,
             sg.HOLD_MINUTES, sg.ENTRY_MODE) = prev

    if source != "live":
        report = f"> data: {source}\n" + report
    return {"ok": bool(r.get("ok")), "source": source,
            "report": report, "stats": _jsonable(r), "economics": econ,
            "error": r.get("reason")}


def _economics(bars5: list[dict], hold: int) -> dict:
    """Break-even win rate untuk durasi hold (σ_T = σ_5m·√(T/5m))."""
    if len(bars5) <= 10:
        return {}
    rets = [math.log(bars5[i]["close"] / bars5[i - 1]["close"])
            for i in range(1, len(bars5))]
    m = sum(rets) / len(rets)
    var = sum((x - m) ** 2 for x in rets) / max(len(rets) - 1, 1)
    sig5 = math.sqrt(var)
    sig_hold = sig5 * math.sqrt(hold / 5.0)
    cost = sg.ROUND_TRIP_COST
    be = 0.5 + cost / (2.0 * sg.K_ABS_MOVE * max(sig_hold, 1e-12))
    return {
        "sigma5mPct": round(sig5 * 100, 4),
        "sigmaHoldPct": round(sig_hold * 100, 4),
        "avgMovePct": round(sg.K_ABS_MOVE * sig_hold * 100, 4),
        "costPct": round(cost * 100, 4),
        "breakEvenP": round(be, 4),
        "impossible": be > 1.0,
    }


# ---------------------------------------------------------------------------#
# Scanner multi-coin (koin mana yang siap entry?)
# ---------------------------------------------------------------------------#

DEFAULT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "DOGEUSDT",
    "ADAUSDT", "AVAXUSDT", "LINKUSDT", "DOTUSDT", "LTCUSDT", "ATOMUSDT",
    "NEARUSDT", "ARBUSDT", "OPUSDT", "INJUSDT", "SUIUSDT", "APTUSDT",
    "FILUSDT", "TRXUSDT",
]


def _lean_signal(symbol: str, daily, bars5, source: str) -> dict:
    now_ms = (int(time.time() * 1000) if source == "live"
              else bars5[-1]["closeTime"] + 1)
    with MODEL_LOCK:
        bias = analyze_daily(daily)
        if bias is None:
            return {"symbol": symbol, "side": "NO_DATA", "source": source,
                    "reasons": [f"riwayat 1D kurang ({len(daily)} candle)"]}
        sig = sg.compute_signal(bias, bars5, now_ms=now_ms)
    out = {
        "symbol": symbol, "side": sig.side, "source": source,
        "p_final": round(sig.p_final, 3), "reasons": sig.reasons,
        "price": sig.entry_price, "vwap": sig.features.vwap20,
        "rvol": sig.features.vol_ratio, "skew": sig.features.skew,
        "mom_pct": round(sig.features.mom * 100, 3),
        "cancel": sig.cancel_level,
        "deadline_ms": sig.entry_ms + sg.PULLBACK_MAX_BARS * 300_000,
        "instab": bias.params.bias_instab,
    }
    if sig.side in ("LONG", "SHORT"):
        plan = (exits.plan_long if sig.side == "LONG"
                else exits.plan_short)(sig.features.vwap20, bars5)
        out.update({
            "tp": round(plan["tp"], 6) if plan.get("tp") else None,
            "sl": round(plan["sl"], 6) if plan.get("sl") else None,
            "atr": round(plan.get("atr") or 0.0, 6),
            "guard": plan.get("guard", "HOLD"),
            "dump": round(plan.get("dump") or 0.0, 3),
            "pressure": bool(plan.get("pressure")),
        })
    return out


def _scan_one(symbol: str, market: str, demo: bool) -> dict:
    """Lean signal per koin — watchlist (fetch 1000 bar, dipakai chart juga)."""
    key = f"sc|{symbol}|{market}|{int(demo)}"

    def compute() -> dict:
        (daily, bars5), source = _load_overview(symbol, market, demo)
        return _lean_signal(symbol, daily, bars5, source)

    return _cached(key, compute)


def _fetch_light(symbol: str, interval: str, market: str, limit: int = 99):
    """Fetch ringan TANPA cache/tulis file — untuk scan seluruh market
    (99 bar≈ weight 1 vs 1000 bar weight 5; anti 1.000 file cache per scan)."""
    raw = market_data._fetch_page(symbol, interval, limit=limit,
                                  market=market, timeout=15)
    candles = market_data.validate([market_data.parse_kline(r) for r in raw])
    return market_data.drop_unclosed(candles, interval)


def _scan_one_full(symbol: str, market: str, demo: bool) -> dict:
    """Lean signal ringan: 99+99 bar — cukup buat semua jendela trigger
    (min 40 bar; RVOL 23, taker 12, vwap/skew 20, sigma 30)."""
    key = f"scf|{symbol}|{market}|{int(demo)}"

    def compute() -> dict:
        if demo or _FORCE_DEMO:
            daily, bars5 = fp5m._synthetic_universe(
                7, phase0=zlib.crc32(symbol.encode()) % 40)
            daily, bars5 = daily[-99:], bars5[-99:]
            source = "synthetic (demo)"
        else:
            daily = _fetch_light(symbol, "1d", market)
            bars5 = _fetch_light(symbol, "5m", market)
            source = "live"
            if len(daily) < MIN_CANDLES or len(bars5) < sg.MIN_BARS_5M:
                raise RuntimeError(
                    f"data kurang: {len(daily)} candle 1D / {len(bars5)} bar 5M")
        return _lean_signal(symbol, daily, bars5, source)

    return _cached(key, compute)


def build_scan(symbols: list[str], market: str, demo: bool) -> dict:
    from concurrent.futures import ThreadPoolExecutor

    def _safe(sym: str) -> dict:
        try:
            return _scan_one(sym, market, demo)
        except Exception as exc:  # noqa: BLE001 — 1 koin gagal ≠ scan gagal
            return {"symbol": sym, "side": "ERROR", "error": str(exc)[:100],
                    "reasons": [str(exc)[:100]]}

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_safe, symbols))

    def _key(r: dict):
        if r["side"] in ("LONG", "SHORT"):
            return (0, -abs(r.get("p_final", 0.5) - 0.5))  # terkuat di atas
        if r["side"] in ("ERROR", "NO_DATA"):
            return (1, 0)
        return (2, 0)

    results.sort(key=_key)
    ready = sum(1 for r in results if r["side"] in ("LONG", "SHORT"))
    global LAST_FP5M
    LAST_FP5M = {"results": list(results), "ts": int(time.time() * 1000),
                 "market": market}
    return {"ok": True, "count": len(results), "ready": ready,
            "results": results, "scannedAt": int(time.time() * 1000)}


# ---------------------------------------------------------------------------#
# Scan penuh — SEMUA pasangan USDT, job thread + progres (anti 429)
# ---------------------------------------------------------------------------#

_SKIP_BASES = {
    # stablecoin & fiat — nggak masuk akal discan buat strategi ini
    "USDC", "FDUSD", "TUSD", "DAI", "USDP", "USDD", "USD1", "USDS", "PYUSD",
    "EUR", "TRY", "BRL", "GBP", "AUD", "ARS", "COP", "MXN", "UAH", "RUB",
    "NGN", "ZAR", "PLN", "RON", "CZK", "BGN", "IDR", "JPY", "KRW", "CHF",
    "SEK", "NOK", "DKK", "CAD", "HKD", "SGD", "NZD", "ILS", "PHP", "THB",
    "MYR", "INR", "VND", "EGP", "KES", "GHS", "MAD", "PKR", "BDT", "LKR",
}

_SCAN_LOCK = threading.Lock()
_SCAN_JOB: dict | None = None


def _full_symbol_list(market: str) -> list[str]:
    """Semua simbol TRADING quote-USDT dari exchangeInfo (ikut fallback host)."""
    errors = []
    for _name, base in market_data.HOSTS[market]:
        info_url = base.replace("/klines", "/exchangeInfo")
        try:
            info = market_data._get_json(info_url, 20)
        except Exception as exc:  # noqa: BLE001
            errors.append(str(exc)[:80])
            continue
        syms = sorted({
            s["symbol"] for s in info.get("symbols", [])
            if s.get("status") == "TRADING"
            and s.get("quoteAsset") == "USDT"
            and s.get("baseAsset") not in _SKIP_BASES
        })
        if syms:
            return syms
    raise RuntimeError("gagal ambil exchangeInfo — " + "; ".join(errors[:2]))


def _run_full_job(job: dict) -> None:
    global LAST_FP5M
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _one(sym: str) -> dict:
        try:
            return _scan_one_full(sym, job["market"], job["demo"])
        except Exception:  # noqa: BLE001 — kemungkinan 429: kasih napas, ulangi
            time.sleep(1.2)
            try:
                return _scan_one_full(sym, job["market"], job["demo"])
            except Exception as exc:  # noqa: BLE001
                return {"symbol": sym, "side": "ERROR",
                        "error": str(exc)[:100], "reasons": [str(exc)[:100]]}

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(_one, s) for s in job["symbols"]]
            for fut in as_completed(futures):
                job["results"].append(fut.result())
    finally:
        job["running"] = False
        job["finishedAt"] = int(time.time() * 1000)
        LAST_FP5M = {"results": list(job["results"]),
                     "ts": job["finishedAt"], "market": job["market"]}


def _start_full_scan(market: str, demo: bool) -> dict:
    global _SCAN_JOB
    with _SCAN_LOCK:
        if _SCAN_JOB and _SCAN_JOB["running"]:
            return {"ok": True, "running": True, "resumed": True}
        try:
            if demo or _FORCE_DEMO:
                syms = list(DEFAULT_SYMBOLS)[:20]
            else:
                syms = _full_symbol_list(market)
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "error": str(exc)[:200]}
        _SCAN_JOB = {"symbols": syms, "market": market, "demo": demo,
                     "results": [], "running": True,
                     "startedAt": int(time.time() * 1000)}
        job = _SCAN_JOB
    threading.Thread(target=_run_full_job, args=(job,), daemon=True).start()
    return {"ok": True, "running": True, "total": len(syms)}


def _job_snapshot() -> dict:
    with _SCAN_LOCK:
        job = _SCAN_JOB
        if not job:
            return {"ok": True, "running": False, "done": 0, "total": 0,
                    "ready": 0, "results": []}
        results = list(job["results"])
        return {
            "ok": True, "running": job["running"], "done": len(results),
            "total": len(job["symbols"]),
            "ready": sum(1 for r in results if r["side"] in ("LONG", "SHORT")),
            "results": results, "startedAt": job["startedAt"],
            "market": job["market"], "finishedAt": job.get("finishedAt"),
        }


# ---------------------------------------------------------------------------#
# LQ-Short Hunter (rumus gt) — job panel: koin lelah / siap short
# ---------------------------------------------------------------------------#

_LQ_LOCK = threading.Lock()
_LQ_JOB: dict | None = None


def _lq_one(symbol: str, params: dict, demo: bool) -> dict:
    """1 koin: bahan mentah (cache 60 dtk) → skor L + Monte Carlo gt."""
    force = demo or _FORCE_DEMO
    key = f"lqraw|{symbol}|{int(force)}"
    raw = _cached(key, (lambda: lq_core.demo_raw(symbol)) if force
                  else (lambda: lq_core.fetch_raw(symbol)))
    tp = float(params.get("tp") or 0)
    sl = float(params.get("sl") or 0)
    if tp < 0.2 or sl < 0.2:          # 0 = auto → ikut ATR (exits.py)
        a_tp, a_sl = exits.lq_atr_pct(raw.get("bars") or [])
        tp = tp if tp >= 0.2 else a_tp
        sl = sl if sl >= 0.2 else a_sl
    r = lq_core.score(raw, tp_pct=tp, sl_pct=sl,
                      t_hours=params["t"], lam=params["lam"])
    r["source"] = "demo" if force else "live"
    return r


def _lq_log(result: dict) -> None:
    """Catat SIAP SHORT ke .cache/lq_signals.jsonl — bahan riset nanti
    (user pilih live dulu; log ini bikin evaluasi belakangan mungkin)."""
    if result.get("verdict") != "SIAP SHORT":
        return
    try:
        from config import CACHE_DIR
        p = Path(CACHE_DIR)
        p.mkdir(exist_ok=True)
        with open(p / "lq_signals.jsonl", "a") as f:
            f.write(json.dumps({**result, "loggedAt": int(time.time() * 1000)},
                               ensure_ascii=False) + "\n")
    except Exception:  # noqa: BLE001 — logging nggak boleh mematikan scan
        pass


def _run_lq_job(job: dict) -> None:
    global LAST_LQ
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _one(sym: str) -> dict:
        try:
            r = _lq_one(sym, job["params"], job["demo"])
        except Exception:  # noqa: BLE001 — kemungkinan 429: napas lalu ulang
            time.sleep(1.2)
            try:
                r = _lq_one(sym, job["params"], job["demo"])
            except Exception as exc:  # noqa: BLE001
                return {"symbol": sym, "verdict": "ERROR",
                        "error": str(exc)[:100]}
        _lq_log(r)
        return r

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(_one, s) for s in job["symbols"]]
            for fut in as_completed(futures):
                job["results"].append(fut.result())
    finally:
        job["running"] = False
        job["finishedAt"] = int(time.time() * 1000)
        LAST_LQ = {"results": list(job["results"]),
                   "startedAt": job["startedAt"], "params": job["params"]}


def _start_lq(symbols: list[str], params: dict, demo: bool) -> dict:
    global _LQ_JOB
    with _LQ_LOCK:
        if _LQ_JOB and _LQ_JOB["running"]:
            return {"ok": True, "running": True, "resumed": True}
        _LQ_JOB = {"symbols": symbols, "params": params, "demo": demo,
                   "results": [], "running": True,
                   "startedAt": int(time.time() * 1000)}
        job = _LQ_JOB
    threading.Thread(target=_run_lq_job, args=(job,), daemon=True).start()
    return {"ok": True, "running": True, "total": len(symbols)}


def _lq_snapshot() -> dict:
    with _LQ_LOCK:
        job = _LQ_JOB
        if not job:
            return {"ok": True, "running": False, "done": 0, "total": 0,
                    "siap": 0, "results": []}
        results = list(job["results"])
        return {
            "ok": True, "running": job["running"], "done": len(results),
            "total": len(job["symbols"]),
            "siap": sum(1 for r in results if r.get("verdict") == "SIAP SHORT"),
            "results": results, "startedAt": job["startedAt"],
            "params": job["params"],
        }


# ---------------------------------------------------------------------------#
# SHORT LQ — Monte Carlo short engine (LoOp575/Short) — job panel
# ---------------------------------------------------------------------------#

_SHORT_LOCK = threading.Lock()
_SHORT_JOB: dict | None = None


def _short_one(symbol: str, params: dict, demo: bool) -> dict:
    """1 koin: bahan mentah (cache 60 dtk, sama dengan LQ) → mesin short."""
    force = demo or _FORCE_DEMO
    key = f"lqraw|{symbol}|{int(force)}"
    raw = _cached(key, (lambda: lq_core.demo_raw(symbol)) if force
                  else (lambda: lq_core.fetch_raw(symbol)))
    r = short_lq.evaluate(raw, tp_pct=params["tp"], sl_pct=params["sl"],
                          days=params["days"],
                          sims=int(params.get("sims") or short_lq.DEF_SIMS))
    r["source"] = "demo" if force else "live"
    return r


def _run_short_job(job: dict) -> None:
    global LAST_SHORT
    from concurrent.futures import ThreadPoolExecutor, as_completed

    def _one(sym: str) -> dict:
        try:
            return _short_one(sym, job["params"], job["demo"])
        except Exception:  # noqa: BLE001 — kemungkinan 429: napas lalu ulang
            time.sleep(1.2)
            try:
                return _short_one(sym, job["params"], job["demo"])
            except Exception as exc:  # noqa: BLE001
                return {"symbol": sym, "verdict": "ERROR",
                        "error": str(exc)[:100]}

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(_one, s) for s in job["symbols"]]
            for fut in as_completed(futures):
                job["results"].append(fut.result())
    finally:
        job["running"] = False
        job["finishedAt"] = int(time.time() * 1000)
        LAST_SHORT = {"results": list(job["results"]),
                      "startedAt": job["startedAt"], "params": job["params"]}


def _start_short(symbols: list[str], params: dict, demo: bool) -> dict:
    global _SHORT_JOB
    with _SHORT_LOCK:
        if _SHORT_JOB and _SHORT_JOB["running"]:
            return {"ok": True, "running": True, "resumed": True}
        _SHORT_JOB = {"symbols": symbols, "params": params, "demo": demo,
                      "results": [], "running": True,
                      "startedAt": int(time.time() * 1000)}
        job = _SHORT_JOB
    threading.Thread(target=_run_short_job, args=(job,), daemon=True).start()
    return {"ok": True, "running": True, "total": len(symbols)}


def _short_snapshot() -> dict:
    with _SHORT_LOCK:
        job = _SHORT_JOB
        if not job:
            return {"ok": True, "running": False, "done": 0, "total": 0,
                    "siap": 0, "watch": 0, "results": []}
        results = list(job["results"])
        return {
            "ok": True, "running": job["running"], "done": len(results),
            "total": len(job["symbols"]),
            "siap": sum(1 for r in results if r.get("verdict") == "SIAP SHORT"),
            "watch": sum(1 for r in results if r.get("verdict") == "WATCH"),
            "danger": sum(1 for r in results if r.get("verdict") == "DANGER"),
            "results": results, "startedAt": job["startedAt"],
            "params": job["params"],
        }


# ---------------------------------------------------------------------------#
# DEMO DESK — kertas trading otomatis $1.100 (BUKAN uang asli, bukan eksekusi)
# ---------------------------------------------------------------------------#

_PAPER_LOCK = threading.Lock()
_PAPER: dict | None = None
_PAPER_DEMO = False
_PAPER_PATH = Path(CACHE_DIR) / "paper_account.json"
LAST_FP5M: dict = {"results": [], "ts": 0, "market": "futures"}
LAST_LQ: dict = {"results": [], "startedAt": 0, "params": {}}
LAST_SHORT: dict = {"results": [], "startedAt": 0, "params": {}}


def _fetch_prices(items: set[tuple[str, str]], demo: bool) -> dict[str, float]:
    """{(market, symbol)} → {'spot:SYM': harga}. Batch ticker per market;
    demo → harga datar deterministik per simbol (crc32)."""
    out: dict[str, float] = {}
    if not items:
        return out
    if demo or _FORCE_DEMO:
        t_min = time.time() / 60.0
        for mkt, sym in items:
            # universe sintetis yang SAMA kayak scan demo; harga = VWAP20 ×
            # (faktor ±0.03%) × noise quasi-sinus ±0.55% → limit kena saat
            # "retest", TP/SL/tekanan kejadian natural antar tick
            _d, b = fp5m._synthetic_universe(
                7, phase0=zlib.crc32(sym.encode()) % 40)
            tp = [(x["high"] + x["low"] + x["close"]) / 3 for x in b[-20:]]
            vv = [x.get("volume", 0.0) for x in b[-20:]]
            den = sum(vv)
            vwap = (sum(t * v for t, v in zip(tp, vv)) / den) if den else b[-1]["close"]
            h = zlib.crc32(sym.encode())
            noise = (0.6 * math.sin(t_min * 0.7 + (h % 628) / 100.0)
                     + 0.4 * math.sin(t_min * 0.29 + ((h // 628) % 628) / 100.0))
            factor = 1.0 + ((h % 601) - 300) / 1_000_000.0
            out[f"{mkt}:{sym}"] = vwap * factor * (1.0 + 0.0055 * noise)
        return out
    by_mkt: dict[str, list[str]] = {}
    for mkt, sym in items:
        by_mkt.setdefault(mkt, []).append(sym)
    for mkt, syms in by_mkt.items():
        base = ("https://api.binance.com/api/v3/ticker/price" if mkt == "spot"
                else "https://fapi.binance.com/fapi/v1/ticker/price")
        url = base + "?symbols=" + quote(json.dumps(sorted(set(syms))))
        try:
            for row in market_data._get_json(url, 10):
                out[f"{mkt}:{row['symbol']}"] = float(row["price"])
        except Exception:  # noqa: BLE001 — gagal = tick dilewati, coba lagi nanti
            continue
    return out


def _paper_tick_locked(now_ms: int) -> dict:
    items = {(o["market"], o["symbol"])
             for o in _PAPER["orders"] + _PAPER["positions"]}
    # kandidat LQ SIAP SHORT butuh harga futures saat open_new (market order)
    for r in LAST_LQ.get("results", []):
        if r.get("verdict") == "SIAP SHORT":
            items.add(("futures", r["symbol"]))
    for r in LAST_SHORT.get("results", []):
        if r.get("verdict") == "SIAP SHORT":
            items.add(("futures", r["symbol"]))
    prices = _fetch_prices(items, _PAPER_DEMO)
    return paper.tick(_PAPER, now_ms=now_ms, prices=prices,
                      fp5m_results=LAST_FP5M.get("results", []),
                      lq_results=LAST_LQ.get("results", []),
                      lq_id=LAST_LQ.get("startedAt", 0),
                      short_results=LAST_SHORT.get("results", []),
                      short_id=LAST_SHORT.get("startedAt", 0),
                      fp5m_market=LAST_FP5M.get("market", "futures"),
                      hold_minutes=sg.HOLD_MINUTES)


def _paper_loop() -> None:
    import sys
    while True:
        time.sleep(30)
        try:
            with _PAPER_LOCK:
                if _PAPER and _PAPER.get("auto"):
                    _paper_tick_locked(int(time.time() * 1000))
                    paper.save(_PAPER, _PAPER_PATH)
        except Exception as exc:  # noqa: BLE001 — engine tak boleh mati
            print(f"[paper] tick gagal: {exc}", file=sys.stderr, flush=True)


def _paper_snapshot() -> dict:
    with _PAPER_LOCK:
        if _PAPER is None:
            return paper.snapshot(paper.new_state())
        return paper.snapshot(_PAPER)


def _paper_action(action: str, value: int) -> dict:
    global _PAPER
    with _PAPER_LOCK:
        if _PAPER is None:
            _PAPER = paper.new_state()
        if action == "reset":
            _PAPER = paper.new_state()
        elif action == "auto":
            _PAPER["auto"] = value == 1
        paper.save(_PAPER, _PAPER_PATH)
        return paper.snapshot(_PAPER)


# ---------------------------------------------------------------------------#
# HTTP server
# ---------------------------------------------------------------------------#

class Handler(BaseHTTPRequestHandler):
    server_version = "fp5m-dashboard/1.0"

    def log_message(self, fmt, *args):  # quieter log
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: dict, code: int = 200) -> None:
        body = json.dumps(_jsonable(payload), ensure_ascii=False).encode()
        self._send(code, body, "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802
        try:
            url = urlparse(self.path)
            qs = parse_qs(url.query)
            if url.path in ("/", "/index.html"):
                html = HTML_PATH.read_bytes()
                self._send(200, html, "text/html; charset=utf-8")
                return
            if url.path == "/api/overview":
                self._json(build_overview(
                    _symbol(qs),
                    _q(qs, "market", "futures", str, choices=["futures"]),
                    _q(qs, "demo", 0, int) == 1,
                ))
                return
            if url.path == "/api/backtest":
                self._json(build_backtest(
                    _symbol(qs),
                    _q(qs, "market", "futures", str, choices=["futures"]),
                    _q(qs, "days", 30, int, lo=5, hi=90),
                    _q(qs, "hold", 5, int, lo=5, hi=60),  # di-floor ke kelipatan 5 di bawah
                    _q(qs, "side", "both", str, choices=["both", "long", "short"]),
                    _q(qs, "fee", 0.0002, float, lo=0.0, hi=0.002),
                    _q(qs, "slip", 0.0001, float, lo=0.0, hi=0.002),
                    _q(qs, "demo", 0, int) == 1,
                ))
                return
            if url.path == "/api/scan":
                raw = str(qs.get("symbols", [""])[0])
                syms = [s.upper() for s in re.split(r"[,\s]+", raw) if s]
                syms = [s for s in syms if SYMBOL_RE.match(s)][:30]
                if not syms:
                    syms = list(DEFAULT_SYMBOLS)
                self._json(build_scan(
                    syms,
                    _q(qs, "market", "futures", str, choices=["futures"]),
                    _q(qs, "demo", 0, int) == 1,
                ))
                return
            if url.path == "/api/scan/start":
                self._json(_start_full_scan(
                    _q(qs, "market", "futures", str, choices=["futures"]),
                    _q(qs, "demo", 0, int) == 1,
                ))
                return
            if url.path == "/api/scan/status":
                self._json(_job_snapshot())
                return
            if url.path == "/api/lq/start":
                demo = _q(qs, "demo", 0, int) == 1
                params = {
                    "tp": _q(qs, "tp", 1.5, float, lo=0.0, hi=10),
                    "sl": _q(qs, "sl", 1.0, float, lo=0.0, hi=10),
                    "t": _q(qs, "t", 8.0, float, lo=1, hi=24),
                    "lam": _q(qs, "lam", 0.0008, float, lo=0.0, hi=0.01),
                }
                raw = str(qs.get("symbols", ["watch"])[0])
                if raw.strip().lower() == "all":
                    if demo or _FORCE_DEMO:
                        syms = list(DEFAULT_SYMBOLS)[:20]
                    else:
                        try:
                            syms = _full_symbol_list("futures")
                        except Exception as exc:  # noqa: BLE001
                            self._json({"ok": False,
                                        "error": str(exc)[:200]})
                            return
                else:
                    syms = [s.upper() for s in re.split(r"[,\s]+", raw) if s]
                    syms = [s for s in syms if SYMBOL_RE.match(s)][:30]
                    if not syms:
                        syms = list(DEFAULT_SYMBOLS)[:10]
                self._json(_start_lq(syms, params, demo))
                return
            if url.path == "/api/lq/status":
                self._json(_lq_snapshot())
                return
            if url.path == "/api/short/start":
                demo = _q(qs, "demo", 0, int) == 1
                params = {
                    "tp": _q(qs, "tp", 5.0, float, lo=0.1, hi=50),
                    "sl": _q(qs, "sl", 3.0, float, lo=0.1, hi=50),
                    "days": _q(qs, "days", 7.0, float, lo=1, hi=365),
                    "sims": _q(qs, "sims", 50000, int, lo=1000, hi=100000),
                }
                raw = str(qs.get("symbols", ["watch"])[0])
                if raw.strip().lower() == "all":
                    if demo or _FORCE_DEMO:
                        syms = list(DEFAULT_SYMBOLS)[:20]
                    else:
                        try:
                            syms = _full_symbol_list("futures")
                        except Exception as exc:  # noqa: BLE001
                            self._json({"ok": False,
                                        "error": str(exc)[:200]})
                            return
                else:
                    syms = [s.upper() for s in re.split(r"[,\s]+", raw) if s]
                    syms = [s for s in syms if SYMBOL_RE.match(s)][:30]
                    if not syms:
                        syms = list(DEFAULT_SYMBOLS)[:10]
                self._json(_start_short(syms, params, demo))
                return
            if url.path == "/api/short/status":
                self._json(_short_snapshot())
                return
            if url.path == "/api/paper":
                action = qs.get("action", [""])[0]
                if action in ("reset", "auto"):
                    self._json(_paper_action(action, _q(qs, "value", 1, int)))
                else:
                    self._json(_paper_snapshot())
                return
            self._json({"ok": False, "error": "not found"}, 404)
        except Exception as exc:  # noqa: BLE001 — jangan matiin server
            self._json({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, 500)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Dashboard analisis fp5m (stdlib only)")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--demo", action="store_true",
                    help="paksa data sintetis (tanpa jaringan)")
    ap.add_argument("--selftest", action="store_true",
                    help="uji payload overview+backtest lalu keluar")
    args = ap.parse_args(argv)

    if args.selftest:
        ov = build_overview("BTCUSDT", "futures", demo=True)
        assert ov["ok"] and ov["signal"]["side"] in ("LONG", "SHORT", "FLAT"), ov
        assert len(ov["chart"]["m5"]) > 100 and ov["bias"]["params"]["sigma_d"] > 0
        bt = build_backtest("BTCUSDT", "futures", 7, 5, "both", 0.0002, 0.0001, True)
        assert bt["ok"] and "VERDICT" in bt["report"], bt
        assert bt["economics"]["breakEvenP"] > 0.5
        sc = build_scan(["BTCUSDT", "ETHUSDT"], "futures", demo=True)
        assert sc["ok"] and sc["count"] == 2, sc
        assert all(r["side"] in ("LONG", "SHORT", "FLAT", "NO_DATA", "ERROR")
                   for r in sc["results"]), sc
        st = _start_full_scan("futures", demo=True)
        assert st["ok"] and st["total"] == 20, st
        for _ in range(100):  # tunggu job demo selesai (maks 20 dtk)
            snap = _job_snapshot()
            if not snap["running"]:
                break
            time.sleep(0.2)
        snap = _job_snapshot()
        assert not snap["running"] and snap["done"] == 20, snap
        assert all(r["side"] in ("LONG", "SHORT", "FLAT", "ERROR", "NO_DATA")
                   for r in snap["results"]), snap
        lst = _start_lq(["BTCUSDT", "ETHUSDT"],
                        {"tp": 1.5, "sl": 1.0, "t": 8.0, "lam": 0.0008},
                        demo=True)
        assert lst["ok"] and lst["total"] == 2, lst
        for _ in range(100):  # tunggu job LQ demo selesai
            with _LQ_LOCK:
                lj = _LQ_JOB
            if lj and not lj["running"]:
                break
            time.sleep(0.2)
        with _LQ_LOCK:
            lj = _LQ_JOB
        assert lj and len(lj["results"]) == 2, lj
        assert all(r.get("verdict") in ("SIAP SHORT", "—")
                   for r in lj["results"]), lj
        slq = _start_short(["BTCUSDT", "ETHUSDT"],
                           {"tp": 5.0, "sl": 3.0, "days": 7.0, "sims": 10000},
                           demo=True)
        assert slq["ok"] and slq["total"] == 2, slq
        for _ in range(100):  # tunggu job Short LQ demo selesai
            with _SHORT_LOCK:
                sj = _SHORT_JOB
            if sj and not sj["running"]:
                break
            time.sleep(0.2)
        with _SHORT_LOCK:
            sj = _SHORT_JOB
        assert sj and len(sj["results"]) == 2, sj
        assert all(r.get("verdict") in ("SIAP SHORT", "WATCH", "DANGER",
                                        "NO_SHORT", "ERROR")
                   for r in sj["results"]), sj
        exits.selftest()
        paper.selftest()
        ps = paper.snapshot(paper.new_state())
        assert ps["equity"] == 1100.0 and ps["stats"]["open"] == 0, ps
        print("dashboard selftest OK")
        print(f"  overview: side={ov['signal']['side']} source={ov['source']}")
        print(f"  backtest: {bt['stats'].get('n')} trade, "
              f"break-even {bt['economics']['breakEvenP'] * 100:.1f}%")
        return 0

    global _FORCE_DEMO, _PAPER, _PAPER_DEMO
    if args.demo:
        _FORCE_DEMO = True
    _PAPER_DEMO = bool(args.demo)
    with _PAPER_LOCK:
        _PAPER = paper.load(_PAPER_PATH)
    threading.Thread(target=_paper_loop, daemon=True).start()

    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"fp5m dashboard → http://{args.host}:{args.port}")
    print("  data: Binance public API (gratis) · fallback sintetis berlabel")
    print("  Ctrl+C untuk berhenti")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nberhenti.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
