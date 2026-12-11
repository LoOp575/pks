"""paper.py — DEMO DESK: kertas trading otomatis, modal $100 virtual.

Bukan uang asli, bukan eksekusi beneran — murni simulasi buat NGUKUR
AKURASI tool (fp5m + LQ-Hunter) sebelum disentuh uang riil.

Aturan (disepakati di diskusi):
  - Modal awal $100 (reset kapan aja), posisi = 25% equity, maks 4 buka
  - Fee round-trip 0.06% dipotong saat CLOSE (angka jujur kayak backtest)
  - fp5m  : entry LIMIT di VWAP (retest), batal kalau tak kena s/d +30 mnt,
            exit di +hold menit (default 5) — persis desain "trade 5 menit"
  - LQ    : entry MARKET saat verdict SIAP SHORT, exit TP / SL / horizon
  - Cooldown 30 menit per koin setelah close (anti sinyal dobel)
  - Leverage 1x, tanpa likuidasi/funding — PnL murni harga

State: .cache/paper_account.json (persisten antar restart).
Self-test: python3 paper.py --selftest
"""
from __future__ import annotations

import exits
import json
import os
import time
from pathlib import Path
from typing import Any

INITIAL = 1100.0       # modal demo ($100 + tambahan $1.000)
TRADE_NOTIONAL = 10.0  # modal tetap per trade (tanpa batas posisi)
FEE_RT = 0.0006        # 0.06% round-trip, dipotong saat close
COOLDOWN_MS = 30 * 60_000
MIN_EQUITY = 5.0
SEEN_CAP = 300
HIST_CAP = 500
LIMIT_WINDOW_MS = 30 * 60_000  # fp5m: limit hangus setelah 30 menit


def new_state() -> dict:
    return {
        "initial": INITIAL, "equity": INITIAL, "auto": True,
        "orders": [], "positions": [], "history": [], "cooldowns": {},
        "seen": [], "feePaid": 0.0, "updatedAt": int(time.time() * 1000),
    }


def save(state: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(state, f, ensure_ascii=False)
    os.replace(tmp, path)


def load(path: str | Path) -> dict:
    try:
        with open(path) as f:
            st = json.load(f)
        for k in ("equity", "orders", "positions", "history", "auto"):
            if k not in st:
                return new_state()
        st.setdefault("cooldowns", {})
        st.setdefault("seen", [])
        st.setdefault("feePaid", 0.0)
        # migrasi modal: $100 → $1.100 (+$1.000 tambahan user)
        old = float(st.get("initial", INITIAL))
        if old != INITIAL:
            st["equity"] = float(st.get("equity", old)) + (INITIAL - old)
            st["initial"] = INITIAL
        return st
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return new_state()


def _sign(side: str) -> float:
    return 1.0 if side == "LONG" else -1.0


def _cooldown_ok(state: dict, sym: str, now_ms: int) -> bool:
    return now_ms - state["cooldowns"].get(sym, 0) >= COOLDOWN_MS


def _busy(state: dict) -> set[str]:
    return ({p["symbol"] for p in state["positions"]}
            | {o["symbol"] for o in state["orders"]})


def _seen(state: dict, key: str) -> bool:
    return key in state["seen"]


def _mark(state: dict, key: str) -> None:
    state["seen"].append(key)
    if len(state["seen"]) > SEEN_CAP:
        del state["seen"][: len(state["seen"]) - SEEN_CAP]


def _close(state: dict, pos: dict, *, exit_px: float, exit_ms: int,
           reason: str) -> None:
    sign = _sign(pos["side"])
    ret = sign * (exit_px / pos["entry"] - 1.0)
    fee = pos["notional"] * FEE_RT
    pnl = pos["notional"] * ret - fee
    state["equity"] += pnl
    state["feePaid"] += fee
    state["history"].append({
        "symbol": pos["symbol"], "side": pos["side"], "source": pos["source"],
        "entry": pos["entry"], "exit": exit_px, "notional": pos["notional"],
        "pnl": round(pnl, 6), "fee": round(fee, 6), "reason": reason,
        "openedAt": pos["entryMs"], "closedAt": exit_ms,
    })
    if len(state["history"]) > HIST_CAP:
        del state["history"][: len(state["history"]) - HIST_CAP]
    state["cooldowns"][pos["symbol"]] = exit_ms


def open_new(state: dict, *, now_ms: int, prices: dict[str, float],
             fp5m_results: list[dict], lq_results: list[dict],
             lq_id: Any, short_results: list[dict] | None = None,
             short_id: Any = None, fp5m_market: str = "futures",
             hold_minutes: int = 5) -> int:
    """Buka order/posisi dari sinyal terakhir. fp5m → limit pending;
    LQ & Short SIAP SHORT → market (Short: horizon berhari-hari).
    Return jumlah yang dibuka."""
    if not state.get("auto"):
        return 0
    opened = 0
    busy = _busy(state)

    # ── fp5m: LONG/SHORT → limit order di VWAP ──
    for r in fp5m_results:
        if r.get("side") not in ("LONG", "SHORT"):
            continue
        sym = r["symbol"]
        key = f"fp5m|{sym}|{now_ms + LIMIT_WINDOW_MS}"
        if (_seen(state, key) or sym in busy
                or not _cooldown_ok(state, sym, now_ms)):
            continue
        deadline = now_ms + LIMIT_WINDOW_MS  # 30 mnt dari order dibuka
        state["orders"].append({
            "symbol": sym, "side": r["side"], "market": fp5m_market,
            "source": "fp5m", "limit": r["vwap"],
            "deadlineMs": deadline, "signalMs": now_ms,
            "holdMinutes": hold_minutes,
            "tp": r.get("tp"), "sl": r.get("sl"), "atr": r.get("atr") or 0.0,
        })
        _mark(state, key)
        busy.add(sym)
        opened += 1

    # ── LQ: SIAP SHORT → market ──
    for r in lq_results:
        if r.get("verdict") != "SIAP SHORT":
            continue
        sym = r["symbol"]
        key = f"lq|{sym}|{lq_id}"
        if (_seen(state, key) or sym in busy
                or not _cooldown_ok(state, sym, now_ms)):
            continue
        px = prices.get(f"futures:{sym}")
        if px is None or px <= 0:
            continue  # harga belum tersedia — coba tick berikutnya
        if state["equity"] < MIN_EQUITY:
            break
        notional = TRADE_NOTIONAL
        tp_pct = float(r.get("tp_pct", 1.5))
        sl_pct = float(r.get("sl_pct", 1.0))
        t_h = float(r.get("t_hours", 8.0))
        state["positions"].append({
            "symbol": sym, "side": "SHORT", "market": "futures",
            "source": "lq", "notional": notional,
            "entry": px, "entryMs": now_ms,
            "exitMs": now_ms + int(t_h * 3_600_000),
            "tp": px * (1 - tp_pct / 100.0),
            "sl": px * (1 + sl_pct / 100.0),
            "tpPct": tp_pct, "slPct": sl_pct, "tHours": t_h,
            "holdMinutes": None, "lastPrice": px,
        })
        _mark(state, key)
        busy.add(sym)
        opened += 1

    # ── Short LQ: SIAP SHORT → market (swing, horizon berhari-hari) ──
    for r in (short_results or []):
        if r.get("verdict") != "SIAP SHORT":
            continue
        sym = r["symbol"]
        key = f"short|{sym}|{short_id}"
        if (_seen(state, key) or sym in busy
                or not _cooldown_ok(state, sym, now_ms)):
            continue
        px = prices.get(f"futures:{sym}")
        if px is None or px <= 0:
            continue  # harga belum tersedia — coba tick berikutnya
        if state["equity"] < MIN_EQUITY:
            break
        days = float(r.get("days", 7.0))
        state["positions"].append({
            "symbol": sym, "side": "SHORT", "market": "futures",
            "source": "short", "notional": TRADE_NOTIONAL,
            "entry": px, "entryMs": now_ms,
            "exitMs": now_ms + int(days * 86_400_000),
            "tp": float(r["tpPrice"]), "sl": float(r["slPrice"]),
            "tpPct": float(r.get("tpPct") or 0),
            "slPct": float(r.get("slPct") or 0),
            "tHours": days * 24.0, "holdMinutes": None, "lastPrice": px,
        })
        _mark(state, key)
        busy.add(sym)
        opened += 1
    return opened


def tick(state: dict, *, now_ms: int, prices: dict[str, float],
         fp5m_results: list[dict], lq_results: list[dict], lq_id: Any,
         short_results: list[dict] | None = None, short_id: Any = None,
         fp5m_market: str = "futures", hold_minutes: int = 5) -> dict:
    """Siklus: isi limit → tutup (TP/SL/tekanan/momentum · LQ/Short: TP/SL/
    HORIZON) → buka baru."""
    filled = closed = cancelled = opened = 0

    # 1) isi / batalkan limit order fp5m
    for o in list(state["orders"]):
        px = prices.get(f"{o['market']}:{o['symbol']}")
        if now_ms >= o["deadlineMs"]:
            state["orders"].remove(o)
            state["history"].append({
                "symbol": o["symbol"], "side": o["side"], "source": "fp5m",
                "entry": None, "exit": None, "notional": 0.0,
                "pnl": 0.0, "fee": 0.0, "reason": "LIMIT-BATAL",
                "openedAt": o["signalMs"], "closedAt": now_ms,
            })
            state["cooldowns"][o["symbol"]] = now_ms
            cancelled += 1
            continue
        if px is None:
            continue
        hit = (px <= o["limit"]) if o["side"] == "LONG" else (px >= o["limit"])
        if not hit:
            continue
        state["orders"].remove(o)
        notional = TRADE_NOTIONAL
        if state["equity"] < MIN_EQUITY:
            continue
        tp, sl = o.get("tp"), o.get("sl")
        state["positions"].append({
            "symbol": o["symbol"], "side": o["side"], "market": o["market"],
            "source": "fp5m", "notional": notional,
            "entry": o["limit"], "entryMs": now_ms,
            "exitMs": now_ms + (exits.MOMENTUM_MIN_MS if tp and sl
                                else int(o["holdMinutes"] * 60_000)),
            "tp": tp, "sl": sl, "atr": o.get("atr") or 0.0,
            "holdMinutes": o["holdMinutes"],
            "lastPrice": o["limit"], "maxMove": 0.0, "pressFrom": 0,
        })
        filled += 1

    # 2) tutup posisi terbuka
    for p in list(state["positions"]):
        px = prices.get(f"{p['market']}:{p['symbol']}")
        if px is None or px <= 0:
            continue
        p["lastPrice"] = px
        reason = None
        exit_px = px
        if p["source"] == "fp5m":
            tp, sl, a = p.get("tp"), p.get("sl"), p.get("atr") or 0.0
            if tp and sl:
                p["maxMove"] = max(p.get("maxMove", 0.0), abs(px - p["entry"]))
                is_long = p["side"] == "LONG"
                if (px >= tp) if is_long else (px <= tp):
                    reason, exit_px = "TP", tp
                elif (px <= sl) if is_long else (px >= sl):
                    reason, exit_px = "SL", sl
                elif a > 0:
                    band = (p["entry"] - exits.BAND_ATR * a if is_long
                            else p["entry"] + exits.BAND_ATR * a)
                    outside = (px < band) if is_long else (px > band)
                    if outside:
                        if not p.get("pressFrom"):
                            p["pressFrom"] = now_ms
                        elif now_ms - p["pressFrom"] >= exits.PRESSURE_HOLD_MS:
                            reason, exit_px = "PRESSURE", px
                    else:
                        p["pressFrom"] = 0
                if reason is None and exits.momentum_dead(
                        p["entryMs"], now_ms, p.get("maxMove", 0.0), a):
                    reason, exit_px = "MOMENTUM", px
            elif now_ms >= p["exitMs"]:
                reason = "TIME"
        else:  # lq: TP / SL / horizon
            if p["side"] == "SHORT":
                if px <= p["tp"]:
                    reason, exit_px = "TP", p["tp"]
                elif px >= p["sl"]:
                    reason, exit_px = "SL", p["sl"]
            else:
                if px >= p["tp"]:
                    reason, exit_px = "TP", p["tp"]
                elif px <= p["sl"]:
                    reason, exit_px = "SL", p["sl"]
            if reason is None and now_ms >= p["exitMs"]:
                reason = "HORIZON"
        if reason:
            state["positions"].remove(p)
            _close(state, p, exit_px=exit_px, exit_ms=now_ms, reason=reason)
            closed += 1

    # 3) buka dari sinyal baru
    opened = open_new(state, now_ms=now_ms, prices=prices,
                      fp5m_results=fp5m_results, lq_results=lq_results,
                      lq_id=lq_id, short_results=short_results,
                      short_id=short_id, fp5m_market=fp5m_market,
                      hold_minutes=hold_minutes)
    state["updatedAt"] = now_ms
    return {"filled": filled, "closed": closed,
            "cancelled": cancelled, "opened": opened}


def snapshot(state: dict) -> dict:
    trades = [h for h in state["history"] if h["reason"] != "LIMIT-BATAL"]
    wins = sum(1 for h in trades if h["pnl"] > 0)
    stats = {
        "open": len(state["positions"]),
        "pending": len(state["orders"]),
        "closed": len(trades),
        "wins": wins,
        "losses": len(trades) - wins,
        "winRate": round(wins / len(trades), 4) if trades else None,
        "totalPnl": round(sum(h["pnl"] for h in state["history"]), 6),
        "feePaid": round(state.get("feePaid", 0.0), 6),
        "returnPct": round((state["equity"] - state["initial"])
                           / state["initial"] * 100, 4),
        "bySource": {
            "fp5m": sum(1 for h in trades if h["source"] == "fp5m"),
            "lq": sum(1 for h in trades if h["source"] == "lq"),
            "short": sum(1 for h in trades if h["source"] == "short"),
        },
    }
    return {
        "ok": True, "initial": state["initial"], "equity": state["equity"],
        "auto": state.get("auto", True), "stats": stats,
        "positions": list(state["positions"]),
        "orders": list(state["orders"]),
        "history": list(reversed(state["history"][-100:])),
        "updatedAt": state.get("updatedAt"),
    }


def selftest() -> None:
    now = 1_700_000_000_000

    # ── 1. LQ market → TP kena (SHORT: entry 100, TP 98.5, harga 98.4) ──
    st = new_state()
    assert st["equity"] == 1100.0 and st["auto"] is True
    lq = [{"symbol": "AAAUSDT", "verdict": "SIAP SHORT", "price": 100.0,
           "tp_pct": 1.5, "sl_pct": 1.0, "t_hours": 8.0}]
    px = {"futures:AAAUSDT": 100.0}
    r = tick(st, now_ms=now, prices=px, fp5m_results=[],
             lq_results=lq, lq_id=111)
    assert r["opened"] == 1 and len(st["positions"]) == 1, r
    p = st["positions"][0]
    assert p["notional"] == 10.0 and p["entry"] == 100.0
    assert abs(p["tp"] - 98.5) < 1e-9 and abs(p["sl"] - 101.0) < 1e-9
    # harga turun ke 98.4 → TP (SHORT: entry/exit−1)
    px["futures:AAAUSDT"] = 98.4
    r = tick(st, now_ms=now + 60_000, prices=px, fp5m_results=[],
             lq_results=lq, lq_id=111)
    assert r["closed"] == 1 and not st["positions"], r
    h = st["history"][-1]
    # close di level TP 98.5; SHORT ret = (entry−exit)/entry
    exp = 10.0 * (100.0 - 98.5) / 100.0 - 10.0 * FEE_RT
    assert h["reason"] == "TP" and h["exit"] == 98.5
    assert abs(h["pnl"] - exp) < 1e-9, h
    assert abs(st["equity"] - (1100.0 + exp)) < 1e-9
    # cooldown: sinyal sama dalam 30 mnt → tidak dibuka lagi
    r = tick(st, now_ms=now + 120_000, prices=px, fp5m_results=[],
             lq_results=lq, lq_id=111)
    assert r["opened"] == 0 and not st["positions"], r

    # ── 2. fp5m: fill → TP adaptif · tekanan · momentum · fallback TIME ──
    st2 = new_state()
    fp = [{"symbol": "BBBUSDT", "side": "LONG", "vwap": 50.0,
           "tp": 51.0, "sl": 49.0, "atr": 0.5,
           "deadline_ms": now + LIMIT_WINDOW_MS}]
    px2 = {"futures:BBBUSDT": 50.5}
    r = tick(st2, now_ms=now, prices=px2, fp5m_results=fp,
             lq_results=[], lq_id=0)
    assert r["opened"] == 1 and len(st2["orders"]) == 1, r  # belum kena (50.5>50)
    px2["futures:BBBUSDT"] = 49.9
    r = tick(st2, now_ms=now + 60_000, prices=px2, fp5m_results=fp,
             lq_results=[], lq_id=0)
    assert r["filled"] == 1 and len(st2["positions"]) == 1, r
    pos = st2["positions"][0]
    assert pos["entry"] == 50.0 and pos["tp"] == 51.0 and pos["sl"] == 49.0
    assert pos["notional"] == 10.0
    assert pos["exitMs"] == now + 60_000 + exits.MOMENTUM_MIN_MS
    # TP: harga 51.5 → close di level TP 51.0 (bukan harga pemicu)
    px2["futures:BBBUSDT"] = 51.5
    r = tick(st2, now_ms=now + 120_000, prices=px2, fp5m_results=fp,
             lq_results=[], lq_id=0)
    assert r["closed"] == 1, r
    h2 = st2["history"][-1]
    exp2 = 10.0 * (51.0 / 50.0 - 1.0) - 10.0 * FEE_RT
    assert h2["reason"] == "TP" and h2["exit"] == 51.0
    assert abs(h2["pnl"] - exp2) < 1e-9, h2
    assert abs(st2["equity"] - (1100.0 + exp2)) < 1e-9

    # tekanan: di bawah pita VWAP−0.3·ATR selama ≥5 menit → PRESSURE
    st2p = new_state()
    fpP = [{"symbol": "TTTUSDT", "side": "LONG", "vwap": 50.0,
            "tp": 51.0, "sl": 49.0, "atr": 0.5,
            "deadline_ms": now + LIMIT_WINDOW_MS}]
    tick(st2p, now_ms=now, prices={"futures:TTTUSDT": 49.8},
         fp5m_results=fpP, lq_results=[], lq_id=0)
    r = tick(st2p, now_ms=now + 60_000, prices={"futures:TTTUSDT": 49.8},
             fp5m_results=fpP, lq_results=[], lq_id=0)
    assert r["filled"] == 1, r  # fill 49.8; pita = 50−0.15 = 49.85 → tekanan mulai
    assert st2p["positions"][0]["pressFrom"] == now + 60_000
    r = tick(st2p, now_ms=now + 60_000 + 300_001,
             prices={"futures:TTTUSDT": 49.8},
             fp5m_results=fpP, lq_results=[], lq_id=0)
    assert r["closed"] == 1, r
    h2p = st2p["history"][-1]
    assert h2p["reason"] == "PRESSURE" and h2p["exit"] == 49.8

    # momentum mati: ≥20 menit tanpa geser ≥0.5·ATR → MOMENTUM
    st2m = new_state()
    fpM = [{"symbol": "UUUUSDT", "side": "LONG", "vwap": 50.0,
            "tp": 51.0, "sl": 49.0, "atr": 0.5,
            "deadline_ms": now + LIMIT_WINDOW_MS}]
    tick(st2m, now_ms=now, prices={"futures:UUUUSDT": 50.0},
         fp5m_results=fpM, lq_results=[], lq_id=0)
    r = tick(st2m, now_ms=now + 60_000, prices={"futures:UUUUSDT": 50.0},
             fp5m_results=fpM, lq_results=[], lq_id=0)
    assert r["filled"] == 1, r
    r = tick(st2m, now_ms=now + 60_000 + exits.MOMENTUM_MIN_MS + 1,
             prices={"futures:UUUUSDT": 50.0},
             fp5m_results=fpM, lq_results=[], lq_id=0)
    assert r["closed"] == 1, r
    assert st2m["history"][-1]["reason"] == "MOMENTUM"

    # fallback: sinyal TANPA level → TIME lama tetap jalan
    st2t = new_state()
    fpT = [{"symbol": "VVVUSDT", "side": "LONG", "vwap": 50.0,
            "deadline_ms": now + LIMIT_WINDOW_MS}]
    tick(st2t, now_ms=now, prices={"futures:VVVUSDT": 49.9},
         fp5m_results=fpT, lq_results=[], lq_id=0)
    r = tick(st2t, now_ms=now + 60_000, prices={"futures:VVVUSDT": 49.9},
             fp5m_results=fpT, lq_results=[], lq_id=0)
    assert r["filled"] == 1, r
    r = tick(st2t, now_ms=now + 60_000 + 5 * 60_000 + 1,
             prices={"futures:VVVUSDT": 50.0},
             fp5m_results=fpT, lq_results=[], lq_id=0)
    assert r["closed"] == 1 and st2t["history"][-1]["reason"] == "TIME"

    # ── 3. limit hangus → LIMIT-BATAL ──
    st3 = new_state()
    fp3 = [{"symbol": "CCCUSDT", "side": "SHORT", "vwap": 10.0,
            "deadline_ms": now + 1000}]
    tick(st3, now_ms=now, prices={"futures:CCCUSDT": 9.0}, fp5m_results=fp3,
         lq_results=[], lq_id=0)
    assert len(st3["orders"]) == 1
    r = tick(st3, now_ms=now + LIMIT_WINDOW_MS + 1000,
             prices={"futures:CCCUSDT": 9.0},
             fp5m_results=fp3, lq_results=[], lq_id=0)
    assert r["cancelled"] == 1 and not st3["orders"]
    assert st3["history"][-1]["reason"] == "LIMIT-BATAL"
    assert st3["history"][-1]["pnl"] == 0.0

    # ── 4. tanpa batas posisi + auto OFF + reset ──
    st4 = new_state()
    many = [{"symbol": f"K{i}USDT", "verdict": "SIAP SHORT", "price": 10.0,
             "tp_pct": 1.5, "sl_pct": 1.0, "t_hours": 8.0} for i in range(6)]
    px4 = {f"futures:K{i}USDT": 10.0 for i in range(6)}
    tick(st4, now_ms=now, prices=px4, fp5m_results=[], lq_results=many,
         lq_id=9)
    assert len(st4["positions"]) == len(many), len(st4["positions"])
    st4["auto"] = False
    r = tick(st4, now_ms=now + 1000, prices=px4, fp5m_results=[],
             lq_results=many, lq_id=10)
    assert r["opened"] == 0
    st5 = new_state()
    assert st5["equity"] == INITIAL and st5["positions"] == []

    # ── 5. snapshot stats ──
    snap = snapshot(st2)
    assert snap["stats"]["closed"] == 1 and snap["stats"]["winRate"] == 1.0
    assert snap["stats"]["returnPct"] > 0  # TP 51 > fee

    # ── 6. Short LQ: SIAP SHORT → posisi swing $10 · TP · horizon ──
    st6 = new_state()
    sh = [{"symbol": "SHRTUSDT", "verdict": "SIAP SHORT", "price": 200.0,
           "tpPrice": 190.0, "slPrice": 206.0, "tpPct": 5.0, "slPct": 3.0,
           "days": 7.0}]
    px6 = {"futures:SHRTUSDT": 200.0}
    r = tick(st6, now_ms=now, prices=px6, fp5m_results=[], lq_results=[],
             lq_id=0, short_results=sh, short_id=555)
    assert r["opened"] == 1 and len(st6["positions"]) == 1, r
    p6 = st6["positions"][0]
    assert p6["source"] == "short" and p6["notional"] == 10.0
    assert p6["tp"] == 190.0 and p6["sl"] == 206.0
    assert p6["exitMs"] == now + 7 * 86_400_000
    # seen: sinyal sama (short_id sama) tak dibuka dobel
    r = tick(st6, now_ms=now + 60_000, prices=px6, fp5m_results=[],
             lq_results=[], lq_id=0, short_results=sh, short_id=555)
    assert r["opened"] == 0, r
    # harga turun ke 189 → TP (SHORT: entry > exit)
    px6["futures:SHRTUSDT"] = 189.0
    r = tick(st6, now_ms=now + 120_000, prices=px6, fp5m_results=[],
             lq_results=[], lq_id=0, short_results=sh, short_id=555)
    assert r["closed"] == 1, r
    h6 = st6["history"][-1]
    exp6 = 10.0 * (200.0 - 190.0) / 200.0 - 10.0 * FEE_RT
    assert h6["reason"] == "TP" and h6["source"] == "short", h6
    assert abs(h6["pnl"] - exp6) < 1e-9, h6
    print("paper selftest OK")
    print(f"  LQ TP → equity {st['equity']:.4f} · fp5m TP → {st2['equity']:.4f} · "
          f"tekanan ✓ momentum ✓ TIME-fallback ✓ · $10/trade · tanpa batas · short ✓")


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="DEMO DESK (kertas, $1.100)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args(argv)
    if a.selftest:
        selftest()
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
