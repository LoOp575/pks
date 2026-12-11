"""fp5m.py — CLI tool trade CRYPTO fixed 5 menit (LONG/SHORT), acuan candle 1D.

Rumus: Fokker–Planck dari https://github.com/LoOp575/cyt (lihat fp_core.py),
dijalankan dari candle HARIAN → regime/drift/σ/tail-risk. Entry 5 menit
ditentukan trigger dari candle 5M, hanya keluar bila sejajar dengan acuan 1D
(lihat sig5m.py). Fixed exit: tepat +5 menit setelah entry.

Cara pakai:
  python3 fp5m.py signal  BTCUSDT              # sinyal live (butuh internet)
  python3 fp5m.py signal  BTCUSDT --market futures --fee 0.0002
  python3 fp5m.py backtest BTCUSDT --days 14    # walk-forward, no lookahead
  python3 fp5m.py backtest BTCUSDT --entry chase # mode lama (kejar spike) buat A/B
  python3 fp5m.py backtest BTCUSDT --hold 30   # hold fixed 30 menit (break-even turun)
  python3 fp5m.py backtest --synthetic --days 7 # uji pipeline tanpa internet
  python3 fp5m.py selftest                     # unit test offline semua layer

Mode entry (flag --entry):
  pullback (default) — setup TUNGGU harga retest VWAP-20 dulu (maks 30 menit);
    batal kalau close tembus VWAP ± 1 ATR (breakdown) atau tak kena waktunya.
    Alasan: uji chase asli 4/4 run gross minus — entry kejar spike beli di top.
  chase   — mode lama: langsung open bar berikutnya setelah setup.

Lapisan: fp_core.py (rumus FP cyt) → sig5m.py (trigger 5m + gerbang) →
fp5m.py (CLI: signal / backtest / selftest).

Catatan jujur (sengaja ditampilkan di setiap laporan):
  - Rescale 1D→5m: σ_5m = σ_d·√(5/1440), μ_5m = μ_d·(5/1440). Drift harian
    menyumbang edge ±0.005σ di horizon 5 menit → P_dir_5m ≈ 50%. Karena itu
    rumus 1D dipakai sebagai FILTER ARAH/KUALITAS, bukan pemicu entry.
  - Biaya round-trip = 2·(FEE+SLIP). Untuk fixed 5m tanpa TP/SL, rata-rata
    |gerak| per trade ≈ 0.8σ_5m. Bila 0.8σ_5m < biaya, simbol itu MUSTAHIL
    untung dengan biaya tersebut (break-even win rate > 100%).
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from typing import Any, Optional

import data as market_data
import sig5m as sg
from fp_core import MIN_CANDLES, analyze_daily

DAY_MS = 86_400_000
BAR_MS = 300_000


def _apply_options(args: argparse.Namespace) -> None:
    if args.fee is not None:
        sg.FEE = args.fee
    if args.slip is not None:
        sg.SLIP = args.slip
    sg.ROUND_TRIP_COST = 2.0 * (sg.FEE + sg.SLIP)
    sg.ENTRY_MODE = args.entry
    sg.HOLD_MINUTES = args.hold


# ---------------------------------------------------------------------------#
# signal — sinyal live
# ---------------------------------------------------------------------------#

def _valid_hold(args: argparse.Namespace) -> bool:
    if args.hold < 5 or args.hold % 5 != 0:
        print("--hold harus >= 5 dan kelipatan 5 (menit)", file=sys.stderr)
        return False
    return True


def cmd_signal(args: argparse.Namespace) -> int:
    if not _valid_hold(args):
        return 2
    _apply_options(args)
    now = int(time.time() * 1000)
    try:
        daily = market_data.fetch_klines(
            args.symbol, "1d", limit=150, use_cache=args.cache, market=args.market
        )
        bars5 = market_data.fetch_klines(
            args.symbol, "5m", limit=1000, use_cache=args.cache, market=args.market
        )
    except (RuntimeError, ValueError) as e:
        print(f"data gagal: {e}", file=sys.stderr)
        return 2

    bias = analyze_daily(daily)
    if bias is None:
        print(
            f"riwayat {args.symbol} kurang: {len(daily)} candle harian "
            f"(butuh ≥{MIN_CANDLES})",
            file=sys.stderr,
        )
        return 2
    if len(bars5) < sg.MIN_BARS_5M:
        print(f"candle 5m kurang: {len(bars5)} (butuh ≥{sg.MIN_BARS_5M})", file=sys.stderr)
        return 2

    sig = sg.compute_signal(bias, bars5, now_ms=now)
    print(sg.format_report(sig, args.symbol))
    print(f" data: {len(daily)} candle 1D · {len(bars5)} candle 5M "
          f"({'cache' if args.cache else 'live'})")
    return 0


# ---------------------------------------------------------------------------#
# backtest — walk-forward tanpa lookahead
# ---------------------------------------------------------------------------#

def _day_groups(bars5: list[dict[str, Any]]) -> dict[int, list[int]]:
    """UTC-day → indeks bar 5m pada hari itu."""
    groups: dict[int, list[int]] = {}
    for i, c in enumerate(bars5):
        groups.setdefault(c["openTime"] // DAY_MS, []).append(i)
    return groups


def _find_pullback(
    bars5: list[dict[str, Any]], i: int, side: str, cancel_level: float
) -> tuple[Optional[int], str]:
    """Cari bar entry untuk mode pullback setelah setup di bar i.

    Scan bar i+1 .. i+PULLBACK_MAX_BARS (tanpa lookahead ke data yang belum ada):
      - close menembus cancel_level (VWAP ± 1 ATR saat setup = breakdown) → "invalid"
      - LONG: close ≤ VWAP-20 saat itu (retest) → entry bar berikutnya (open[j+1])
      - SHORT: close ≥ VWAP-20 saat itu → entry bar berikutnya
      - tak kena dalam jendela → "expired"
    Mengembalikan (indeks bar entry, status).
    """
    max_j = min(i + sg.PULLBACK_MAX_BARS, len(bars5) - 2)
    for j in range(i + 1, max_j + 1):
        c = bars5[j]["close"]
        if side == "LONG":
            if c < cancel_level:
                return None, "invalid"
            if c <= sg.vwap20_at(bars5, j):
                return j + 1, "ok"
        else:
            if c > cancel_level:
                return None, "invalid"
            if c >= sg.vwap20_at(bars5, j):
                return j + 1, "ok"
    return None, "expired"


def run_backtest(
    daily: list[dict[str, Any]],
    bars5: list[dict[str, Any]],
    *,
    symbol: str = "SYNTH",
    side_filter: str = "both",
    hold_bars: int = 1,
) -> dict[str, Any]:
    """Walk-forward: bias 1D dihitung sekali per hari dari candle TERTUTUP saja;
    trigger dari bar tertutup; entry di open bar berikutnya; exit = close bar itu
    (fixed hold, default 5 menit). Tidak ada lookahead."""
    if len(daily) < MIN_CANDLES or len(bars5) < sg.MIN_BARS_5M + 2:
        return {"ok": False, "reason": "data kurang untuk backtest"}

    groups = _day_groups(bars5)
    trades: list[dict[str, Any]] = []
    baseline: list[float] = []
    bias_cache: dict[int, Any] = {}
    days_used = 0
    expired = 0
    invalidated = 0

    for day in sorted(groups):
        day_start = day * DAY_MS
        rows_daily = [c for c in daily if c["closeTime"] < day_start]
        if len(rows_daily) < MIN_CANDLES:
            continue
        bias = analyze_daily(rows_daily)
        if bias is None:
            continue
        bias_cache[day] = bias
        days_used += 1

        for i in groups[day]:
            if i + 1 >= len(bars5):
                continue
            window = bars5[max(0, i - 120) : i + 1]
            if len(window) < sg.MIN_BARS_5M:
                continue

            # baseline: selalu LONG di bar yang sama (kontrol), hold sama
            b_exit = i + hold_bars
            if b_exit < len(bars5):
                e, x = bars5[i + 1]["open"], bars5[b_exit]["close"]
                if e > 0:
                    baseline.append((x - e) / e)

            sig = sg.compute_signal(bias, window, now_ms=bars5[i]["closeTime"])
            if sig.side == "FLAT":
                continue
            if side_filter != "both" and sig.side.lower() != side_filter:
                continue  # uji satu sisi (mis. --side short)

            # --- pemilihan bar entry sesuai mode ---
            if sg.ENTRY_MODE == "chase":
                trade_bar = i + 1  # mode lama: langsung open bar berikutnya
            else:
                trade_bar, status = _find_pullback(bars5, i, sig.side, sig.cancel_level)
                if status == "invalid":
                    invalidated += 1
                    continue
                if status == "expired":
                    expired += 1
                    continue

            exit_bar = trade_bar + hold_bars - 1
            if exit_bar >= len(bars5):
                continue  # data habis sebelum hold selesai
            e, x = bars5[trade_bar]["open"], bars5[exit_bar]["close"]
            if e <= 0:
                continue
            gross = (x - e) / e if sig.side == "LONG" else (e - x) / e
            trades.append(
                {
                    "side": sig.side,
                    "day": day,
                    "gross": gross,
                    "net": gross - sg.ROUND_TRIP_COST,
                    "p_final": sig.p_final,
                }
            )

    out = _summarize(trades, baseline, days_used, len(bars5), symbol)
    out["expired"] = expired
    out["invalidated"] = invalidated
    out["pullback_mode"] = sg.ENTRY_MODE == "pullback"
    out["side_filter"] = side_filter
    out["hold_minutes"] = hold_bars * 5
    return out


def _summarize(
    trades: list[dict[str, Any]],
    baseline: list[float],
    days: int,
    n_bars: int,
    symbol: str,
) -> dict[str, Any]:
    out: dict[str, Any] = {"ok": True, "symbol": symbol, "days": days, "bars": n_bars}
    out["cost_pct"] = sg.ROUND_TRIP_COST * 100.0
    if not trades:
        out["n"] = 0
        out["baseline_n"] = len(baseline)
        if baseline:
            bnet = [g - sg.ROUND_TRIP_COST for g in baseline]
            out["baseline_net_total_pct"] = sum(bnet) * 100.0
            out["baseline_hit"] = sum(1 for g in baseline if g > 0) / len(baseline)
        return out

    n = len(trades)
    longs = [t for t in trades if t["side"] == "LONG"]
    shorts = [t for t in trades if t["side"] == "SHORT"]
    grosses = [t["gross"] for t in trades]
    nets = [t["net"] for t in trades]

    def _hit(ts: list[dict[str, Any]]) -> Optional[float]:
        return (sum(1 for t in ts if t["gross"] > 0) / len(ts)) if ts else None

    wins = sum(v for v in nets if v > 0)
    losses = -sum(v for v in nets if v < 0)

    out.update(
        {
            "n": n,
            "long_n": len(longs),
            "short_n": len(shorts),
            "hit": sum(1 for g in grosses if g > 0) / n,
            "long_hit": _hit(longs),
            "short_hit": _hit(shorts),
            "gross_avg_pct": sum(grosses) / n * 100.0,
            "net_avg_pct": sum(nets) / n * 100.0,
            "gross_total_pct": sum(grosses) * 100.0,
            "net_total_pct": sum(nets) * 100.0,
            "pf": (wins / losses) if losses > 0 else float("inf"),
            "best_pct": max(nets) * 100.0,
            "worst_pct": min(nets) * 100.0,
            "trade_share": n / max(n_bars, 1),
        }
    )
    if longs:
        out["long_gross_avg_pct"] = sum(t["gross"] for t in longs) / len(longs) * 100.0
        out["long_net_avg_pct"] = sum(t["net"] for t in longs) / len(longs) * 100.0
    if shorts:
        out["short_gross_avg_pct"] = sum(t["gross"] for t in shorts) / len(shorts) * 100.0
        out["short_net_avg_pct"] = sum(t["net"] for t in shorts) / len(shorts) * 100.0
    if baseline:
        bnet = [g - sg.ROUND_TRIP_COST for g in baseline]
        out["baseline_n"] = len(baseline)
        out["baseline_hit"] = sum(1 for g in baseline if g > 0) / len(baseline)
        out["baseline_net_avg_pct"] = sum(bnet) / len(bnet) * 100.0
        out["baseline_net_total_pct"] = sum(bnet) * 100.0
    return out


def format_backtest(r: dict[str, Any], *, market: str) -> str:
    L = ["=" * 64]
    side_s = "" if r.get("side_filter", "both") == "both" else \
        f" · side {r['side_filter'].upper()}"
    L.append(f" BACKTEST FP5M · {r.get('symbol', '?')} · fixed {r.get('hold_minutes', 5)} MENIT · {market}{side_s}")
    L.append("=" * 64)
    if not r.get("ok"):
        L.append(f" gagal: {r.get('reason')}")
        return "\n".join(L)
    L.append(f" Periode : {r['days']} hari · {r['bars']} bar 5m")
    L.append(f" Biaya   : {r['cost_pct']:.3f}% round-trip (2×[{sg.FEE:g} + {sg.SLIP:g}])")
    extra = ""
    if r.get("pullback_mode"):
        extra = (f" · kedaluwarsa {r.get('expired', 0)} "
                 f"· batal struktur {r.get('invalidated', 0)}")
    if r["n"] == 0:
        L.append(f" Sinyal  : 0 trade lolos gerbang — tidak ada setup terkonfirmasi{extra}.")
        if r.get("baseline_n"):
            L.append(f" Baseline always-LONG: win {r['baseline_hit'] * 100:.1f}% · "
                     f"net total {r['baseline_net_total_pct']:+.1f}%")
        L.append("-" * 64)
        if extra and (r.get("expired", 0) + r.get("invalidated", 0)) > 0:
            L.append(" VERDICT : ada setup tapi tak ada pullback valid — "
                     "tidak trade = keputusan benar.")
        else:
            L.append(" VERDICT : periode ini tidak menghasilkan setup; tidak trade = benar.")
        L.append("=" * 64)
        return "\n".join(L)

    L.append(f" Sinyal  : {r['n']} trade (LONG {r['long_n']} · SHORT {r['short_n']}) "
             f"— {r['trade_share'] * 100:.1f}% dari bar{extra}")
    sh = f" · short {r['short_hit'] * 100:.1f}%" if r["short_hit"] is not None else ""
    lh = f"long {r['long_hit'] * 100:.1f}%" if r["long_hit"] is not None else ""
    L.append(f" Win rate: {r['hit'] * 100:.1f}% gross ({lh}{sh})")
    L.append(f" Rata2   : gross {r['gross_avg_pct']:+.4f}% · net {r['net_avg_pct']:+.4f}% per trade")
    sides = []
    if r.get("long_n"):
        sides.append(f"LONG gross {r.get('long_gross_avg_pct', 0):+.4f}% / "
                     f"net {r.get('long_net_avg_pct', 0):+.4f}%")
    if r.get("short_n"):
        sides.append(f"SHORT gross {r.get('short_gross_avg_pct', 0):+.4f}% / "
                     f"net {r.get('short_net_avg_pct', 0):+.4f}%")
    if sides:
        L.append(f" Per sisi : {' · '.join(sides)}")
    pf = "∞" if r["pf"] == float("inf") else f"{r['pf']:.2f}"
    L.append(f" Total   : gross {r['gross_total_pct']:+.2f}% · net {r['net_total_pct']:+.2f}% "
             f"(additive) · PF(net) {pf}")
    L.append(f" Ekstrem : terbaik {r['best_pct']:+.3f}% · terburuk {r['worst_pct']:+.3f}%")
    if r.get("baseline_n"):
        L.append(f" Baseline always-LONG: win {r['baseline_hit'] * 100:.1f}% · "
                 f"net/trade {r['baseline_net_avg_pct']:+.3f}% · "
                 f"net total {r['baseline_net_total_pct']:+.1f}%")
    L.append("-" * 64)
    if r["net_total_pct"] > 0:
        verdict = ("MASUK AKAL di periode ini — net positif setelah biaya. "
                   "Tetap cek konsistensi antar-simbol/periode sebelum percaya.")
    elif r["gross_total_pct"] > 0:
        if sg.FEE <= 0.0002:
            verdict = ("EDGE TIPIS dan biaya sudah maker — net masih minus. "
                       "Perlu gerbang lebih tajam, perkuat sisi yang menang, "
                       "atau simbol dengan gerakan lebih besar.")
        else:
            verdict = ("EDGE ADA secara arah (gross +) tapi habis biaya taker — "
                       "coba maker/limit entry (--fee 0.0002 --slip 0.0001), "
                       "fee lebih rendah, atau naikkan syarat gerbang.")
    else:
        verdict = ("TIDAK MASUK AKAL di periode ini — arah sinyalnya kalah dari pasar. "
                   "Jangan dipakai apa adanya; naikkan gerbang / ganti trigger.")
    L.append(f" VERDICT : {verdict}")
    L.append("=" * 64)
    return "\n".join(L)


def _synthetic_universe(days: int, seed: int = 7,
                        phase0: int = 0) -> tuple[list[dict], list[dict]]:
    """Candle 1D + 5M sintetis sejalan (trend naik + burst volume) untuk uji offline.
    phase0 = geser fase burst per simbol (demo dashboard biar ada koin yang
    RVOL-nya spike di ujung data — default 0 = perilaku lama, selftest aman)."""
    import random

    from fp_core import _synthetic_daily

    daily = _synthetic_daily(150, drift=0.006, seed=seed)
    rng = random.Random(seed + 1)
    start_day = daily[-days]["openTime"] if days < len(daily) else daily[0]["openTime"]
    end_ms = daily[-1]["closeTime"] + 1

    bars5: list[dict[str, Any]] = []
    price = 100.0
    t = start_day
    k = 0
    while t < end_ms:
        z = rng.gauss(0.0, 1.0)
        phase = (k + phase0) % 40
        if phase == 0:
            r = 0.0003 + 0.0006 * z + 0.0018   # spike searah → RVOL + skew positif
        elif phase in (3, 4, 5):
            r = -0.00055 + 0.0006 * z          # retracement balik ke value (pullback)
        else:
            r = 0.0003 + 0.0006 * z
        vol_mult = 3.0 if phase in (0, 1, 2) else 1.0  # burst RVOL
        v = 800.0 * vol_mult * (1 + 0.2 * abs(z))
        o = price
        c = price * math.exp(r)
        hi = max(o, c) * (1 + 0.0005 * abs(z))
        lo = min(o, c) * (1 - 0.0005 * abs(z))
        share = min(0.95, max(0.05, 0.56 + 0.03 * z))  # taker-buy bullish
        bars5.append(
            {
                "openTime": t,
                "closeTime": t + BAR_MS - 1,
                "open": o, "high": hi, "low": lo, "close": c,
                "volume": v, "quoteVolume": v * c, "trades": 120,
                "takerBuyBase": v * share,
            }
        )
        price = c
        t += BAR_MS
        k += 1
    return daily, bars5


def cmd_backtest(args: argparse.Namespace) -> int:
    if not _valid_hold(args):
        return 2
    _apply_options(args)
    now = int(time.time() * 1000)
    start = now - args.days * DAY_MS

    try:
        if args.synthetic:
            daily, bars5 = _synthetic_universe(args.days)
            print(f"[synthetic] {len(daily)} candle 1D · {len(bars5)} bar 5M")
        else:
            daily = market_data.fetch_klines(
                args.symbol, "1d", limit=150, use_cache=False, market=args.market
            )
            print(f"[fetch] 1D: {len(daily)} candle …")
            bars5 = market_data.fetch_klines_range(
                args.symbol, "5m", start, now, market=args.market
            )
            print(f"[fetch] 5M: {len(bars5)} bar …")
    except (RuntimeError, ValueError) as e:
        print(f"data gagal: {e}", file=sys.stderr)
        return 2

    r = run_backtest(daily, bars5, symbol=args.symbol, side_filter=args.side,
                      hold_bars=sg.HOLD_MINUTES // 5)
    print(format_backtest(r, market=args.market))

    # Break-even win rate berdasar σ_5m empiris dari bar yang dipakai
    if r.get("ok") and len(bars5) > 10:
        rets = [
            math.log(bars5[i]["close"] / bars5[i - 1]["close"])
            for i in range(1, len(bars5))
        ]
        m = sum(rets) / len(rets)
        var = sum((x - m) ** 2 for x in rets) / max(len(rets) - 1, 1)
        sig5 = math.sqrt(var)
        hold_bars = sg.HOLD_MINUTES // 5
        sig_hold = sig5 * math.sqrt(hold_bars)
        be = 0.5 + sg.ROUND_TRIP_COST / (2.0 * sg.K_ABS_MOVE * max(sig_hold, 1e-12))
        avg_move = sg.K_ABS_MOVE * sig_hold * 100.0
        print(f" Ekonomi : σ_{sg.HOLD_MINUTES}m {sig_hold * 100:.3f}% → "
              f"rata-rata |gerak|/trade {avg_move:.3f}% vs biaya {sg.ROUND_TRIP_COST * 100:.3f}%")
        if be > 1.0:
            print(f"           ⚠ break-even {be * 100:.1f}% > 100% — dengan biaya ini, "
                  f"hold {sg.HOLD_MINUTES}m pada simbol ini mustahil untung "
                  "bahkan dengan arah sempurna.")
        else:
            print(f"           break-even win rate {be * 100:.1f}% (perlu win rate di atas ini)")
    return 0


# ---------------------------------------------------------------------------#
# selftest — semua layer offline
# ---------------------------------------------------------------------------#

def cmd_selftest(_args: argparse.Namespace) -> int:
    print("--- fp_core ---")
    from fp_core import selftest as st1

    st1()
    print("--- sig5m ---")
    from sig5m import selftest as st2

    st2()
    print("--- backtest (synthetic, mode pullback) ---")
    daily, bars5 = _synthetic_universe(7)
    r = run_backtest(daily, bars5, symbol="SYNTH")
    assert r["ok"], r
    assert r.get("n", 0) > 0, f"backtest pullback tidak menghasilkan trade: {r}"
    assert 0.0 < r["hit"] <= 1.0
    assert r.get("pullback_mode") is True
    print(format_backtest(r, market="synthetic"))

    print("--- backtest (synthetic, mode chase) ---")
    sg.ENTRY_MODE = "chase"
    r2 = run_backtest(daily, bars5, symbol="SYNTH")
    sg.ENTRY_MODE = "pullback"
    assert r2["ok"] and r2.get("n", 0) > 0, f"mode chase rusak: {r2}"
    assert r2.get("pullback_mode") is False
    print(f"chase mode OK: {r2['n']} trade, win {r2['hit'] * 100:.1f}% gross")

    # --side: sintetis cuma long → short-only harus 0 trade, long-only jalan
    r3 = run_backtest(daily, bars5, symbol="SYNTH", side_filter="short")
    r4 = run_backtest(daily, bars5, symbol="SYNTH", side_filter="long")
    assert r3["ok"] and r3["n"] == 0, f"side short harus 0 di sintetis: {r3.get('n')}"
    assert r4["ok"] and r4["n"] > 0, "side long harus jalan di sintetis"
    assert r4.get("side_filter") == "long"
    print(f"side filter OK: short={r3['n']} trade · long={r4['n']} trade")

    # --hold: exit digeser ke bar trade_bar+hold_bars-1, field ikut terisi
    r5 = run_backtest(daily, bars5, symbol="SYNTH", hold_bars=6)
    assert r5["ok"] and r5.get("hold_minutes") == 30, r5
    assert r5.get("n", 0) > 0, f"hold 30m tidak menghasilkan trade: {r5}"
    print(f"hold 30m OK: {r5['n']} trade, win {r5['hit'] * 100:.1f}% gross")

    print("fp5m selftest OK — semua layer lolos")
    return 0


# ---------------------------------------------------------------------------#
# main
# ---------------------------------------------------------------------------#

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="fp5m",
        description="Tool trade crypto (LONG/SHORT), hold fixed (default 5 menit), acuan candle 1D "
                    "(Fokker–Planck cyt).",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def _common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("symbol", nargs="?", default="BTCUSDT", help="mis. BTCUSDT")
        sp.add_argument("--market", choices=["spot", "futures"], default="spot")
        sp.add_argument("--fee", type=float, default=None, help="override config.FEE (satu sisi)")
        sp.add_argument("--slip", type=float, default=None, help="override config.SLIP (satu sisi)")
        sp.add_argument(
            "--entry", choices=["pullback", "chase"], default="pullback",
            help="mode entry: pullback (default, tunggu retest VWAP) | chase (mode lama)",
        )
        sp.add_argument(
            "--hold", type=int, default=5,
            help="durasi hold fixed dalam menit, kelipatan 5 (default 5)",
        )

    ps = sub.add_parser("signal", help="sinyal live sekarang (fixed 5 menit)")
    _common(ps)
    ps.add_argument("--cache", action="store_true", help="pakai cache, tanpa fetch baru")
    ps.set_defaults(fn=cmd_signal)

    pb = sub.add_parser("backtest", help="backtest walk-forward tanpa lookahead")
    _common(pb)
    pb.add_argument("--days", type=int, default=14, help="hari data 5m (default 14)")
    pb.add_argument("--synthetic", action="store_true", help="data sintetis, tanpa internet")
    pb.add_argument("--side", choices=["both", "long", "short"], default="both",
                    help="batasi sisi trade — uji short-only / long-only")
    pb.set_defaults(fn=cmd_backtest)

    pt = sub.add_parser("selftest", help="uji offline semua layer")
    pt.set_defaults(fn=cmd_selftest)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
