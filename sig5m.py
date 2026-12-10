"""sig5m.py — penggabung acuan 1 hari (fp_core) + trigger 5 menit → LONG/SHORT/FLAT.

Prinsip (ini yang bikin konsep "acuan 1D untuk trade 5m" MASUK AKAL):

  1. Rumus cyt (Fokker–Planck) dijalankan dari candle 1D → REGIME, drift μ,
     difusi σ, tail-risk, konsistensi arah. Ini FILTER ARAH & KUALITAS —
     bukan sinyal entry 5m (buktinya: edge_5m ≈ ±0.005σ, P_dir_5m ≈ 0.50).
  2. Entry 5m ditentukan TRIGGER dari candle 5M (momentum, skew, RVOL,
     taker-buy imbalance, posisi terhadap VWAP-20).
  3. Sinyal final hanya keluar bila arah 1D dan trigger 5m SEJAJAR
     (konsensus ALPHA-blend) dan lolos semua gate di config.py.

Fixed 5 menit: masuk di open bar 5m berikutnya, WAJIB tutup di close bar
itu juga (tepat +5 menit). Tidak ada TP/SL bergantung disiplin — durasi
dipatok.

Peta konstanta config.py → sini:
  WINDOW_1D        jendela estimasi harian (fp_core)
  ATR_PERIOD       ATR(14) 5m untuk konteks ukuran getaran
  VWAP_PERIOD      VWAP 5m → gerbang: harga harus di sisi yang benar
  ALPHA            0.5 → P_final = ALPHA·P_dir_1d + (1−ALPHA)·P_trigger
  MIN_PUP          0.55 → gerbang probabilitas kombinasi
  MIN_SKEW         0.2 → skew 5m searah minimal
  MIN_VOL_RATIO    1.5 → RVOL (partisipasi naik) minimal
  MIN_BIAS_INSTAB  55 → ambang inkonsistensi arah harian (0-100)
  MAX_ORG_GROWTH   0.90 → jenuh pertumbuhan unit = euforia, batalkan
  BETA_DEFAULT     bobot logistic trigger (intercept, skew, vol_ratio, bias, v_rem)
  FEE, SLIP        biaya round-trip = 2·(FEE+SLIP) (dua sisi, taker)

Self-test: python3 sig5m.py (atau python3 fp5m.py selftest)
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Optional

from config import (
    ATR_PERIOD,
    BETA_DEFAULT,
    FEE,
    MAX_ORG_GROWTH,
    MIN_BIAS_INSTAB,
    MIN_PUP,
    MIN_SKEW,
    MIN_VOL_RATIO,
    SLIP,
    VWAP_PERIOD,
)
from fp_core import DailyBias, analyze_daily, clamp

MOM_BARS = 6          # momentum 30 menit (6×5m)
SIGMA_BARS = 30       # baseline vol 5m
SKEW_BARS = 20        # jendela skew
RVOL_BASE_BARS = 20   # baseline volume (di belakang 3 bar terakhir)
TAKER_BARS = 12       # imbalance taker-buy 1 jam
MIN_BARS_5M = 40      # minimal candle 5m tertutup

ROUND_TRIP_COST = 2.0 * (FEE + SLIP)   # masuk+tutup, masing-masing taker
K_ABS_MOVE = math.sqrt(2.0 / math.pi)  # E[|X|]/σ untuk X normal (≈0.798)

# Mode entry:
#   "pullback" (default) — setup harus TUNGGU harga balik ke VWAP-20 dulu sebelum
#     masuk (obat "kejar spike": backtest asli 4/4 run gross minus dengan chase).
#   "chase" — mode lama: masuk di open bar berikutnya langsung setelah setup.
ENTRY_MODE = "pullback"
PULLBACK_MAX_BARS = 6   # maksimum nunggu pullback: 6 bar × 5m = 30 menit
HOLD_MINUTES = 5         # durasi hold fixed (menit, kelipatan 5) — override via CLI --hold


def sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _std(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _skewness(xs: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return 0.0
    m = _mean(xs)
    s = _std(xs)
    if s < 1e-12:
        return 0.0
    return _mean([(x - m) ** 3 for x in xs]) / (s ** 3)


def _vwap_hlc(seg: list[dict[str, Any]]) -> float:
    """VWAP HLC/3 berbobot volume atas segmen candle."""
    if not seg:
        return 0.0
    den = sum(float(c.get("volume") or 0.0) for c in seg)
    if den > 1e-9:
        return sum(
            ((float(c.get("high") or 0) + float(c.get("low") or 0) + float(c["close"])) / 3.0)
            * float(c.get("volume") or 0.0)
            for c in seg
        ) / den
    return float(seg[-1]["close"])


def vwap20_at(bars: list[dict[str, Any]], j: int) -> float:
    """VWAP-20 pada bar j memakai data bars[0..j] (tanpa lookahead)."""
    return _vwap_hlc(bars[max(0, j - VWAP_PERIOD + 1) : j + 1])


# ---------------------------------------------------------------------------#
# Fitur 5m
# ---------------------------------------------------------------------------#

@dataclass
class TriggerFeatures:
    bars: int
    price: float
    skew: float
    mom: float                 # return MOM_BARS terakhir
    mom_n: float               # mom dinormalisasi σ·√MOM_BARS → tanh
    sigma5m: float             # std log-return 5m (estimasi empiris)
    vol_ratio: float           # RVOL: 3 bar terakhir vs 20 sebelumnya
    v_rem: float               # taker-buy imbalance 1 jam, [-1, 1]
    vwap20: float
    vwap_dist_atr: float       # (close − vwap20)/ATR14
    atr14: float
    z: float                   # skor logistic BETA_DEFAULT
    p_trigger_up: float        # sigmoid(z) = P(naik) versi trigger 5m

    def to_dict(self) -> dict[str, float]:
        return {k: round(v, 6) for k, v in self.__dict__.items()}


def compute_trigger(candles_5m: list[dict[str, Any]]) -> Optional[TriggerFeatures]:
    """Fitur trigger dari candle 5m TERTUTUP terakhir (tanpa lookahead)."""
    rows = [c for c in candles_5m if isinstance(c, dict) and c.get("close")]
    if len(rows) < MIN_BARS_5M:
        return None

    closes = [float(c["close"]) for c in rows]
    vols = [float(c.get("volume") or 0.0) for c in rows]
    tbs = [float(c.get("takerBuyBase") or 0.0) for c in rows]
    highs = [float(c.get("high") or c["close"]) for c in rows]
    lows = [float(c.get("low") or c["close"]) for c in rows]

    rets = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
    skew = _skewness(rets[-SKEW_BARS:])

    sigma5m = _std(rets[-SIGMA_BARS:])
    mom = math.log(closes[-1] / closes[-1 - MOM_BARS])
    mom_n = math.tanh(mom / max(sigma5m * math.sqrt(MOM_BARS), 1e-12))

    vol_recent = _mean(vols[-3:])
    vol_base = _mean(vols[-(3 + RVOL_BASE_BARS) : -3])
    vol_ratio = vol_recent / vol_base if vol_base > 1e-9 else 1.0

    tb_w = sum(tbs[-TAKER_BARS:])
    vol_w = sum(vols[-TAKER_BARS:])
    v_rem = (2.0 * tb_w / vol_w - 1.0) if vol_w > 1e-9 else 0.0

    # VWAP-20 5m (HLC/3 berbobot volume) + ATR(14)
    seg = rows[-VWAP_PERIOD:]
    den = sum(float(c.get("volume") or 0.0) for c in seg)
    if den > 1e-9:
        vwap20 = sum(
            ((float(c.get("high") or 0) + float(c.get("low") or 0) + float(c["close"])) / 3.0)
            * float(c.get("volume") or 0.0)
            for c in seg
        ) / den
    else:
        vwap20 = closes[-1]

    trs = []
    for i in range(max(1, len(rows) - ATR_PERIOD), len(rows)):
        trs.append(
            max(
                highs[i] - lows[i],
                abs(highs[i] - closes[i - 1]),
                abs(lows[i] - closes[i - 1]),
            )
        )
    atr14 = _mean(trs) if trs else abs(closes[-1] * 0.001)
    atr14 = max(atr14, 1e-12)

    b = BETA_DEFAULT
    z = (
        b["intercept"]
        + b["skew"] * math.tanh(skew)
        + b["vol_ratio"] * math.tanh(vol_ratio - 1.0) * (1.0 if mom >= 0 else -1.0)
        + b["bias"] * 0.0  # diisi dari DailyBias di compute_signal
        + b["v_rem"] * v_rem
    )

    return TriggerFeatures(
        bars=len(rows),
        price=closes[-1],
        skew=skew,
        mom=mom,
        mom_n=mom_n,
        sigma5m=sigma5m,
        vol_ratio=vol_ratio,
        v_rem=v_rem,
        vwap20=vwap20,
        vwap_dist_atr=(closes[-1] - vwap20) / atr14,
        atr14=atr14,
        z=z,
        p_trigger_up=sigmoid(z),
    )


# ---------------------------------------------------------------------------#
# Sinyal final
# ---------------------------------------------------------------------------#

@dataclass
class TradeSignal:
    side: str                       # LONG | SHORT | FLAT
    reasons: list[str]              # alasan masuk / penghalang FLAT
    p_final: float                  # P(naik) gabungan 1D+5m
    p_trigger_up: float
    p_dir_1d: float
    bias: DailyBias
    features: TriggerFeatures
    entry_price: float
    entry_ms: int                   # open bar 5m berikutnya
    exit_ms: int                    # entry + 5 menit (fixed)
    cancel_level: float             # pullback mode: close bar setup tembus ini → batal
    break_even_p: float             # win rate minimum agar net ≥ 0
    ev_est_pct: float               # estimasi EV/trade dalam % (asumsi Gaussian)
    required_move_pct: float        # biaya round-trip dalam %

    @property
    def p_win(self) -> float:
        return self.p_final if self.side == "LONG" else 1.0 - self.p_final


def _tone_sign(tone: str) -> float:
    return {"long": 1.0, "avoid": -1.0}.get(tone, 0.0)


def compute_signal(
    bias: DailyBias,
    candles_5m: list[dict[str, Any]],
    *,
    now_ms: Optional[int] = None,
) -> TradeSignal:
    """Gabungkan acuan 1D + trigger 5m. FLAT = tidak lolos gerbang (bukan error)."""
    now_ms = now_ms if now_ms is not None else int(time.time() * 1000)
    tf = compute_trigger(candles_5m)
    if tf is None:
        raise ValueError(f"candle 5m kurang (butuh ≥{MIN_BARS_5M} tertutup)")

    p = bias.params
    block: list[str] = []
    ok: list[str] = []

    # --- komponen arah harian untuk logistic ---
    tone = bias.regime_tone
    bias_n = clamp(0.5 * _tone_sign(tone) + 10.0 * (bias.p_dir_1d - 0.5), -1.0, 1.0)
    b = BETA_DEFAULT
    z = tf.z + b["bias"] * bias_n
    p_trigger_up = sigmoid(z)
    p_final = 0.5 * bias.p_dir_1d + 0.5 * p_trigger_up   # ALPHA = 0.5

    # --- gate kualitas harian (berlaku dua arah) ---
    if bias.params.bias_instab > MIN_BIAS_INSTAB:
        block.append(
            f"arah harian tidak konsisten (instability {bias.params.bias_instab:.0f} > {MIN_BIAS_INSTAB:g})"
        )
    if bias.params.org_growth > MAX_ORG_GROWTH:
        block.append(
            f"pertumbuhan volume unit jenuh ({bias.params.org_growth:.2f} > {MAX_ORG_GROWTH:g}) — euforia/blow-off"
        )
    if tone == "watch":
        block.append(f"regime {bias.regime_label} → blokir dua arah (whipsaw)")

    # --- gate trigger 5m ---
    if tf.vol_ratio < MIN_VOL_RATIO:
        block.append(f"RVOL {tf.vol_ratio:.2f} < {MIN_VOL_RATIO:g} (partisipasi belum spike)")
    if abs(tf.mom_n) < 0.20:
        block.append(f"momentum {MOM_BARS} bar datar (|mom_n|={abs(tf.mom_n):.2f} < 0.20)")

    # --- gate arah: sejajar 1D ↔ 5m ---
    want_long = p_final >= MIN_PUP
    want_short = p_final <= 1.0 - MIN_PUP
    if tone == "avoid" and want_long:
        want_long = False
        block.append(f"regime '{bias.regime_label}' (avoid) → long dilarang")
    if tone == "long" and want_short:
        want_short = False
        block.append(f"regime '{bias.regime_label}' (long) → counter-trend short dilarang")

    side = "FLAT"
    if want_long and not block:
        if tf.skew < MIN_SKEW:
            block.append(f"skew 5m {tf.skew:+.2f} < {MIN_SKEW:g} (belum condong naik)")
        elif tf.mom < 0:
            block.append("momentum 30m turun — bertentangan dengan LONG")
        elif tf.price <= tf.vwap20:
            block.append("harga ≤ VWAP-20 5m — di bawah value intraday")
        else:
            side = "LONG"
            ok.append(f"regime 1D '{bias.regime_label}' sejajar naik")
            ok.append(f"trigger 5m: skew {tf.skew:+.2f}, RVOL {tf.vol_ratio:.2f}, "
                      f"taker-buy {tf.v_rem:+.2f}, di atas VWAP-20")
            ok.append(f"p_final {p_final:.3f} ≥ {MIN_PUP:g} "
                      f"(1D {bias.p_dir_1d:.3f} · 5m {p_trigger_up:.3f})")

    if want_short and not block:
        if bias.regime_tone == "long":
            block.append("regime 1D bullish — larang counter-trend short")
        elif tf.skew > -MIN_SKEW:
            block.append(f"skew 5m {tf.skew:+.2f} > {-MIN_SKEW:g} (belum condong turun)")
        elif tf.mom > 0:
            block.append("momentum 30m naik — bertentangan dengan SHORT")
        elif tf.price >= tf.vwap20:
            block.append("harga ≥ VWAP-20 5m — di atas value intraday")
        else:
            side = "SHORT"
            ok.append(f"regime 1D '{bias.regime_label}' sejajar turun")
            ok.append(f"trigger 5m: skew {tf.skew:+.2f}, RVOL {tf.vol_ratio:.2f}, "
                      f"taker-buy {tf.v_rem:+.2f}, di bawah VWAP-20")
            ok.append(f"p_final {p_final:.3f} ≤ {1 - MIN_PUP:g} "
                      f"(1D {bias.p_dir_1d:.3f} · 5m {p_trigger_up:.3f})")

    if side == "FLAT" and not block:
        block.append(
            f"tidak ada arah yang dominan (p_final {p_final:.3f} di antara "
            f"{1 - MIN_PUP:g}–{MIN_PUP:g})"
        )

    # --- fixed hold: entry = open bar berikutnya, exit = entry + HOLD_MINUTES ---
    bar_ms = 300_000
    entry_ms = (now_ms // bar_ms + 1) * bar_ms
    exit_ms = entry_ms + HOLD_MINUTES * 60_000

    # Level pembatalan pullback: retest wajar = masuk; tembus VWAP lebih dari
    # 1 ATR(14) = breakdown struktur → batal. (Dihitung saat setup, tetap.)
    if side == "SHORT":
        cancel_level = tf.vwap20 + tf.atr14
    else:
        cancel_level = tf.vwap20 - tf.atr14

    # --- statistik kejujuran (σ diskalakan ke hold: σ_T = σ_5m·√(T/5m)) ---
    sigma_hold = (bias.sigma_5m_pct / 100.0) * math.sqrt(HOLD_MINUTES / 5.0)
    p_win_assumed = p_final if side != "SHORT" else 1.0 - p_final
    if side == "FLAT":
        p_win_assumed = p_final
    # break-even: (2p−1)·k·σ = cost → p = 0.5 + cost/(2kσ)
    break_even_p = 0.5 + ROUND_TRIP_COST / (2.0 * K_ABS_MOVE * max(sigma_hold, 1e-12))
    ev_est = ((2.0 * p_win_assumed - 1.0) * K_ABS_MOVE * sigma_hold - ROUND_TRIP_COST) * 100.0

    return TradeSignal(
        side=side,
        reasons=(ok if side != "FLAT" else block),
        p_final=p_final,
        p_trigger_up=p_trigger_up,
        p_dir_1d=bias.p_dir_1d,
        bias=bias,
        features=tf,
        entry_price=tf.price,
        entry_ms=entry_ms,
        exit_ms=exit_ms,
        cancel_level=cancel_level,
        break_even_p=break_even_p,
        ev_est_pct=ev_est,
        required_move_pct=ROUND_TRIP_COST * 100.0,
    )


# ---------------------------------------------------------------------------#
# Laporan cetak
# ---------------------------------------------------------------------------#

def _ts(ms: int) -> str:
    return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(ms / 1000))


def format_report(sig: TradeSignal, symbol: str) -> str:
    b = sig.bias
    p = b.params
    f = sig.features
    L: list[str] = []
    L.append("=" * 64)
    L.append(f" FP5M · {symbol} · sinyal FIXED {HOLD_MINUTES} MENIT (acuan candle 1D)")
    L.append("=" * 64)
    L.append(f" [1D] regime : {b.regime_label} ({b.regime_tone}) — {b.regime_summary}")
    L.append(f" [1D] drift  : μ={p.mu_flow * 100:+.3f}%/hari  σ={p.sigma_d * 100:.2f}%/hari  "
             f"taker-buy {p.buy_share * 100:.1f}%")
    L.append(f" [1D] zona 7d: stabil {b.p_stable_7d * 100:.1f}% · up {b.p_up_7d * 100:.1f}% "
             f"· down {b.p_down_7d * 100:.1f}% · crash {b.p_crash_7d * 100:.1f}%")
    L.append(f" [1D] P_dir  : {b.p_dir_1d * 100:.1f}% (besok > sekarang)")
    L.append(f" [5m] rescale: σ_5m={b.sigma_5m_pct:.3f}% · μ_5m={b.mu_5m_pct:+.4f}% "
             f"· edge={b.edge_5m:+.4f}σ → P_dir_5m {b.p_dir_5m * 100:.1f}%")
    L.append(f" [5m] trigger: skew {f.skew:+.2f} · mom30m {f.mom * 100:+.3f}% "
             f"· RVOL {f.vol_ratio:.2f} · taker {f.v_rem:+.2f} · vwap_dist {f.vwap_dist_atr:+.2f} ATR")
    L.append(f" [5m] harga  : {f.price:g} (VWAP20 {f.vwap20:g} · ATR14 {f.atr14:g})")
    L.append("-" * 64)
    if sig.side == "FLAT":
        L.append(" VERDICT : FLAT — tidak trade")
        for r in sig.reasons:
            L.append(f"   ✗ {r}")
    else:
        L.append(f" VERDICT : {sig.side}  (p_final {sig.p_final:.3f} = 0.5·{sig.p_dir_1d:.3f}"
                 f" + 0.5·{sig.p_trigger_up:.3f})")
        for r in sig.reasons:
            L.append(f"   ✓ {r}")
        # Kartu titik entry — user eksekusi manual di exchange
        if ENTRY_MODE == "pullback":
            deadline = _ts(sig.entry_ms + PULLBACK_MAX_BARS * 300_000)
            L.append(" TITIK ENTRY — eksekusi manual (limit order):")
            if sig.side == "LONG":
                L.append(f"   BELI   : pasang limit ≤ {f.vwap20:g} (retest ke VWAP-20)")
                L.append(f"   BATAL  : close < {sig.cancel_level:g} (VWAP − 1 ATR) "
                         f"atau tak kena s/d {deadline}")
            else:
                L.append(f"   JUAL   : pasang limit ≥ {f.vwap20:g} (retest ke VWAP-20)")
                L.append(f"   BATAL  : close > {sig.cancel_level:g} (VWAP + 1 ATR) "
                         f"atau tak kena s/d {deadline}")
            L.append(f"   SETELAH KENA : entry = harga limit; exit kelola manual "
                     f"(acuan +{HOLD_MINUTES} menit, atau TP/SL sendiri)")
        else:
            L.append(" TITIK ENTRY — eksekusi manual:")
            L.append(f"   {sig.side} pasar @ {sig.entry_price:g} — "
                     f"buka pada {_ts(sig.entry_ms)} (open bar berikutnya)")
            L.append(f"   EXIT acuan : +{HOLD_MINUTES} menit @ {_ts(sig.exit_ms)}")
        L.append(f" BIAYA   : {sig.required_move_pct:.3f}% round-trip "
                 f"(2×[{FEE:g} fee + {SLIP:g} slip])")
        L.append(f" BREAKEVEN win rate : {sig.break_even_p * 100:.1f}% "
                 f"(asumsi |gerak| rata-rata 0.8σ_{HOLD_MINUTES}m)")
        L.append(f" EV/trade (estimasi): {sig.ev_est_pct:+.4f}% — {'SEMUAI' if sig.ev_est_pct >= 0 else 'NEGATIF'} biaya")
    L.append("-" * 64)
    for n in b.notes:
        L.append(f" • {n}")
    if p.distortion_flag:
        L.append(" • Distorsi volume USD/unit terdeteksi — drift sudah didiskon 50%.")
    L.append("=" * 64)
    return "\n".join(L)


# ---------------------------------------------------------------------------#
# Self-test
# ---------------------------------------------------------------------------#

def _synth_5m(n: int, *, trend: float = 0.0, vol_expand: float = 1.0,
              taker: float = 0.0, seed: int = 5) -> list[dict[str, Any]]:
    """Candle 5m sintetis: trend (return/bar), vol_expand (RVOL), taker (imbalance)."""
    import random

    rng = random.Random(seed)
    rows = []
    price = 100.0
    t0 = 1_700_000_000_000
    base_vol = 1000.0
    for i in range(n):
        z = rng.gauss(0.0, 1.0)
        r = trend + 0.0008 * z
        # spike bar searah (breakout nyata itu berskew — bukan normal murni)
        if trend > 0 and rng.random() < 0.28:
            r += 0.0035
        elif trend < 0 and rng.random() < 0.28:
            r -= 0.0035
        o = price
        c = price * math.exp(r)
        hi = max(o, c) * (1 + 0.0004 * abs(z))
        lo = min(o, c) * (1 - 0.0004 * abs(z))
        # 3 bar terakhir volume melonjak (RVOL tinggi) kalau vol_expand > 1
        v = base_vol * (vol_expand if i >= n - 3 else 1.0) * (1 + 0.15 * abs(z))
        share = min(0.95, max(0.05, 0.5 + taker + 0.02 * z))
        rows.append(
            {
                "openTime": t0 + i * 300_000,
                "open": o, "high": hi, "low": lo, "close": c,
                "volume": v, "quoteVolume": v * c, "trades": 100,
                "takerBuyBase": v * share,
            }
        )
        price = c
    return rows


def selftest() -> None:
    from fp_core import _synthetic_daily

    # A. fitur dasar pada series datar → wajar
    flat = _synth_5m(120)
    tf = compute_trigger(flat)
    assert tf is not None and tf.bars == 120
    assert 0.9 < tf.vol_ratio < 1.35, f"RVOL datar aneh: {tf.vol_ratio}"
    assert abs(tf.v_rem) < 0.15, f"taker imbalance datar aneh: {tf.v_rem}"

    # B. RVOL spike terdeteksi
    spike = _synth_5m(120, vol_expand=3.0)
    tf2 = compute_trigger(spike)
    assert tf2 is not None and tf2.vol_ratio >= MIN_VOL_RATIO, (
        f"spike RVOL tak terdeteksi: {tf2.vol_ratio}"
    )

    # C. bull 1D + momentum naik → LONG; bear 1D + momentum turun → SHORT
    bias_bull = analyze_daily(_synthetic_daily(drift=0.006, seed=7))
    assert bias_bull is not None
    up = _synth_5m(120, trend=+0.0012, vol_expand=3.0, taker=+0.08, seed=11)
    sig_long = compute_signal(bias_bull, up, now_ms=1_700_000_000_000)
    assert sig_long.side == "LONG", (
        f"harusnya LONG dapat {sig_long.side}: {sig_long.reasons}"
    )

    bias_bear = analyze_daily(_synthetic_daily(drift=-0.006, seed=7))
    assert bias_bear is not None
    down = _synth_5m(120, trend=-0.0012, vol_expand=3.0, taker=-0.08, seed=11)
    sig_short = compute_signal(bias_bear, down, now_ms=1_700_000_000_000)
    # bear 1D punya tone neutral/avoid; short harusnya lolos (atau minimal bukan LONG)
    assert sig_short.side in ("SHORT", "FLAT"), f"aneh: {sig_short.side}"
    assert sig_short.side != "LONG", "bear+momentum turun tidak boleh LONG"

    # D. tanpa RVOL spike → FLAT (gate MIN_VOL_RATIO)
    calm = _synth_5m(120, trend=+0.0012, vol_expand=1.0, taker=+0.08, seed=11)
    sig_calm = compute_signal(bias_bull, calm, now_ms=1_700_000_000_000)
    assert sig_calm.side == "FLAT", f"harusnya FLAT: {sig_calm.reasons}"

    # E. biaya & break-even konsisten
    assert abs(sig_long.required_move_pct - 0.12) < 1e-9
    assert sig_long.break_even_p > 0.5
    assert sig_long.exit_ms - sig_long.entry_ms == 300_000

    print("signal selftest OK")
    print(f"  bull+up  : {sig_long.side} p_final={sig_long.p_final:.3f} "
          f"breakeven_p={sig_long.break_even_p * 100:.1f}% ev={sig_long.ev_est_pct:+.4f}%")
    print(f"  bear+down: {sig_short.side} p_final={sig_short.p_final:.3f} "
          f"({'; '.join(sig_short.reasons)[:70]})")
    print(f"  calm     : {sig_calm.side} ({'; '.join(sig_calm.reasons)[:70]})")


if __name__ == "__main__":
    selftest()
