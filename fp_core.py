"""fp_core.py — inti rumus Fokker–Planck dari LoOp575/cyt (backend/fokker_planck.py).

Di-vendor (disalin lalu disederhanakan) supaya tool ini self-contained, stdlib
sama sekali. Sumber asli: https://github.com/LoOp575/cyt

Governing PDE (Kolmogorov forward / Itô Fokker–Planck):

    ∂P(x,t)/∂t = -∂/∂x [ μ(x,t) P(x,t) ] + (1/2) ∂²/∂x² [ D(x,t) P(x,t) ]

Diskritisasi Chang–Cooper (implicit, finite-volume) pada grid log-return
x = ln(S_t / S_0), solver tridiagonal O(N) Thomas, zero-flux boundary.

Yang DIKUT dari cyt (persis, heuristik mapping OHLCV→(μ,D) ikut):
  - estimasi D0 = EWMA variance + Parkinson wick (blend 60/40)
  - drift flow taker-buy (cap ±0.15·σ_d), part-weight, distortion discount
  - fat-tail η dari excess kurtosis, asimetri downside (leverage effect)
  - jangkar mean-reversion OU ke VWAP-20 (κ = 0.03/hari)
  - solver Chang–Cooper + klasifikasi regime (ambang sama)

Yang DITAMBAH untuk tool 5m:
  - rescaling horizon: σ(t) = σ_d·√t, μ(t) = μ_d·t (t dalam hari)
  - P_dir(horizon) = P(x > 0) — probabilitas arah (tanpa band zona)
  - bias_instab & org_growth: gate konsistensi harian (lihat sig5m.py)

Self-test: python3 fp_core.py
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import mean
from typing import Any, Callable, Optional

EPS = 1e-12
MIN_CANDLES = 61
DEFAULT_WINDOW = 30

MINUTES_PER_DAY = 1440.0
HORIZON_5M_DAYS = 5.0 / MINUTES_PER_DAY  # 5 menit dalam satuan hari


# ---------------------------------------------------------------------------#
# Util (copied from cyt)
# ---------------------------------------------------------------------------#

def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def sat(x: float) -> float:
    """Saturasi: x/(1+|x|) → (-1, 1). Dipakai cyt untuk growth signals."""
    return x / (1.0 + abs(x))


def _finite_float(value: Any, fallback: float = 0.0) -> float:
    try:
        v = float(value)
        if math.isfinite(v):
            return v
    except (TypeError, ValueError):
        pass
    return fallback


def bernoulli(w: float) -> float:
    """B(w) = w / (exp(w) - 1), C²-smooth dan overflow-safe."""
    if abs(w) < 1e-4:
        w2 = w * w
        return 1.0 - 0.5 * w + w2 / 12.0 - (w2 * w2) / 720.0
    if w > 50.0:
        return w * math.exp(-w)
    if w < -50.0:
        return -w
    return w / math.expm1(w)


def solve_tridiagonal(
    lower: list[float], diag: list[float], upper: list[float], rhs: list[float]
) -> list[float]:
    """Thomas algorithm O(N) untuk sistem tridiagonal dominan diagonal."""
    n = len(diag)
    c_star = [0.0] * n
    d_star = [0.0] * n

    inv0 = 1.0 / diag[0]
    c_star[0] = upper[0] * inv0
    d_star[0] = rhs[0] * inv0

    for i in range(1, n):
        denom = diag[i] - lower[i] * c_star[i - 1]
        inv = 1.0 / (denom if abs(denom) > EPS else EPS)
        c_star[i] = upper[i] * inv if i < n - 1 else 0.0
        d_star[i] = (rhs[i] - lower[i] * d_star[i - 1]) * inv

    out = [0.0] * n
    out[n - 1] = max(0.0, d_star[n - 1])
    for i in range(n - 2, -1, -1):
        out[i] = max(0.0, d_star[i] - c_star[i] * out[i + 1])
    return out


# ---------------------------------------------------------------------------#
# Solusi PDE (copied from cyt)
# ---------------------------------------------------------------------------#

@dataclass
class DistributionMetrics:
    t: float
    p_stable: float
    p_downside: float
    p_upside: float
    p_tail_crash: float
    p_tail_pump: float
    p_adaptive_1sigma: float
    mean_log_return: float
    expected_return_pct: float
    std_log_return: float
    skewness: float
    kurtosis: float
    shannon_entropy: float
    total_mass: float
    boundary_mass: float

    def to_dict(self) -> dict[str, float]:
        return {
            "t": round(self.t, 4),
            "pStable": round(self.p_stable, 6),
            "pDownside": round(self.p_downside, 6),
            "pUpside": round(self.p_upside, 6),
            "pTailCrash": round(self.p_tail_crash, 6),
            "pTailPump": round(self.p_tail_pump, 6),
            "pAdaptive1Sigma": round(self.p_adaptive_1sigma, 6),
            "meanLogReturn": round(self.mean_log_return, 6),
            "expectedReturnPct": round(self.expected_return_pct, 4),
            "stdLogReturn": round(self.std_log_return, 6),
            "skewness": round(self.skewness, 4),
            "kurtosis": round(self.kurtosis, 4),
            "shannonEntropy": round(self.shannon_entropy, 4),
            "totalMass": round(self.total_mass, 8),
            "boundaryMass": round(self.boundary_mass, 6),
        }


@dataclass
class FokkerPlanckSolution:
    final: DistributionMetrics
    timeline: list[DistributionMetrics]
    grid: list[float]
    pdf: list[float]
    dx: float
    stable_band: float
    horizon: float


def _integrate_interval(
    grid: list[float], p: list[float], dx: float, lo: float, hi: float
) -> float:
    total = 0.0
    half = 0.5 * dx
    for x, dens in zip(grid, p):
        overlap = min(x + half, hi) - max(x - half, lo)
        if overlap > 0.0:
            total += dens * overlap
    return total


def _summarize_pdf(
    grid: list[float], p: list[float], dx: float, stable_band: float, t: float
) -> DistributionMetrics:
    total_mass = sum(p) * dx
    p_stable = _integrate_interval(grid, p, dx, -stable_band, stable_band)
    p_down = _integrate_interval(grid, p, dx, -math.inf, -stable_band)
    p_up = _integrate_interval(grid, p, dx, stable_band, math.inf)
    p_crash = _integrate_interval(grid, p, dx, -math.inf, -2.0 * stable_band)
    p_pump = _integrate_interval(grid, p, dx, 2.0 * stable_band, math.inf)

    mean_x = sum(x * d for x, d in zip(grid, p)) * dx
    exp_ret = sum(math.expm1(clamp(x, -4.0, 4.0)) * d for x, d in zip(grid, p)) * dx
    var_x = max(0.0, sum(((x - mean_x) ** 2) * d for x, d in zip(grid, p)) * dx)
    std_x = math.sqrt(var_x)

    p_adapt = (
        _integrate_interval(grid, p, dx, -std_x, std_x) if std_x > EPS else 1.0
    )

    if std_x > 1e-9:
        skew = sum((((x - mean_x) / std_x) ** 3) * d for x, d in zip(grid, p)) * dx
        kurt = sum((((x - mean_x) / std_x) ** 4) * d for x, d in zip(grid, p)) * dx
    else:
        skew, kurt = 0.0, 3.0

    entropy = -sum(d * math.log(d) for d in p if d > 1e-30) * dx
    edge_count = max(1, len(p) // 50)
    boundary_mass = (sum(p[:edge_count]) + sum(p[-edge_count:])) * dx

    return DistributionMetrics(
        t=t,
        p_stable=clamp(p_stable, 0.0, 1.0),
        p_downside=clamp(p_down, 0.0, 1.0),
        p_upside=clamp(p_up, 0.0, 1.0),
        p_tail_crash=clamp(p_crash, 0.0, 1.0),
        p_tail_pump=clamp(p_pump, 0.0, 1.0),
        p_adaptive_1sigma=clamp(p_adapt, 0.0, 1.0),
        mean_log_return=mean_x,
        expected_return_pct=exp_ret * 100.0,
        std_log_return=std_x,
        skewness=skew,
        kurtosis=kurt,
        shannon_entropy=entropy,
        total_mass=total_mass,
        boundary_mass=clamp(boundary_mass, 0.0, 1.0),
    )


def solve_fokker_planck(
    mu_fn: Callable[[float, float], float],
    d_fn: Callable[[float, float], float],
    *,
    x_min: float,
    x_max: float,
    stable_band: float,
    horizon: float,
    n_grid: int = 201,
    n_steps: int = 32,
    x0: float = 0.0,
    sigma0: Optional[float] = None,
    snapshot_count: int = 6,
) -> FokkerPlanckSolution:
    """Solver 1D Itô Fokker–Planck, implicit Chang–Cooper finite volume."""
    if n_grid < 21 or n_grid % 2 == 0:
        raise ValueError("n_grid harus integer ganjil >= 21")
    if not (math.isfinite(x_min) and math.isfinite(x_max) and x_max > x_min):
        raise ValueError("x_max harus lebih besar dari x_min")
    if not (math.isfinite(horizon) and horizon > 0):
        raise ValueError("harus horizon > 0")
    if not (math.isfinite(stable_band) and stable_band > 0):
        raise ValueError("stable_band harus > 0")
    if n_steps < 1:
        raise ValueError("n_steps harus >= 1")

    dx = (x_max - x_min) / (n_grid - 1)
    dt = horizon / n_steps
    grid = [x_min + i * dx for i in range(n_grid)]

    s0 = sigma0 if (sigma0 is not None and sigma0 > 0) else 1.5 * dx
    inv_2v0 = 1.0 / (2.0 * s0 * s0)
    x0_clamped = clamp(x0, x_min + 2.0 * dx, x_max - 2.0 * dx)
    p = [math.exp(-min(700.0, ((x - x0_clamped) ** 2) * inv_2v0)) for x in grid]
    mass0 = sum(p) * dx
    if mass0 <= EPS:
        mid = min(range(n_grid), key=lambda idx: abs(grid[idx] - x0_clamped))
        p = [0.0] * n_grid
        p[mid] = 1.0 / dx
    else:
        p = [v / mass0 for v in p]

    snap_steps: set[int] = {n_steps}
    if snapshot_count > 1:
        for k in range(1, snapshot_count + 1):
            idx = max(1, min(n_steps, round(k * n_steps / snapshot_count)))
            snap_steps.add(idx)

    n_faces = n_grid - 1
    alpha = [0.0] * n_faces
    beta = [0.0] * n_faces
    lower = [0.0] * n_grid
    diag = [0.0] * n_grid
    upper = [0.0] * n_grid
    r = dt / dx
    timeline: list[DistributionMetrics] = []

    for step in range(1, n_steps + 1):
        t = step * dt
        d_nodes = [max(_finite_float(d_fn(x, t), EPS), EPS) for x in grid]

        for i in range(n_faces):
            x_half = grid[i] + 0.5 * dx
            mu_half = _finite_float(mu_fn(x_half, t), 0.0)
            d_half = max(0.5 * (d_nodes[i] + d_nodes[i + 1]), EPS)
            dd_dx = (d_nodes[i + 1] - d_nodes[i]) / dx
            # Itô -> Fickian: μ_eff = μ - 0.5·∂D/∂x
            mu_eff = mu_half - 0.5 * dd_dx
            peclet = clamp((2.0 * mu_eff * dx) / d_half, -500.0, 500.0)
            scale = d_half / (2.0 * dx)
            alpha[i] = scale * bernoulli(-peclet)
            beta[i] = scale * bernoulli(peclet)

        # Zero-flux boundary J(-L) = J(+L) = 0
        for i in range(n_grid):
            out_r = alpha[i] if i < n_faces else 0.0
            out_l = beta[i - 1] if i > 0 else 0.0
            diag[i] = 1.0 + r * (out_r + out_l)
            lower[i] = -r * alpha[i - 1] if i > 0 else 0.0
            upper[i] = -r * beta[i] if i < n_faces else 0.0

        p = solve_tridiagonal(lower, diag, upper, p)
        if step in snap_steps:
            timeline.append(_summarize_pdf(grid, p, dx, stable_band, t))

    return FokkerPlanckSolution(
        final=timeline[-1],
        timeline=timeline,
        grid=grid,
        pdf=p,
        dx=dx,
        stable_band=stable_band,
        horizon=horizon,
    )


# ---------------------------------------------------------------------------#
# Regime metadata (copied from cyt — label Indonesia)
# ---------------------------------------------------------------------------#

CANDLE_REGIME_META: dict[str, dict[str, Any]] = {
    "ACCUMULATION_STABLE": {
        "label": "Akumulasi Stabil",
        "tone": "long",
        "rank": 1,
        "summary": "Distribusi terpusat di zona stabil dengan condong positif dan ekor kiri tipis.",
    },
    "BULLISH_EXPANSION": {
        "label": "Ekspansi Naik",
        "tone": "long",
        "rank": 2,
        "summary": "Massa probabilitas bergeser ke zona upside namun dispersi volatilitas cukup lebar.",
    },
    "SIDEWAYS_CALM": {
        "label": "Sideways Tenang",
        "tone": "neutral",
        "rank": 3,
        "summary": "Probabilitas harga bertahan di zona stabil dominan dengan drift mendekati netral.",
    },
    "HIGH_VOL_DISPERSED": {
        "label": "Dispersi Tinggi",
        "tone": "watch",
        "rank": 4,
        "summary": "Difusi volatilitas melebar ke dua arah; probabilitas bertahan di zona stabil rendah.",
    },
    "DOWNSIDE_SKEW": {
        "label": "Condong Turun",
        "tone": "avoid",
        "rank": 5,
        "summary": "Tekanan jual menggeser kurva ke zona downside dengan asimetri negatif.",
    },
    "TAIL_CRASH_RISK": {
        "label": "Risiko Ekor Crash",
        "tone": "avoid",
        "rank": 6,
        "summary": "Massa probabilitas di ekor kiri ekstrem (<-2x band) tinggi akibat difusi fat-tail & tekanan jual.",
    },
}


def _classify_candle_regime(m: DistributionMetrics, mu_flow: float) -> str:
    if m.p_tail_crash >= 0.22:
        return "TAIL_CRASH_RISK"
    if m.p_downside >= 0.40 or (m.p_downside > m.p_upside + 0.12 and mu_flow < 0):
        return "DOWNSIDE_SKEW"
    if m.p_stable >= 0.52 and m.p_upside > m.p_downside * 1.30 and mu_flow > 0:
        return "ACCUMULATION_STABLE"
    if m.p_upside >= 0.36 and m.p_upside > m.p_downside * 1.35:
        return "BULLISH_EXPANSION"
    if m.p_stable >= 0.50:
        return "SIDEWAYS_CALM"
    return "HIGH_VOL_DISPERSED"


# ---------------------------------------------------------------------------#
# Estimasi parameter OHLCV → (μ, D) — persis alur analyze_candles_fp cyt
# ---------------------------------------------------------------------------#

@dataclass
class FpParams:
    """Parameter model FP hasil estimasi dari candle harian."""

    price: float
    vwap20: float
    mu_flow: float          # drift per hari (sudah cap ±0.15·σ_d)
    d0: float               # difusi per hari (variance)
    sigma_d: float          # sqrt(d0), vol harian
    ewma_var: float
    park_var: float
    tail_eta: float
    down_asym: float
    sample_kurt: float
    kappa: float            # mean-reversion ke VWAP-20 per hari
    x_vwap: float           # log(vwap20/price), clamp ±0.20
    scale_x: float
    domain: float
    buy_share: float
    buy_imbalance: float
    unit_growth: float
    qv_growth: float
    part_growth: float
    part_weight: float
    distortion_flag: bool
    org_growth: float       # TAMBAHAN: sat(unit_growth) — jenuh = euforia
    bias_instab: float      # TAMBAHAN: 0-100, ketidakstabilan arah 10 hari terakhir
    n_candles: int


def _sanitize_candles(candles: list[dict[str, Any]]) -> list[dict[str, float]]:
    clean: list[dict[str, float]] = []
    for c in candles or []:
        if not isinstance(c, dict):
            continue
        close = _finite_float(c.get("close"), 0.0)
        open_p = _finite_float(c.get("open"), close)
        high = max(_finite_float(c.get("high"), close), open_p, close)
        low_raw = _finite_float(c.get("low"), close)
        low = min(low_raw if low_raw > 0 else close, open_p, close)
        if close <= 0 or low <= 0 or high <= 0:
            continue
        vol = max(0.0, _finite_float(c.get("volume"), 0.0))
        qv = max(0.0, _finite_float(c.get("quoteVolume"), 0.0))
        trades = max(0.0, _finite_float(c.get("trades"), 0.0))
        tb = clamp(_finite_float(c.get("takerBuyBase"), 0.5 * vol), 0.0, vol)
        date = _finite_float(c.get("date"), 0.0) or _finite_float(
            c.get("openTime"), 0.0
        )
        clean.append(
            {
                "date": date,
                "open": open_p,
                "high": high,
                "low": low,
                "close": close,
                "volume": vol,
                "quoteVolume": qv,
                "trades": trades,
                "takerBuyBase": tb,
            }
        )
    return clean


def estimate_fp_params(
    candles: list[dict[str, Any]], *, window: int = DEFAULT_WINDOW
) -> Optional[FpParams]:
    """Estimasi (μ, D) + gate konsistensi dari candle harian. None bila kurang data."""
    rows = _sanitize_candles(candles)
    if len(rows) < max(MIN_CANDLES, 2 * window + 1):
        return None

    closes = [c["close"] for c in rows]
    price_now = closes[-1]
    log_rets = [math.log(closes[i] / closes[i - 1]) for i in range(1, len(closes))]
    hist = log_rets[-min(len(log_rets), 3 * window) :]

    # 1. Baseline diffusion D0: EWMA log-return variance + Parkinson wick variance
    ewma_var = hist[0] ** 2
    for r in hist[1:]:
        ewma_var = 0.94 * ewma_var + 0.06 * (r * r)

    park_k = 1.0 / (4.0 * math.log(2.0))
    park_var = mean(
        park_k * (math.log(max(c["high"], EPS) / max(c["low"], EPS)) ** 2)
        for c in rows[-window:]
    )
    d0 = max(ewma_var, 0.60 * ewma_var + 0.40 * park_var, 1e-8)
    sigma_d = math.sqrt(d0)

    # 2. Fat-tail (excess kurtosis) & asimetri downside (leverage effect)
    mu_h = mean(hist)
    var_h = max(mean((r - mu_h) ** 2 for r in hist), 1e-10)
    std_h = math.sqrt(var_h)
    sample_kurt = mean(((r - mu_h) / std_h) ** 4 for r in hist)
    excess_kurt = max(0.0, sample_kurt - 3.0)
    tail_eta = clamp(0.08 * excess_kurt, 0.05, 0.55)

    neg_sq = [r * r for r in hist if r < 0]
    pos_sq = [r * r for r in hist if r > 0]
    down_asym = (
        clamp((mean(neg_sq) / max(mean(pos_sq), EPS)) - 1.0, 0.0, 0.65)
        if (neg_sq and pos_sq)
        else 0.0
    )

    # 3. Flow-quality-adjusted drift μ(x,t)
    cur = rows[-window:]
    prev = rows[-2 * window : -window]
    cur_vol = sum(c["volume"] for c in cur)
    prev_vol = sum(c["volume"] for c in prev)
    cur_qv = sum(c["quoteVolume"] for c in cur)
    prev_qv = sum(c["quoteVolume"] for c in prev)
    cur_tb = sum(c["takerBuyBase"] for c in cur)
    cur_tr = sum(c["trades"] for c in cur)
    prev_tr = sum(c["trades"] for c in prev)

    has_taker = cur_vol > EPS and any(c["takerBuyBase"] > 0 for c in cur)
    buy_share = (cur_tb / cur_vol) if has_taker else 0.5
    buy_imbalance = 2.0 * buy_share - 1.0
    unit_growth = (cur_vol - prev_vol) / prev_vol if prev_vol > EPS else 0.0
    qv_growth = (cur_qv - prev_qv) / prev_qv if prev_qv > EPS else 0.0
    part_growth = (cur_tr - prev_tr) / prev_tr if prev_tr > EPS else 0.0

    part_weight = clamp(1.0 + 0.60 * sat(part_growth), 0.35, 1.25)
    distortion_flag = qv_growth > 0.05 and unit_growth <= 0.0
    distortion_discount = 0.50 if distortion_flag else 1.0

    raw_signal = (0.85 * buy_imbalance * part_weight + 0.12 * sat(unit_growth)) * distortion_discount
    # Cap drift harian di ±0.15·σ_d supaya probabilitas tidak overconfident
    mu_flow = clamp(raw_signal, -0.15, 0.15) * sigma_d

    # 4. Jangkar OU ke VWAP-20
    vwap_seg = rows[-min(20, len(rows)) :]
    vwap_den = sum(c["volume"] for c in vwap_seg)
    if vwap_den > EPS:
        vwap20 = (
            sum(((c["high"] + c["low"] + c["close"]) / 3.0) * c["volume"] for c in vwap_seg)
            / vwap_den
        )
    else:
        vwap20 = mean(c["close"] for c in vwap_seg)
    x_vwap = clamp(math.log(max(vwap20, EPS) / price_now), -0.20, 0.20)
    kappa = 0.03

    scale_x = max(sigma_d * math.sqrt(7.0), 0.05)
    drift_span = abs(mu_flow) * 7.0 + abs(x_vwap)
    domain = max(6.5 * scale_x + drift_span, 4.2 * 0.05)

    # 5. TAMBAHAN tool 5m — org growth (euforia) & stabilitas arah harian
    org_growth = sat(unit_growth)

    tail10 = log_rets[-10:]
    if len(tail10) >= 5 and abs(mu_flow) > EPS:
        sign_d = 1.0 if mu_flow > 0 else -1.0
        agree = mean(1.0 if (r > 0) == (sign_d > 0) else 0.0 for r in tail10)
        bias_instab = 100.0 * (1.0 - agree)
    else:
        bias_instab = 100.0

    return FpParams(
        price=price_now,
        vwap20=vwap20,
        mu_flow=mu_flow,
        d0=d0,
        sigma_d=sigma_d,
        ewma_var=ewma_var,
        park_var=park_var,
        tail_eta=tail_eta,
        down_asym=down_asym,
        sample_kurt=sample_kurt,
        kappa=kappa,
        x_vwap=x_vwap,
        scale_x=scale_x,
        domain=domain,
        buy_share=buy_share,
        buy_imbalance=buy_imbalance,
        unit_growth=unit_growth,
        qv_growth=qv_growth,
        part_growth=part_growth,
        part_weight=part_weight,
        distortion_flag=distortion_flag,
        org_growth=org_growth,
        bias_instab=bias_instab,
        n_candles=len(rows),
    )


def solve_at(params: FpParams, horizon_days: float, stable_band: float,
             *, n_grid: int = 201) -> FokkerPlanckSolution:
    """Jalankan PDE pada horizon tertentu (dalam hari) dengan parameter hasil estimasi."""
    n_steps = max(24, min(64, int(round(horizon_days * 4))))
    return solve_fokker_planck(
        lambda x, _t: params.mu_flow - params.kappa * (x - params.x_vwap),
        lambda x, _t: params.d0
        * (
            1.0
            + params.down_asym * max(0.0, -x / params.scale_x)
            + params.tail_eta * min((x / params.scale_x) ** 2, 16.0)
        ),
        x_min=-params.domain,
        x_max=params.domain,
        stable_band=stable_band,
        horizon=horizon_days,
        n_grid=n_grid,
        n_steps=n_steps,
        snapshot_count=6,
    )


@dataclass
class DailyBias:
    """Hasil analisis acuan 1 hari + rescaling ke horizon 5 menit."""

    params: FpParams
    regime: str
    regime_label: str
    regime_tone: str
    regime_rank: int
    regime_summary: str
    p_dir_1d: float        # P(harga besok > sekarang) — gerbang arah harian
    p_dir_5m: float        # P(harga 5m lagi > sekarang) — dari model TANPA trigger
    p_stable_7d: float     # zona ±5% dalam 7 hari (metrik setia cyt)
    p_up_7d: float
    p_down_7d: float
    p_crash_7d: float
    exp_ret_7d_pct: float
    sigma_5m_pct: float    # σ 5 menit (rescale √t)
    mu_5m_pct: float       # μ 5 menit (rescale t)
    edge_5m: float         # μ_5m / σ_5m — sinyal per-5m dari drift harian
    notes: list[str]


def analyze_daily(candles_1d: list[dict[str, Any]], *, window: int = DEFAULT_WINDOW) -> Optional[DailyBias]:
    """Acuan 1 hari: regime (horizon 7d, setia cyt) + arah 1d + rescale 5m."""
    params = estimate_fp_params(candles_1d, window=window)
    if params is None:
        return None

    # Horizon 7 hari — ambang regime/zone = default cyt (setia sumber)
    sol7 = solve_at(params, 7.0, 0.05)
    # Horizon 1 hari — gerbang arah "acuan 1 day"
    sol1 = solve_at(params, 1.0, 0.05)

    # Rescale ke 5 menit: σ(t)=σ_d·√t, μ(t)=μ_d·t (t dalam hari)
    t5 = HORIZON_5M_DAYS
    sigma_5m = params.sigma_d * math.sqrt(t5)
    mu_5m = params.mu_flow * t5
    band5 = max(0.5 * sigma_5m, 1e-5)
    p5 = FpParams(**{**params.__dict__, "domain": max(
        6.5 * max(sigma_5m, band5) + abs(mu_5m) + abs(params.x_vwap) * t5,
        4.2 * band5,
    )})
    sol5 = solve_at(p5, t5, band5)

    f7, f1, f5 = sol7.final, sol1.final, sol5.final
    p_dir_1d = _integrate_interval(sol1.grid, sol1.pdf, sol1.dx, 0.0, math.inf)
    p_dir_5m = _integrate_interval(sol5.grid, sol5.pdf, sol5.dx, 0.0, math.inf)

    regime = _classify_candle_regime(f7, params.mu_flow)
    meta = CANDLE_REGIME_META[regime]

    notes: list[str] = [
        f"Difusi harian σ={params.sigma_d * 100:.2f}% → σ_5m={sigma_5m * 100:.3f}% "
        f"(EWMA {math.sqrt(params.ewma_var) * 100:.2f}%, Parkinson {math.sqrt(params.park_var) * 100:.2f}%).",
        f"Drift harian μ={params.mu_flow * 100:+.3f}%/hari (taker-buy share "
        f"{params.buy_share * 100:.1f}%, cap ±0.15σ) → μ_5m={mu_5m * 100:+.4f}%.",
        f"Jangkar VWAP-20 x={params.x_vwap * 100:+.2f}% (κ={params.kappa:g}/hari), "
        f"ekor tebal η={params.tail_eta:.2f}, asimetri turun λ={params.down_asym:.2f}.",
    ]
    if params.distortion_flag:
        notes.append(
            f"Volume USD naik {params.qv_growth:+.1%} tapi volume unit {params.unit_growth:+.1%} "
            "— sinyal drift didiskon 50% (distorsi harga)."
        )
    if params.bias_instab > 55.0:
        notes.append(
            f"Arah harian tidak konsisten (instability {params.bias_instab:.0f}/100) — "
            "drift harian gampang berbalik."
        )
    if f7.p_tail_crash >= 0.15:
        notes.append(
            f"Peringatan tail-risk 7 hari: P(crash < -10%) = {f7.p_tail_crash * 100:.1f}%."
        )

    return DailyBias(
        params=params,
        regime=regime,
        regime_label=meta["label"],
        regime_tone=meta["tone"],
        regime_rank=meta["rank"],
        regime_summary=meta["summary"],
        p_dir_1d=p_dir_1d,
        p_dir_5m=p_dir_5m,
        p_stable_7d=f7.p_stable,
        p_up_7d=f7.p_upside,
        p_down_7d=f7.p_downside,
        p_crash_7d=f7.p_tail_crash,
        exp_ret_7d_pct=f7.expected_return_pct,
        sigma_5m_pct=sigma_5m * 100.0,
        mu_5m_pct=mu_5m * 100.0,
        edge_5m=(mu_5m / sigma_5m) if sigma_5m > EPS else 0.0,
        notes=notes,
    )


# ---------------------------------------------------------------------------#
# Self-test — verifikasi offline tanpa jaringan
# ---------------------------------------------------------------------------#

def _synthetic_daily(n: int = 150, drift: float = 0.004, seed: int = 7) -> list[dict[str, Any]]:
    """Random walk harian deterministik (MT19937 via random.Random).

    taker-buy share dibuat persisten mengikuti regime drift, meniru data asli:
    share harian harian asli itu agregat ribuan trade — halus (±0.02 di sekitar
    level trend), bukan liar per candle. Bear → share ~0.44, bull → ~0.56.
    """
    import random

    rng = random.Random(seed)
    rows = []
    price = 100.0
    t0 = 1_700_000_000_000
    base_share = 0.5 + 0.12 * math.tanh(drift / 0.01)
    for i in range(n):
        z = rng.gauss(0.0, 1.0)
        r = drift + 0.02 * z
        o = price
        c = price * math.exp(r)
        hi = max(o, c) * (1.0 + 0.004 * abs(z))
        lo = min(o, c) * (1.0 - 0.004 * abs(z))
        vol = 1000.0 * (1.0 + 0.3 * abs(z))
        share = min(0.95, max(0.05, base_share + 0.02 * z))
        rows.append(
            {
                "openTime": t0 + i * 86_400_000,
                "closeTime": t0 + i * 86_400_000 + 86_400_000 - 1,
                "open": o, "high": hi, "low": lo, "close": c,
                "volume": vol, "quoteVolume": vol * c, "trades": 500,
                "takerBuyBase": vol * share,
            }
        )
        price = c
    return rows


def selftest() -> None:
    # 1. Solver: mass terkonservasi & PDF non-negatif
    p = estimate_fp_params(_synthetic_daily())
    assert p is not None, "estimasi harian gagal"
    sol = solve_at(p, 1.0, 0.05)
    mass = sum(sol.pdf) * sol.dx
    assert abs(mass - 1.0) < 1e-6, f"mass bocor: {mass}"
    assert all(v >= 0.0 for v in sol.pdf), "PDF negatif"

    # 2. Arah drift: bull → μ>0, bear → μ<0 (invariant jujur — P_dir_1d bisa
    #    saja >0.5 di bear karena jangkar VWAP-20 menarik ke atas, sifat model)
    bull = analyze_daily(_synthetic_daily(drift=0.006))
    bear = analyze_daily(_synthetic_daily(drift=-0.006))
    assert bull is not None and bear is not None
    assert bull.params.mu_flow > 0.001 > bear.params.mu_flow, (
        f"arah drift salah: bull={bull.params.mu_flow:+.5f} bear={bear.params.mu_flow:+.5f}"
    )
    assert bull.mu_5m_pct > 0 > bear.mu_5m_pct
    assert 0.40 < bull.p_dir_1d < 0.60 and 0.40 < bear.p_dir_1d < 0.60, (
        f"P_dir_1d di luar sanity: bull={bull.p_dir_1d:.4f} bear={bear.p_dir_1d:.4f}"
    )
    assert bull.regime in CANDLE_REGIME_META and bear.regime in CANDLE_REGIME_META
    assert 0.0 <= bull.params.bias_instab <= 100.0

    # 3. Rescaling: σ_5m ≈ σ_d·√(5/1440) dalam 1%
    expect = bull.params.sigma_d * math.sqrt(HORIZON_5M_DAYS) * 100.0
    assert abs(bull.sigma_5m_pct - expect) / expect < 0.01

    # 4. Jujur: edge per-5m dari drift harian harusnya kecil sekali (<0.02σ)
    assert abs(bull.edge_5m) < 0.02, f"edge_5m terlalu besar: {bull.edge_5m}"

    # 5. p_dir_5m mendekati 0.5 (drift harian nyaris tak berarti di 5m)
    assert 0.45 < bull.p_dir_5m < 0.60, f"p_dir_5m aneh: {bull.p_dir_5m}"

    print("fp_core selftest OK")
    print(f"  bull: regime={bull.regime} P_dir_1d={bull.p_dir_1d:.4f} "
          f"P_dir_5m={bull.p_dir_5m:.4f} edge_5m={bull.edge_5m:+.4f}")
    print(f"  bear: regime={bear.regime} P_dir_1d={bear.p_dir_1d:.4f} "
          f"P_dir_5m={bear.p_dir_5m:.4f} edge_5m={bear.edge_5m:+.4f}")
    print(f"  σ_d={p.sigma_d * 100:.2f}%/hari → σ_5m={bull.sigma_5m_pct:.3f}%")


if __name__ == "__main__":
    selftest()
