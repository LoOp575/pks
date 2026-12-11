# fp5m — tool trade crypto fixed 5 menit, acuan candle 1 hari

Tool CLI: sinyal **LONG/SHORT/FLAT** untuk trade **fixed 5 menit** (masuk →
tutup tepat 5 menit kemudian) di crypto (Binance spot/futures). Rumus
acuannya diambil dari **[LoOp575/cyt](https://github.com/LoOp575/cyt)**
(`backend/fokker_planck.py`) — Fokker–Planck 1D Itô yang dijalankan dari
**candle 1 hari**; entry 5 menit-nya ditemukan oleh **trigger dari candle
5 menit**. Sinyal hanya keluar kalau keduanya sejajar.

> Research tool, bukan nasihat keuangan. Mapping OHLCV → (μ, D) tetap
> heuristik — wajib backtest sebelum dipakai duit sungguhan.

## Menjawab pertanyaan awal: "acuan 1 day, tradenya 5 menit — masuk akal?"

**Langsung pakai rumus 1D sebagai pemicu entry 5m: TIDAK masuk akal.**
Angkanya (model cyt dengan rumus rescale yang benar):

```
σ(t) = σ_d·√t        μ(t) = μ_d·t          (t dalam hari; 5 menit = 5/1440)
```

- Drift harian di-cap model di ±0.15·σ_d → edge per 5 menit
  `μ_5m/σ_5m = 0.15·√(5/1440) ≈ 0.0088σ` → **P(naik 5m) ≈ 50,4%**, nyaris
  koin. Diuji di `fp_core.py`: `edge_5m ≈ ±0.005σ`, `P_dir_5m ≈ 0.50`.
- Biaya taker round-trip `2·(0.04% + 0.02%) = 0.12%`, sedangkan rata-rata
  |gerak| per 5 menit ≈ `0.8·σ_5m` — untuk BTC (`σ_d≈2%` → `σ_5m≈0.12%`)
  itu ≈ **0.096% < 0.12%** → *break-even win rate > 100%*, mustahil untung
  bahkan dengan arah sempurna. Simbol dengan vol harian ≥4% (alt) atau
  biaya maker baru mungkin lolos.

**Sebagai filter arah/kualitas 1D + trigger 5m: MASUK AKAL** — pola klasik
HTF-bias + LTF-trigger. Itu yang diimplementasikan:

1. **Acuan 1D (rumus cyt)** → regime (Akumulasi/Condong Turun/Tail-risk/dll),
   drift μ, difusi σ, P(1 hari ke atas), stabilitas arah, gate euforia.
2. **Trigger 5M** → skew 20 bar, momentum 30 menit, RVOL (partisipasi),
   taker-buy imbalance 1 jam, posisi harga terhadap VWAP-20.
3. **Konsensus** → `P_final = 0.5·P_dir_1d + 0.5·P_trigger` harus ≥ 0.55
   (LONG) / ≤ 0.45 (SHORT), searah dengan tone regime, plus semua gate.
4. **Fixed 5 menit** → entry di open bar 5m berikutnya, exit di close bar
   itu juga (tepat +5 menit). Tanpa TP/SL.

## Cara pakai

```bash
# sinyal live sekarang (butuh internet ke Binance)
python3 fp5m.py signal BTCUSDT
python3 fp5m.py signal ETHUSDT --market futures

# backtest walk-forward (tanpa lookahead: bias 1D dari candle tertutup saja,
# trigger dari bar tertutup)
python3 fp5m.py backtest BTCUSDT --days 14
python3 fp5m.py backtest SOLUSDT --days 30 --market futures --fee 0.0002

# mode entry: pullback (default) vs chase (mode lama, kejar spike)
python3 fp5m.py backtest BTCUSDT --days 30               # pullback: tunggu retest VWAP
python3 fp5m.py backtest BTCUSDT --days 30 --entry chase # A/B pembanding

# uji per sisi (diagnostik: sisi mana yang bawa edge) + biaya maker
python3 fp5m.py backtest BTCUSDT --days 60 --side short --fee 0.0002 --slip 0.0001
python3 fp5m.py backtest BTCUSDT --days 60 --side long  --fee 0.0002 --slip 0.0001

# durasi hold lebih panjang — biaya per-menit turun, break-even win rate turun:
#   hold 5m ≈ 68% · 15m ≈ 60% · 30m ≈ 57% · 60m ≈ 55% (BTC, fee maker)
python3 fp5m.py backtest BTCUSDT --days 60 --hold 30 --fee 0.0002 --slip 0.0001
python3 fp5m.py backtest BTCUSDT --days 60 --hold 60 --fee 0.0002 --slip 0.0001

# ── Dashboard analisis (web, stdlib only — tanpa pip install) ──────────────
python3 dashboard.py --port 8080        # buka http://<ip-vps>:8080
python3 dashboard.py --demo --port 8080 # paksa data sintetis (uji UI tanpa internet)
python3 dashboard.py --selftest         # uji payload API

# Isi dashboard: kartu sinyal (eksekusi manual) · chart 5m + VWAP-20 & chart 1d ·
# panel bias 1D (regime/zona/gate) · panel trigger 5M · runner backtest inline ·
# scanner multi-coin (klik "Scan sekarang": watchlist → verdict per koin,
# yang LONG/SHORT diurutkan terkuat di atas lengkap dengan titik entrynya).
# Auto-scan tiap 10 menit (checkbox 🔔): scan berkala otomatis + bunyi dua
# nada, banner merah, dan judul tab berubah saat ada koin SIAP ENTRY baru.
# Endpoint: GET /api/scan?symbols=BTCUSDT,ETHUSDT,... (maks 30 koin).
# Dashboard = market FUTURES semua (spot dihapus dari API/UI); spot tetap
# ada di CLI analisis lewat --market spot.
# Tombol "🌐 SEMUA koin": scan seluruh pasangan USDT di Binance (exchangeInfo,
# stablecoin/fiat dikecualikan) — job di background, progres real-time
# (GET /api/scan/start lalu GET /api/scan/status tiap 1,5 dtk),
# ±99 bar/koin (ringan, aman rate-limit), retry otomatis saat 429.

# ── LQ-SHORT HUNTER "Pump-Fade" (rumus gt + racikan) — koin pump → short ──
# Panel "🦅 LQ-SHORT HUNTER" di dashboard, JALAN OTOMATIS (auto 15 mnt SEMUA
# futures, langsung saat halaman dibuka). Racikan:
#   GERBANG : Pump = 0.6·tanh(ret24/5%)⁺ + 0.4·tanh(ext-VWAP20j/4%)⁺ ≥ 0.55
#             ATAU funding ≥0.03%/interval ∧ Pump ≥0.35 (koin nggak pump = nggak dihitung)
#   L       = 0.40·SpotFlow + 0.25·OIFlow + 0.35·Magnet(proxy: funding + LS-ratio)
#   muAdj   = mu_6j + λ·L − κ·Pump (κ=0.0015; mu 6j biar nggak kebawa euforia pump)
#   MC GBM 1500 jalur → P_turun/P_TP/P_SL, EV = P_TP·Gain − P_SL·Loss
#   SIAP SHORT = Gerbang ∧ L<0 ∧ P_turun≥55% ∧ EV>0
#   KARTU TITIK SHORT: JUAL pasar/limit ≥ VWAP20 · batal close > high24 · acuan +horizon
# Market FUTURES (data OI/funding/LS-ratio hanya di sana). Endpoint:
# GET /api/lq/start?symbols=…|all&tp&sl&t&lam lalu GET /api/lq/status.
# Log SIAP SHORT → .cache/lq_signals.jsonl.
# CLI: python3 lq_core.py BTCUSDT --tp 1.5 --sl 1.0 -t 8   (|--selftest|--demo)
# Data: Binance public API gratis; bila live gagal → badge SYNTHETIC (data
# simulasi berlabel, bukan harga asli — tidak pernah pura-pura live).

# ── DEMO DESK — akun kertas $1.100 (simulasi, BUKAN uang/eksekusi sungguhan) ──
# Panel "📊 DEMO TRADE": semua sinyal scanner, LQ-Hunter & Short LQ dijalankan
# sebagai trading kertas — tanpa order beneran, tanpa koneksi exchange.
#   AKUN  : modal $1.100 ($100 + tambahan $1.000) (Reset kapan aja)
#           · notional tetap $10/trade · TANPA batas posisi
#           · leverage 1x (tanpa likuidasi/funding) ·
#           fee round-trip 0.06% dipotong saat close · cooldown 30 mnt/koin.
#   fp5m  : entry LIMIT di VWAP (retest) → hangus (LIMIT-BATAL) bila tak kena
#           s/d +30 mnt · exit STRUKTUR (exits.py): TP di resistance / SL di
#           support (pivot terkonfirmasi + pagar ATR) + tekanan
#           + cadangan momentum mati 20 mnt.
#   gt/LQ : entry MARKET saat verdict SIAP SHORT → TP 1.5% / SL 1.0%
#           (parameter tetap · 0 = auto ATR opsional) · horizon 8 jam.
#   short : entry MARKET saat verdict SIAP SHORT (menu Short LQ) →
#           TP/SL dari form (default 5%/3%) · horizon 7 hari → HORIZON.
# Engine : tick tiap 30 detik · toggle auto + Reset di panel ·
#           state di .cache/paper_account.json ·
#           GET /api/paper | ?action=reset | ?action=auto&value=0|1
# Filter : scanner hanya LONG/SHORT (+ERROR), LQ hanya gate✓/SIAP/ERROR —
#           centang checkbox "semua" kalau mau lihat tampilan penuh.
# Jujur   : ini pengukur AKURASI tool (menang/kalah idealnya sama dengan
#           eksekusi manual kamu) — bukan jaminan profit.

## Exit struktur (exits.py) — TP di resistance, SL di support

Exit berbasis menit bikin "squeeze" (keluar buta). Rumusnya (diskusi user):

- **ATR14 (5m)** = volatilitas terkini → semua level ikut ke sana
- **level** = pivot terkonfirmasi (butuh k bar di kanan → no repaint;
  prominence ≥0.5·ATR): resistance = pivot-high, support = pivot-low
- **SL** = support terdekat di bawah (LONG) / resistance di atas (SHORT),
  di pagar ATR: maksimal `entry ∓ 1.5·ATR` (tanpa pivot → ATR penuh)
- **TP** = resistance terdekat di atas (LONG) / support di bawah (SHORT),
  di pagar `entry ± 2·ATR`, floor `± 0.5·ATR`; tanpa pivot → swing 8 jam
- **tekanan** (keluar cepat sebelum SL): 2 close di luar pita
  `VWAP ∓ 0.3·ATR` selama ≥5 menit, atau taker-sell ≥55% pada bar terakhir
- **pra-dump** (LONG): jejak pasar SEBELUM kabar — pump (ret24/ext) +
  taker-buy climax → D ≥ 0.6 percepat TP · D ≥ 0.85 market exit.
  (jujur: API gratis tidak bisa baca berita — yang dibaca jejak pra-dump-nya)
- **cadangan momentum mati**: ≥20 menit belum bergeser ≥0.5·ATR → keluar datar
- **LQ (opsional)**: auto `TP = 2·ATR/s0` · `SL = 1.5·ATR/s0` bila param
  diisi 0 — **default gt tetap TP 1.5% / SL 1.0%** (keputusan user)

Dipakai di kartu scanner (TP/SL + badge pra-dump/tekanan) dan Demo Desk;
LQ memakai parameter tetap (auto = opsional lewat param 0).
Selftest: `python3 exits.py --selftest`

## Short LQ (short_lq.py) — Monte Carlo short engine (LoOp575/Short)

Port Python stdlib dari `monteCarlo.js` (github.com/LoOp575/Short) → panel
**Short LQ** di dashboard:

- **Pipeline** (persis source): input → repair level → magnet likuiditas →
  liquidity pressure `L = 0.4·spot + 0.3·oi + 0.3·magnet` → `mu_adj = mu + λ·L`
  → MC GBM (50.000 jalur default) → probabilitas → score → status
- **score** = `0.4·P_down + 0.3·P_TP + 0.2·clamp(EV%) − 0.1·P_SL`
- **Status** (angka persis source, tidak diubah):
  `P_SL > 45%` → **DANGER** · `score ≥ 0,70 ∧ EV > 0` → **SIAP SHORT** ·
  `score ≥ 0,55` → **WATCH** · selain itu **NO SHORT**
  (WATCH menu juga menangkap koin sedang pump — gerbang gt)
- **Input**: mu = return 24 jam annualized · sigma = σ jam × √8760 ·
  TP/SL manual (default **5% / 3%**, range 0,1–50%) · horizon default 7 hari
- **Data**: bahan mentah `lq_core.fetch_raw` (klines 1h×168, OI, funding,
  L/S) · magnet likuidasi = **PROXY** (funding + L/S — cluster asli berbayar)
- **Demo Desk**: SIAP SHORT → posisi kertas `source: "short"` ($10/trade ·
  TP/SL dari form · tutup HORIZON di horizon hari) · auto scan tiap 15 mnt
- Selftest: `python3 short_lq.py --selftest` (MC 50k ≈ 23 ms/koin)

# offline (tanpa internet)
python3 fp5m.py backtest --synthetic --days 7
python3 fp5m.py selftest
python3 main.py BTCUSDT 1d 30        # viewer data (lama, tetap ada)
```

Exit code: `0` ok (termasuk verdict FLAT), `2` data gagal.

## Lapisan

| File | Isi |
|---|---|
| `fp_core.py` | Rumus FP dari cyt (di-vendor): solver Chang–Cooper, estimasi μ/D, regime, **rescale 1D→5m**, `P_dir` |
| `sig5m.py`  | Fitur trigger 5M, gerbang (config), konsensus ALPHA, laporan |
| `fp5m.py`   | CLI: `signal` · `backtest` · `selftest` |
| `data.py`   | Klines Binance asli: fallback host (com→vision→us, fapi), pagination 1000 bar, anti-lookahead |
| `config.py` | Semua knob (lihat tabel bawah) |

## Mode entry (hasil pengujian nyata)

Backtest data asli 30–60 hari (BTC spot/futures + ETH) dengan mode **chase**
(kejar spike): **4/4 run gross minus** — win rate 31–48%, semua di bawah
baseline; LONG ngejar RVOL spike paling toxic (BTC futures long cuma 36.7%).
Kesimpulan: masuk tepat setelah spike = beli di top, kena mean-revert 5m.

Makanya default sekarang **pullback**: setup tetap butuh RVOL + arah 1D sejajar,
tapi entry **nunggu harga retest VWAP-20** dulu (maks 6 bar / 30 menit), batal
kalau close tembus VWAP ± 1 ATR (breakdown) atau waktunya habis. Setup yang
harganya nggak pernah balik = memang nggak layak kejar.

## Cara kerja backtest (jujur)

- Bias 1D dihitung **sekali per hari** hanya dari candle harian yang sudah
  **tertutup** (sama seperti yang bisa lo lihat waktu itu juga).
- Entry: mode `pullback` → cari retest VWAP di bar i+1..i+6 lalu entry open
  bar setelahnya; mode `chase` → open bar berikutnya langsung. Exit tetap
  fixed close bar yang sama (+5 menit). Setup kedaluwarsa/batal ikut dilaporkan.
- Win rate gross vs **net** (sudah dipotong `2·(FEE+SLIP)`) dilaporkan
  terpisah, plus baseline *always-LONG* di periode yang sama sebagai pembanding.
- Verdict otomatis: `MASUK AKAL` (net +) / `EDGE ADA tapi habis biaya` /
  `TIDAK MASUK AKAL` (gross −), plus peringatan bila break-even > 100%.

## Knob (`config.py`)

| Konstanta | Default | Arti di tool ini |
|---|---|---|
| `WINDOW_1D` | 30 | jendela estimasi μ/D harian (ikut cyt) |
| `ALPHA` | 0.5 | bobot blend: `P_final = ALPHA·P_dir_1d + (1−ALPHA)·P_trigger` |
| `MIN_PUP` | 0.55 | ambang `P_final` (LONG ≥ 0.55 · SHORT ≤ 0.45) |
| `MIN_SKEW` | 0.2 | skew 5m searah minimal |
| `MIN_VOL_RATIO` | 1.5 | RVOL (3 bar vs 20 sebelumnya) minimal |
| `MIN_BIAS_INSTAB` | 55 | maksimum ketidakstabilan arah 10 hari terakhir (0–100) |
| `MAX_ORG_GROWTH` | 0.90 | `sat(unit_growth)` — jenuh = euforia/blow-off, batalkan |
| `VWAP_PERIOD` | 20 | VWAP 5m — harga harus di sisi yang benar |
| `ATR_PERIOD` | 14 | ATR 5m (konteks ukuran getaran di laporan) |
| `BETA_DEFAULT` | — | bobot logistic trigger: `0.9·skew + 0.6·vol·sign(mom) + 0.5·bias + 0.3·taker` |
| `FEE` / `SLIP` | 0.0004 / 0.0002 | satu sisi; round-trip = `2·(FEE+SLIP)` = 0.12% (override via `--fee/--slip`) |

## Keterbatasan

- Model cyt memakai anchor mean-reversion VWAP-20 (κ=0.03/hari): di tren
  ekstrem, `P_dir_1d` bisa bergerak berlawanan arah tren — karena itu gerbang
  **tone regime** (long/neutral/avoid/watch) ikut memblokir arah, dan
  `P_dir_1d` hanya jadi *tilt* lemah, bukan keputusan tunggal.
- Sudah diuji offline (`selftest`) tapi **belum** di-backtest data asli dari
  mesin ini (jaringan sandbox tidak menembus Binance) — jalankan
  `python3 fp5m.py backtest <SYMBOL> --days 30` di mesin lo sendiri.
