"""config.py — semua konstanta di satu tempat."""

SLOTS_PER_DAY = 288
MINUTES_PER_SLOT = 5

WINDOW_1D = 30
ATR_PERIOD = 14
VWAP_PERIOD = 20

ALPHA = 0.5
MIN_VOL_RATIO = 1.5
MIN_SKEW = 0.2
MIN_PUP = 0.55
MIN_BIAS_INSTAB = 55.0
MAX_ORG_GROWTH = 0.90

FEE = 0.0004
SLIP = 0.0002

BETA_DEFAULT = {
    "intercept": 0.0,
    "skew": 0.9,
    "vol_ratio": 0.6,
    "bias": 0.5,
    "v_rem": 0.3,
}

CACHE_DIR = ".cache"
MAX_KLINES = 1000
