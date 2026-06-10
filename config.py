"""Central configuration for the paper-trading bot.

All strategy constants live here so the trading logic in bot.py stays readable.
"""
from datetime import date, time

# ---------------------------------------------------------------------------
# Universe (10 symbols, long only, one open position at a time across all)
# ---------------------------------------------------------------------------
SYMBOLS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "JPM", "V", "UNH"]

# ---------------------------------------------------------------------------
# Signal parameters (computed on 15-minute regular-hours bars)
# ---------------------------------------------------------------------------
EMA_FAST = 9
EMA_SLOW = 21
RSI_PERIOD = 14
RSI_MIN = 45.0          # inclusive
RSI_MAX = 65.0          # inclusive

# Minimum number of RTH 15-min bars required before indicators are trusted.
# EMA(21) and Wilder RSI(14) need warm-up; 40 bars (~1.5 trading days) is enough.
MIN_BARS_REQUIRED = 40

# Signal window: the signal bar must OPEN at/after 9:45 ET (i.e. the 9:30-9:45
# opening bar is skipped) and CLOSE at/before 3:30 PM ET. There is no other
# hard time cutoff — late-day viability is governed by the time-confidence check.
SIGNAL_FIRST_BAR_OPEN = time(9, 45)
SIGNAL_LAST_BAR_CLOSE = time(15, 30)

# ---------------------------------------------------------------------------
# Signal strength scoring weights
# ---------------------------------------------------------------------------
W_CROSSOVER = 0.50
W_RSI_QUALITY = 0.25
W_VOLUME = 0.25
VOLUME_AVG_BARS = 20    # signal-bar volume vs average of trailing 20 bars

# ---------------------------------------------------------------------------
# Take profit / time-confidence
# ---------------------------------------------------------------------------
TP_PCT = 0.0048         # +0.48% GTC limit sell — the ONLY exit
TOUCH_PCT = 0.0040      # for the touched_040 boolean
RANGE_BARS = 20         # bars averaged for bar_range_pct
SAFETY_FACTOR = 1.5     # bars_needed = (TP_PCT / bar_range_pct) * SAFETY_FACTOR

# ---------------------------------------------------------------------------
# News blackout
# ---------------------------------------------------------------------------
# FOMC decision days (rate announcement day, i.e. the SECOND day of each
# two-day meeting). No new entries in ANY symbol on these dates.
# *** UPDATE THIS LIST ANNUALLY — these are the 2026 scheduled meetings. ***
FOMC_DECISION_DAYS = [
    date(2026, 1, 28),
    date(2026, 3, 18),
    date(2026, 4, 29),
    date(2026, 6, 17),
    date(2026, 7, 29),
    date(2026, 9, 16),
    date(2026, 10, 28),
    date(2026, 12, 9),
]

# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
TRADES_CSV = "trades.csv"
TRADES_DB = "trades.db"
SKIPPED_CSV = "skipped_signals.csv"
STATE_FILE = "bot_state.json"
EARNINGS_CACHE_FILE = "earnings_cache.json"

# ---------------------------------------------------------------------------
# Operational tuning
# ---------------------------------------------------------------------------
BAR_FETCH_DELAY_SEC = 20    # wait this long after a 15-min boundary before
                            # fetching, so the just-closed bar is available
POLL_SLEEP_SEC = 5          # main loop tick
MAE_POLL_SEC = 60           # 1-min extreme tracking cadence while in a position
FILL_TIMEOUT_SEC = 120      # max wait for the entry market order to fill
