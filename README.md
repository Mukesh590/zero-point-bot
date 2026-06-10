# Zero-Point Bot — Alpaca Paper-Trading Data-Collection Experiment

A long-only, fully-automated paper-trading bot that enters on fresh 15-minute
EMA(9)/EMA(21) crossovers (RSI-filtered, strength-scored, runway-gated) and
exits **only** via a GTC take-profit limit at **+0.48%**. There is **no stop
loss, no end-of-day close, and no time-based exit** — positions are held
overnight, over weekends, multi-day or multi-week until the TP fills. This is
intentional: the point of the experiment is the data in `trades.csv`.

> **PAPER ACCOUNT ONLY.** The bot hardcodes `paper=True`. Do not point it at
> a live account.

---

## 1. Setup

Requires Python 3.10+ (uses `zoneinfo`).

```bash
pip install -r requirements.txt
```

Dependencies: `alpaca-py` (trading + market data), `pandas` (indicator math),
`python-dotenv` (.env loading), `yfinance` (earnings dates).

### .env format

Copy `.env.example` to `.env` and fill in your **paper** API keys:

```
ALPACA_API_KEY=PK...
ALPACA_SECRET_KEY=...
ALPACA_DATA_FEED=iex     # "iex" (free, default) or "sip" (paid subscription)
```

---

## 2. Running

Start the bot (leave it running; it sleeps outside market hours):

```bash
python bot.py
```

Run the summary any time, in a second terminal:

```bash
python daily_summary.py
```

### Crash / restart resilience

All open-trade metadata and the running MAE/MFE extremes are persisted to
`bot_state.json` after every update. On startup the bot:

- finds any open position and its open GTC TP order on Alpaca and resumes
  tracking it;
- if the TP filled while the bot was offline, it recovers the fill from the
  order history, backfills MAE/MFE over the downtime (1-min bars + daily bar
  lows/highs), logs the closed trade, and resumes scanning;
- if a TP order is ever missing or canceled externally, it re-places it
  (the TP must always exist — it is the only exit);
- it only ever adopts positions whose symbol is in the 10-symbol universe
  **and** whose asset class is `us_equity`. Anything else on the account
  (options contracts, other bots' positions, manual trades in other symbols)
  is logged as `FOREIGN_POSITION` and never touched — safe to share the
  paper account.

You can stop and restart the bot at any time without losing data.

---

## 3. Strategy rules (as implemented)

- **Universe:** AAPL, MSFT, NVDA, GOOGL, AMZN, META, TSLA, JPM, V, UNH.
- **One open position at a time, total**, across all symbols. The moment a
  position closes, scanning resumes — re-entry the same day is allowed.
- **Sizing:** 100% of available cash on every entry, fractional shares,
  full compounding.
- **Entry signal** (on the just-closed 15-min RTH bar, US/Eastern):
  - fresh crossover: previous bar EMA9 ≤ EMA21 **and** current bar EMA9 > EMA21;
  - RSI(14, Wilder) between 45 and 65 inclusive;
  - bot is flat; symbol not in a news blackout;
  - signal bar opens at/after 9:45 ET (the 9:30–9:45 opening bar is skipped)
    and closes at/before 3:30 PM ET. No other hard time cutoff — late-day
    viability is governed by the time-confidence check.
- **Scoring** (when several symbols qualify on the same bar):
  `score = 0.50·crossover_strength + 0.25·rsi_quality + 0.25·volume_ratio`,
  where crossover_strength = (EMA9−EMA21)/EMA21 and volume_ratio =
  bar volume / 20-bar average, both min-max normalized across the candidates
  (a lone qualifier normalizes to 1.0), and
  rsi_quality = 1 − |RSI−55|/10 clamped to [0, 1]. Highest score enters;
  the rest are logged as `LOWER_SCORE`.
- **Time-confidence gate** (entries only — never touches an open position):
  - `bar_range_pct` = mean of (high−low)/close over the last 20 bars;
  - `bars_needed = (0.0048 / bar_range_pct) × 1.5`;
  - `bars_remaining` = minutes from intended entry to the session close
    (4:00 PM ET, or the actual early close on half days) ÷ 15;
  - enter only if `time_confidence = bars_remaining / bars_needed ≥ 1.0`,
    otherwise log `INSUFFICIENT_RUNWAY`. Fewer than 20 bars or zero range →
    `INSUFFICIENT_DATA`.
- **Execution:** market order at the open of the next 15-min bar for 100% of
  cash; immediately after the fill, a GTC limit sell at
  `fill × 1.0048` (rounded **up** to the cent so the fill is never below
  +0.48%).
- **News blackout (entries only):**
  - no entry in a symbol on its earnings day or the trading day immediately
    before (earnings dates fetched from yfinance, refreshed daily before the
    open, cached in `earnings_cache.json`);
  - no entries in **any** symbol on FOMC decision days
    (hardcoded for 2026 in `config.py` — **update annually**).

---

## 4. Output files & how to read every column

### `trades.csv` (mirrored to SQLite `trades.db`, table `trades`)

One row per **closed** trade.

| Column | Meaning |
|---|---|
| `trade_id` | Sequential integer ID, persisted across restarts. |
| `symbol` | Ticker traded. |
| `entry_date` | ET calendar date of the entry fill. |
| `signal_bar_time` | ET **open** time of the 15-min signal bar (the bar the crossover occurred on; entry happened at this bar's close + next bar's open). |
| `entry_time` | ET timestamp of the entry market-order fill. |
| `entry_price` | Average fill price of the entry. |
| `rsi_at_signal` | RSI(14) on the signal bar. |
| `ema9_at_signal` / `ema21_at_signal` | EMA values on the signal bar. |
| `signal_score` | Composite strength score (0–1) that won the bar. |
| `num_competing_signals` | How many symbols qualified on that bar after blackout filtering (1 = lone qualifier). |
| `time_confidence` | `bars_remaining / bars_needed` at entry (≥ 1.0 by construction). |
| `bar_range_pct_at_entry` | 20-bar average of (high−low)/close used in the runway check. E.g. 0.0032 = 0.32% average bar range. |
| `exit_date` / `exit_time` | ET date/timestamp of the TP fill. |
| `exit_price` | TP fill price. |
| `exit_reason` | Always `TP_HIT` — it is the only exit. |
| `pnl_pct` | (exit/entry − 1) × 100. ~+0.48 by design (can be slightly higher on a favorable fill). |
| `pnl_dollars` | (exit − entry) × shares. |
| `max_adverse_excursion_pct` | Lowest price seen at **any** point while open, vs entry, in %. Tracked from 1-min bars during market hours and daily-bar lows for overnight/weekend gaps. Negative = drawdown below entry. This is the key risk column: it shows what the "no stop loss" rule actually endured. |
| `max_favorable_excursion_pct` | Highest price seen while open, vs entry, in %. |
| `touched_040` | True if price ever reached entry × 1.0040 before exit — how often a slightly tighter TP would have filled. |
| `days_held` | Calendar days between entry and exit dates. |
| `time_in_trade_minutes` | **Market** minutes only (regular sessions) between entry and exit. |
| `account_equity_after` | Paper-account equity right after the exit — the compounding curve. |

### `skipped_signals.csv`

One row per qualifying-but-not-entered signal (and runway/data failures).

| Column | Meaning |
|---|---|
| `timestamp` | ET time the skip was logged. |
| `symbol` | Ticker. |
| `reason` | `LOWER_SCORE` (lost the score contest), `EARNINGS_BLACKOUT`, `FOMC_BLACKOUT`, `POSITION_OPEN` (a position was already open), `INSUFFICIENT_RUNWAY` (time_confidence < 1.0), `INSUFFICIENT_DATA` (< 20 bars or zero range), `FOREIGN_POSITION` (a non-universe or non-equity position found on the account at startup — logged, never touched). |
| `signal_score`, `crossover_strength`, `rsi_quality`, `volume_ratio` | Score components, when the candidate reached scoring. |
| `rsi_at_signal`, `ema9_at_signal`, `ema21_at_signal` | Indicator values on the signal bar. |
| `time_confidence`, `bar_range_pct` | Filled for runway-check skips. |
| `note` | Extra context, e.g. which symbol it lost to. |

### Other files

- `bot_state.json` — live state (open trade metadata, running MAE/MFE
  extremes, next trade ID). Do not edit while the bot runs.
- `earnings_cache.json` — today's earnings-blackout map.

---

## 5. Console output

- `[HEARTBEAT]` — every completed 15-min bar: position status, symbols
  scanned, qualifier count.
- `[SIGNAL]` — each qualifying symbol with its full score breakdown.
- `[TIME-CONFIDENCE]` — PASS/FAIL with the ratio and bar_range_pct.
- `[ENTRY]` / `[TP]` — order placement, fill price, TP price.
- `[EXIT]` — TP fill with P&L, MAE/MFE, days held, new equity.
- `[SKIP]` — every skipped signal with its reason.
- `[EARNINGS]` / `[DAY]` / `[STARTUP]` — daily refresh, session info,
  restart reconciliation.

---

## 6. Notes & caveats

- **Data feed:** the free `iex` feed is used by default. IEX volume is a
  subset of consolidated volume; bars are still suitable for these
  highly-liquid names. If you have an Algo Trader Plus subscription, set
  `ALPACA_DATA_FEED=sip`.
- **Fractional + GTC:** the TP is placed as a GTC limit sell on a fractional
  quantity. If Alpaca ever rejects that combination on your account, the bot
  logs the error and retries every poll cycle — check the console if a
  position appears to be missing its TP.
- **FOMC dates** in `config.py` are the 2026 schedule. Update them every
  January.
- The bot never trades outside the Alpaca market calendar (holidays and
  early closes are handled automatically; on half days the early close time
  replaces 4:00 PM in the time-confidence formula).
