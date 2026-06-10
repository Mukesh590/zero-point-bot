"""Persistence layer: trades.csv, trades.db (SQLite mirror),
skipped_signals.csv, and the crash-resilience JSON state file.
"""
import csv
import json
import os
import sqlite3
import tempfile

import config

TRADE_COLUMNS = [
    "trade_id", "symbol", "entry_date", "signal_bar_time", "entry_time", "entry_price",
    "rsi_at_signal", "ema9_at_signal", "ema21_at_signal", "signal_score", "num_competing_signals",
    "time_confidence", "bar_range_pct_at_entry",
    "exit_date", "exit_time", "exit_price", "exit_reason",
    "pnl_pct", "pnl_dollars",
    "max_adverse_excursion_pct", "max_favorable_excursion_pct", "touched_040",
    "days_held", "time_in_trade_minutes", "account_equity_after",
]

SKIP_COLUMNS = [
    "timestamp", "symbol", "reason",
    "signal_score", "crossover_strength", "rsi_quality", "volume_ratio",
    "rsi_at_signal", "ema9_at_signal", "ema21_at_signal",
    "time_confidence", "bar_range_pct", "note",
]


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------
def _append_csv(path: str, columns: list, row: dict) -> None:
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow({c: row.get(c, "") for c in columns})


def append_trade(row: dict) -> None:
    """Append a closed trade to trades.csv and mirror it to trades.db."""
    _append_csv(config.TRADES_CSV, TRADE_COLUMNS, row)
    _insert_trade_sqlite(row)


def append_skip(row: dict) -> None:
    """Append a skipped signal to skipped_signals.csv."""
    _append_csv(config.SKIPPED_CSV, SKIP_COLUMNS, row)


# ---------------------------------------------------------------------------
# SQLite mirror
# ---------------------------------------------------------------------------
_CREATE_TRADES_SQL = """
CREATE TABLE IF NOT EXISTS trades (
    trade_id INTEGER PRIMARY KEY,
    symbol TEXT, entry_date TEXT, signal_bar_time TEXT, entry_time TEXT,
    entry_price REAL,
    rsi_at_signal REAL, ema9_at_signal REAL, ema21_at_signal REAL,
    signal_score REAL, num_competing_signals INTEGER,
    time_confidence REAL, bar_range_pct_at_entry REAL,
    exit_date TEXT, exit_time TEXT, exit_price REAL, exit_reason TEXT,
    pnl_pct REAL, pnl_dollars REAL,
    max_adverse_excursion_pct REAL, max_favorable_excursion_pct REAL,
    touched_040 INTEGER,
    days_held INTEGER, time_in_trade_minutes REAL, account_equity_after REAL
)
"""


def _insert_trade_sqlite(row: dict) -> None:
    conn = sqlite3.connect(config.TRADES_DB)
    try:
        conn.execute(_CREATE_TRADES_SQL)
        placeholders = ", ".join("?" for _ in TRADE_COLUMNS)
        cols = ", ".join(TRADE_COLUMNS)
        values = [row.get(c) for c in TRADE_COLUMNS]
        # store the boolean as 0/1
        idx = TRADE_COLUMNS.index("touched_040")
        values[idx] = 1 if row.get("touched_040") else 0
        conn.execute(f"INSERT OR REPLACE INTO trades ({cols}) VALUES ({placeholders})", values)
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# JSON state file (crash/restart resilience)
# ---------------------------------------------------------------------------
DEFAULT_STATE = {
    "next_trade_id": 1,
    # While a position is open this holds entry metadata plus the running
    # MAE/MFE extremes so they survive restarts. None when flat.
    "open_trade": None,
}


def load_state() -> dict:
    if not os.path.exists(config.STATE_FILE):
        return dict(DEFAULT_STATE)
    with open(config.STATE_FILE, "r", encoding="utf-8") as f:
        state = json.load(f)
    for key, val in DEFAULT_STATE.items():
        state.setdefault(key, val)
    return state


def save_state(state: dict) -> None:
    """Atomic-ish write: dump to a temp file then replace."""
    fd, tmp_path = tempfile.mkstemp(dir=".", prefix="state_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, default=str)
        os.replace(tmp_path, config.STATE_FILE)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise
