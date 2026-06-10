"""Earnings blackout: no NEW entry in a symbol on its earnings day or on the
trading day immediately before it. Open positions are held through earnings.

Upcoming earnings dates are fetched from yfinance once per day (before market
open) and cached to disk so a same-day restart does not re-fetch.
"""
import json
import os
from datetime import date, datetime, timedelta

import config


def _extract_earnings_dates(ticker) -> list:
    """Pull upcoming earnings dates out of yfinance, tolerating the several
    shapes .calendar has had across versions (dict or DataFrame)."""
    dates = []
    try:
        cal = ticker.calendar
        if isinstance(cal, dict):
            raw = cal.get("Earnings Date") or []
            if not isinstance(raw, (list, tuple)):
                raw = [raw]
            for d in raw:
                if isinstance(d, datetime):
                    dates.append(d.date())
                elif isinstance(d, date):
                    dates.append(d)
        elif cal is not None and hasattr(cal, "loc") and not cal.empty:
            # old DataFrame shape: row "Earnings Date"
            for d in cal.loc["Earnings Date"].tolist():
                dates.append(d.date() if hasattr(d, "date") else d)
    except Exception:
        pass

    if not dates:
        # fallback API: get_earnings_dates returns past + future dates
        try:
            df = ticker.get_earnings_dates(limit=8)
            if df is not None and not df.empty:
                today = date.today()
                for ts in df.index:
                    d = ts.date()
                    if d >= today:
                        dates.append(d)
        except Exception:
            pass
    return dates


def build_blackout_map(symbols: list, prev_trading_day_fn, log_fn=print) -> dict:
    """Return {symbol: [iso date, ...]} of entry-blocked dates: each upcoming
    earnings date plus the trading day immediately before it.

    prev_trading_day_fn(date) -> date is supplied by the bot (Alpaca calendar).
    """
    import yfinance as yf  # imported lazily so the module loads without it

    blackouts = {}
    horizon = date.today() + timedelta(days=30)
    for sym in symbols:
        blocked = set()
        try:
            earn_dates = _extract_earnings_dates(yf.Ticker(sym))
        except Exception as exc:
            log_fn(f"[EARNINGS] WARNING: could not fetch earnings for {sym}: {exc}")
            earn_dates = []
        for d in earn_dates:
            if d > horizon:
                continue
            blocked.add(d)
            try:
                blocked.add(prev_trading_day_fn(d))
            except Exception as exc:
                log_fn(f"[EARNINGS] WARNING: prev trading day lookup failed for {sym} {d}: {exc}")
        blackouts[sym] = sorted(x.isoformat() for x in blocked)
        if blocked:
            log_fn(f"[EARNINGS] {sym} entry blackout dates: {blackouts[sym]}")
    return blackouts


def load_cached_blackouts(for_date: date):
    """Return the cached blackout map if it was built today, else None."""
    if not os.path.exists(config.EARNINGS_CACHE_FILE):
        return None
    try:
        with open(config.EARNINGS_CACHE_FILE, "r", encoding="utf-8") as f:
            cache = json.load(f)
        if cache.get("refreshed") == for_date.isoformat():
            return cache.get("blackouts", {})
    except Exception:
        pass
    return None


def save_cached_blackouts(for_date: date, blackouts: dict) -> None:
    with open(config.EARNINGS_CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump({"refreshed": for_date.isoformat(), "blackouts": blackouts}, f, indent=2)


def is_blacked_out(blackouts: dict, symbol: str, on_date: date) -> bool:
    return on_date.isoformat() in (blackouts or {}).get(symbol, [])
