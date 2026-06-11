#!/usr/bin/env python3
"""Automated paper-trading bot (Alpaca paper account, data-collection experiment).

Strategy summary (see README.md for full details):
  - Universe: 10 large caps. Long only. ONE open position at a time, total.
  - Entry: fresh EMA(9)/EMA(21) crossover on a just-closed 15-min bar with
    RSI(14) in [45, 65], scored against competing signals, then gated by a
    time-confidence runway check. 100% of available cash, fractional shares.
  - Exit: a single GTC limit sell at entry * 1.0048. Nothing else. No stop
    loss, no end-of-day close, no time-out. Positions can be held for days
    or weeks until the TP fills. This is intentional.
  - Every closed trade and every skipped signal is logged (CSV + SQLite).
"""
import math
import sys
import time as time_mod
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
from dotenv import load_dotenv

import config
import earnings
import persistence
from indicators import ema, rsi_wilder

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import (
    GetCalendarRequest,
    GetOrdersRequest,
    LimitOrderRequest,
    MarketOrderRequest,
)
from alpaca.trading.enums import (
    AssetClass,
    OrderSide,
    OrderStatus,
    QueryOrderStatus,
    TimeInForce,
)
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.enums import DataFeed

ET = ZoneInfo("America/New_York")

TERMINAL_FILL = (OrderStatus.FILLED,)
TERMINAL_DEAD = (OrderStatus.CANCELED, OrderStatus.EXPIRED, OrderStatus.REJECTED)


def now_et() -> datetime:
    return datetime.now(tz=ET)


def log(msg: str) -> None:
    """Timestamped console line. All session logic is US/Eastern."""
    print(f"{now_et().strftime('%Y-%m-%d %H:%M:%S %Z')} | {msg}", flush=True)


def floor_quarter(dt: datetime) -> datetime:
    """Most recent 15-minute boundary at or before dt."""
    return dt.replace(minute=(dt.minute // 15) * 15, second=0, microsecond=0)


class Bot:
    def __init__(self):
        import os
        load_dotenv()
        api_key = os.getenv("ALPACA_API_KEY")
        secret_key = os.getenv("ALPACA_SECRET_KEY")
        if not api_key or not secret_key:
            sys.exit("ERROR: set ALPACA_API_KEY and ALPACA_SECRET_KEY in .env (see .env.example)")

        feed_name = (os.getenv("ALPACA_DATA_FEED") or "iex").lower()
        self.feed = DataFeed.SIP if feed_name == "sip" else DataFeed.IEX

        self.trading = TradingClient(api_key, secret_key, paper=True)
        self.data = StockHistoricalDataClient(api_key, secret_key)

        self.state = persistence.load_state()
        self.blackouts = {}          # symbol -> [iso dates] (earnings blackout)
        self._calendar_cache = {}    # (start_iso, end_iso) -> list[Calendar]
        self._last_extremes_check = None

    # ------------------------------------------------------------------
    # Calendar helpers (Alpaca market calendar -- holidays, half days)
    # ------------------------------------------------------------------
    def get_calendar(self, start: date, end: date) -> list:
        key = (start.isoformat(), end.isoformat())
        if key not in self._calendar_cache:
            self._calendar_cache[key] = self.trading.get_calendar(
                GetCalendarRequest(start=start, end=end)
            )
        return self._calendar_cache[key]

    @staticmethod
    def _localize(dt: datetime) -> datetime:
        """Alpaca calendar open/close datetimes are naive Eastern times."""
        return dt.replace(tzinfo=ET) if dt.tzinfo is None else dt.astimezone(ET)

    def session_for(self, d: date):
        """Return (open_dt, close_dt) in ET for trading day d, or None."""
        for cal in self.get_calendar(d, d):
            if cal.date == d:
                return self._localize(cal.open), self._localize(cal.close)
        return None

    def prev_trading_day(self, d: date) -> date:
        cals = self.get_calendar(d - timedelta(days=10), d)
        days = [c.date for c in cals if c.date < d]
        if not days:
            raise RuntimeError(f"no trading day found before {d}")
        return days[-1]

    def market_minutes_between(self, start_dt: datetime, end_dt: datetime) -> float:
        """Regular-session minutes overlapping [start_dt, end_dt]."""
        if end_dt <= start_dt:
            return 0.0
        total = 0.0
        for cal in self.get_calendar(start_dt.date(), end_dt.date()):
            o, c = self._localize(cal.open), self._localize(cal.close)
            lo, hi = max(start_dt, o), min(end_dt, c)
            if hi > lo:
                total += (hi - lo).total_seconds() / 60.0
        return round(total, 1)

    # ------------------------------------------------------------------
    # Market data
    # ------------------------------------------------------------------
    def fetch_bars(self, symbols, timeframe: TimeFrame, start: datetime, end: datetime = None):
        req = StockBarsRequest(
            symbol_or_symbols=symbols,
            timeframe=timeframe,
            start=start.astimezone(ZoneInfo("UTC")),
            end=end.astimezone(ZoneInfo("UTC")) if end else None,
            feed=self.feed,
        )
        return self.data.get_stock_bars(req)

    def fetch_15m_rth(self, symbols, lookback_days: int = 15) -> dict:
        """{symbol: DataFrame of regular-hours 15-min bars, ET index}."""
        start = now_et() - timedelta(days=lookback_days)
        bars = self.fetch_bars(symbols, TimeFrame(15, TimeFrameUnit.Minute), start)
        out = {}
        df_all = bars.df
        if df_all is None or df_all.empty:
            return out
        for sym in symbols:
            try:
                df = df_all.xs(sym, level=0).copy()
            except KeyError:
                continue
            df.index = df.index.tz_convert(ET)
            # Keep only regular-hours bars: opens 09:30 .. 15:45 ET.
            t = pd.Series(df.index.time, index=df.index)
            df = df[(t >= time(9, 30)) & (t <= time(15, 45))]
            out[sym] = df
        return out

    # ------------------------------------------------------------------
    # Signal pipeline
    # ------------------------------------------------------------------
    def evaluate_symbol(self, sym: str, df: pd.DataFrame, boundary: datetime):
        """Check the fresh-crossover + RSI conditions on the just-closed bar.

        Returns a candidate dict if the symbol qualifies, else None.
        boundary is the close time of the signal bar; the signal bar opens
        at boundary - 15 minutes.
        """
        if df is None or len(df) < config.MIN_BARS_REQUIRED:
            return None
        signal_open = boundary - timedelta(minutes=15)
        if df.index[-1] != signal_open:
            return None  # the just-closed bar has not arrived from the feed

        close = df["close"]
        ema_fast = ema(close, config.EMA_FAST)
        ema_slow = ema(close, config.EMA_SLOW)
        rsi = rsi_wilder(close, config.RSI_PERIOD)

        e9_prev, e21_prev = ema_fast.iloc[-2], ema_slow.iloc[-2]
        e9_cur, e21_cur = ema_fast.iloc[-1], ema_slow.iloc[-1]
        rsi_cur = rsi.iloc[-1]

        fresh_cross = (e9_prev <= e21_prev) and (e9_cur > e21_cur)
        rsi_ok = config.RSI_MIN <= rsi_cur <= config.RSI_MAX
        if not (fresh_cross and rsi_ok):
            return None

        vol = float(df["volume"].iloc[-1])
        avg_vol = float(df["volume"].iloc[-config.VOLUME_AVG_BARS:].mean())
        return {
            "symbol": sym,
            "ema9": float(e9_cur),
            "ema21": float(e21_cur),
            "rsi": float(rsi_cur),
            "crossover_strength_raw": (float(e9_cur) - float(e21_cur)) / float(e21_cur),
            "volume_ratio_raw": vol / avg_vol if avg_vol > 0 else 0.0,
            "df": df,
        }

    @staticmethod
    def score_candidates(cands: list) -> None:
        """Compute the composite score in place across qualifying candidates.

        crossover_strength and volume_ratio are min-max normalized across the
        candidates; with a single candidate (or all-equal values) the
        normalized value is defined as 1.0.
        """
        def minmax(values):
            lo, hi = min(values), max(values)
            if hi == lo:
                return [1.0] * len(values)
            return [(v - lo) / (hi - lo) for v in values]

        cross_n = minmax([c["crossover_strength_raw"] for c in cands])
        vol_n = minmax([c["volume_ratio_raw"] for c in cands])
        for c, cn, vn in zip(cands, cross_n, vol_n):
            rsi_q = max(0.0, min(1.0, 1.0 - abs(c["rsi"] - 55.0) / 10.0))
            c["crossover_strength"] = cn
            c["rsi_quality"] = rsi_q
            c["volume_ratio"] = vn
            c["score"] = (
                config.W_CROSSOVER * cn
                + config.W_RSI_QUALITY * rsi_q
                + config.W_VOLUME * vn
            )

    def time_confidence(self, cand: dict, boundary: datetime, session_close: datetime):
        """Final gate before entry. Filters ENTRIES ONLY -- never touches an
        open position.

        Returns (ok, time_confidence, bar_range_pct, reason_if_skip).
        """
        df = cand["df"]
        if len(df) < config.RANGE_BARS:
            return False, None, None, "INSUFFICIENT_DATA"
        recent = df.iloc[-config.RANGE_BARS:]
        bar_range_pct = float(((recent["high"] - recent["low"]) / recent["close"]).mean())
        if bar_range_pct <= 0:
            return False, None, bar_range_pct, "INSUFFICIENT_DATA"

        bars_needed = (config.TP_PCT / bar_range_pct) * config.SAFETY_FACTOR
        # Intended entry = open of the next 15-min bar = `boundary` itself.
        # On half days session_close is the actual early close (not 4:00 PM).
        minutes_remaining = (session_close - boundary).total_seconds() / 60.0
        bars_remaining = minutes_remaining / 15.0
        tc = bars_remaining / bars_needed if bars_needed > 0 else 0.0
        if tc >= 1.0:
            return True, tc, bar_range_pct, None
        return False, tc, bar_range_pct, "INSUFFICIENT_RUNWAY"

    # ------------------------------------------------------------------
    # Skip logging
    # ------------------------------------------------------------------
    def log_skip(self, sym: str, reason: str, cand: dict = None, tc=None,
                 bar_range_pct=None, note: str = ""):
        row = {
            "timestamp": now_et().isoformat(),
            "symbol": sym,
            "reason": reason,
            "note": note,
        }
        if cand:
            row.update({
                "signal_score": round(cand.get("score", 0.0), 6) if "score" in cand else "",
                "crossover_strength": round(cand.get("crossover_strength", 0.0), 6) if "crossover_strength" in cand else "",
                "rsi_quality": round(cand.get("rsi_quality", 0.0), 6) if "rsi_quality" in cand else "",
                "volume_ratio": round(cand.get("volume_ratio", 0.0), 6) if "volume_ratio" in cand else "",
                "rsi_at_signal": round(cand["rsi"], 4),
                "ema9_at_signal": round(cand["ema9"], 6),
                "ema21_at_signal": round(cand["ema21"], 6),
            })
        if tc is not None:
            row["time_confidence"] = round(tc, 4)
        if bar_range_pct is not None:
            row["bar_range_pct"] = round(bar_range_pct, 6)
        persistence.append_skip(row)
        log(f"[SKIP] {sym} reason={reason}"
            + (f" score={row.get('signal_score')}" if cand and "score" in cand else "")
            + (f" time_confidence={row.get('time_confidence')}" if tc is not None else ""))

    # ------------------------------------------------------------------
    # Bar event: heartbeat + full signal pipeline
    # ------------------------------------------------------------------
    def on_bar(self, boundary: datetime, session_open: datetime, session_close: datetime):
        signal_open_t = (boundary - timedelta(minutes=15)).time()
        in_position = self.state["open_trade"] is not None
        pos_txt = f"in position ({self.state['open_trade']['symbol']})" if in_position else "flat"

        # Signal window: skip the 9:30-9:45 opening bar; no signal bars that
        # close after 3:30 PM ET (or after the session close on half days).
        last_close = min(
            datetime.combine(boundary.date(), config.SIGNAL_LAST_BAR_CLOSE, tzinfo=ET),
            session_close,
        )
        in_window = (signal_open_t >= config.SIGNAL_FIRST_BAR_OPEN) and (boundary <= last_close)

        bars_by_sym = self.fetch_15m_rth(config.SYMBOLS)
        if not in_window:
            log(f"[HEARTBEAT] bar closed {boundary.strftime('%H:%M')} ET | {pos_txt} | "
                f"outside signal window, no evaluation")
            return

        candidates = []
        for sym in config.SYMBOLS:
            cand = self.evaluate_symbol(sym, bars_by_sym.get(sym), boundary)
            if cand:
                candidates.append(cand)

        log(f"[HEARTBEAT] bar closed {boundary.strftime('%H:%M')} ET | {pos_txt} | "
            f"scanned {len(bars_by_sym)}/{len(config.SYMBOLS)} symbols | "
            f"{len(candidates)} qualifier(s)")
        if not candidates:
            return

        # Blackout / position gates. These block ENTRIES only.
        eligible = []
        today = boundary.date()
        fomc_today = today in config.FOMC_DECISION_DAYS
        for cand in candidates:
            sym = cand["symbol"]
            if in_position:
                self.log_skip(sym, "POSITION_OPEN", cand)
            elif fomc_today:
                self.log_skip(sym, "FOMC_BLACKOUT", cand)
            elif earnings.is_blacked_out(self.blackouts, sym, today):
                self.log_skip(sym, "EARNINGS_BLACKOUT", cand)
            else:
                eligible.append(cand)
        if not eligible:
            return

        # Score and pick the single strongest candidate.
        self.score_candidates(eligible)
        eligible.sort(key=lambda c: c["score"], reverse=True)
        winner = eligible[0]
        for cand in eligible:
            log(f"[SIGNAL] {cand['symbol']} qualifies | score={cand['score']:.4f} "
                f"(cross={cand['crossover_strength']:.3f} rsi_q={cand['rsi_quality']:.3f} "
                f"vol={cand['volume_ratio']:.3f}) rsi={cand['rsi']:.2f}")
        for loser in eligible[1:]:
            self.log_skip(loser["symbol"], "LOWER_SCORE", loser,
                          note=f"lost to {winner['symbol']}")

        # Time-confidence check (entries only).
        ok, tc, brp, skip_reason = self.time_confidence(winner, boundary, session_close)
        if not ok:
            log(f"[TIME-CONFIDENCE] {winner['symbol']} FAIL "
                f"tc={tc if tc is None else round(tc, 3)} bar_range_pct={brp}")
            self.log_skip(winner["symbol"], skip_reason, winner, tc=tc, bar_range_pct=brp)
            return
        log(f"[TIME-CONFIDENCE] {winner['symbol']} PASS tc={tc:.3f} bar_range_pct={brp:.5f}")

        self.enter_trade(winner, boundary, tc, brp, num_competing=len(eligible))

    # ------------------------------------------------------------------
    # Entry execution
    # ------------------------------------------------------------------
    def wait_for_fill(self, order_id):
        deadline = time_mod.time() + config.FILL_TIMEOUT_SEC
        while time_mod.time() < deadline:
            order = self.trading.get_order_by_id(order_id)
            if order.status in TERMINAL_FILL:
                return order
            if order.status in TERMINAL_DEAD:
                raise RuntimeError(f"entry order {order_id} ended {order.status}")
            time_mod.sleep(2)
        raise RuntimeError(f"entry order {order_id} not filled within {config.FILL_TIMEOUT_SEC}s")

    def enter_trade(self, cand: dict, boundary: datetime, tc: float, brp: float,
                    num_competing: int):
        sym = cand["symbol"]
        account = self.trading.get_account()
        cash = float(account.cash)
        notional = math.floor(cash * 100) / 100.0  # round DOWN to the cent
        if notional < 1.0:
            log(f"[ENTRY] aborted: available cash ${cash:.2f} below $1 minimum")
            return

        last_price = float(cand["df"]["close"].iloc[-1])
        qty = int(notional / last_price)
        if qty < 1:
            log(f"[ENTRY] aborted: cannot buy 1 whole share of {sym} "
                f"at ~${last_price:.2f} with ${cash:.2f}")
            return

        log(f"[ENTRY] {sym}: market BUY qty={qty} shares (~${last_price * qty:.2f} "
            f"est., last bar close=${last_price:.2f})")
        order = self.trading.submit_order(MarketOrderRequest(
            symbol=sym,
            qty=qty,
            side=OrderSide.BUY,
            time_in_force=TimeInForce.DAY,
        ))
        try:
            filled = self.wait_for_fill(order.id)
        except RuntimeError as exc:
            log(f"[ENTRY] ERROR: {exc}")
            return

        qty = int(float(filled.filled_qty))
        entry_price = float(filled.filled_avg_price)
        entry_time = filled.filled_at.astimezone(ET)
        # Round the TP UP to the cent so the fill is never below +0.48%.
        tp_price = math.ceil(entry_price * (1 + config.TP_PCT) * 100) / 100.0
        log(f"[ENTRY] {sym} filled qty={qty} @ {entry_price:.4f} at "
            f"{entry_time.strftime('%H:%M:%S')} ET")

        tp_order_id = self.place_tp(sym, qty, tp_price)

        trade_id = self.state["next_trade_id"]
        self.state["next_trade_id"] = trade_id + 1
        self.state["open_trade"] = {
            "trade_id": trade_id,
            "symbol": sym,
            "qty": qty,
            "entry_price": entry_price,
            "entry_time": entry_time.isoformat(),
            "entry_date": entry_time.date().isoformat(),
            "signal_bar_time": (boundary - timedelta(minutes=15)).isoformat(),
            "rsi_at_signal": round(cand["rsi"], 4),
            "ema9_at_signal": round(cand["ema9"], 6),
            "ema21_at_signal": round(cand["ema21"], 6),
            "signal_score": round(cand["score"], 6),
            "num_competing_signals": num_competing,
            "time_confidence": round(tc, 4),
            "bar_range_pct_at_entry": round(brp, 6),
            "tp_order_id": str(tp_order_id),
            "tp_price": tp_price,
            "lowest_low": entry_price,    # running extremes for MAE/MFE
            "highest_high": entry_price,
            "extremes_cursor": entry_time.isoformat(),
        }
        persistence.save_state(self.state)
        log(f"[ENTRY] trade #{trade_id} open: {sym} qty={qty} entry={entry_price:.4f} "
            f"TP(GTC)={tp_price:.2f} (+{config.TP_PCT*100:.2f}%)")

    def place_tp(self, sym: str, qty: float, tp_price: float):
        """Place the GTC take-profit limit sell -- the only exit mechanism."""
        whole_qty = int(qty)
        try:
            tp = self.trading.submit_order(LimitOrderRequest(
                symbol=sym,
                qty=whole_qty,
                side=OrderSide.SELL,
                time_in_force=TimeInForce.GTC,
                limit_price=tp_price,
            ))
            log(f"[TP] GTC limit sell placed: {sym} qty={whole_qty} @ {tp_price:.2f}")
            return tp.id
        except Exception as exc:
            log(f"[TP] ERROR placing GTC limit sell for {sym}: {exc}")
            log("[TP] The bot will retry on the next poll cycle.")
            return None

    # ------------------------------------------------------------------
    # Position management: MAE/MFE tracking + TP fill detection
    # ------------------------------------------------------------------
    def update_extremes(self, until: datetime = None):
        """Advance the running lowest-low / highest-high for the open trade.

        Uses 1-min bars from the last cursor to now (this also backfills any
        downtime, since 1-min history covers the gap), plus daily bar
        lows/highs for every fully-held day in between so overnight/weekend
        gaps are never missed even if minute data is spotty.
        """
        ot = self.state["open_trade"]
        if not ot:
            return
        start = datetime.fromisoformat(ot["extremes_cursor"])
        end = until or now_et()
        if end <= start:
            return

        sym = ot["symbol"]
        lo, hi = ot["lowest_low"], ot["highest_high"]
        try:
            bars = self.fetch_bars(sym, TimeFrame(1, TimeFrameUnit.Minute), start, end)
            df = bars.df
            if df is not None and not df.empty:
                df = df.xs(sym, level=0)
                lo = min(lo, float(df["low"].min()))
                hi = max(hi, float(df["high"].max()))
        except Exception as exc:
            log(f"[MAE/MFE] WARNING: 1-min bar fetch failed: {exc}")
            return  # keep the cursor; retry next cycle

        # Daily bars for full days held between entry and now (gap insurance).
        entry_d = date.fromisoformat(ot["entry_date"])
        if end.date() > entry_d + timedelta(days=1):
            try:
                dbars = self.fetch_bars(
                    sym, TimeFrame(1, TimeFrameUnit.Day),
                    datetime.combine(entry_d + timedelta(days=1), time(0, 0), tzinfo=ET),
                    end,
                )
                ddf = dbars.df
                if ddf is not None and not ddf.empty:
                    ddf = ddf.xs(sym, level=0)
                    # Exclude today's daily bar when `until` is an intraday
                    # exit time -- it would include post-exit prices.
                    ddf = ddf[ddf.index.tz_convert(ET).date < end.date()]
                    if not ddf.empty:
                        lo = min(lo, float(ddf["low"].min()))
                        hi = max(hi, float(ddf["high"].max()))
            except Exception as exc:
                log(f"[MAE/MFE] WARNING: daily bar fetch failed: {exc}")

        ot["lowest_low"], ot["highest_high"] = lo, hi
        ot["extremes_cursor"] = end.isoformat()
        persistence.save_state(self.state)

    def check_position(self):
        """Poll the TP order; finalize the trade when it fills. Also re-place
        the TP if it is missing or was canceled externally (the TP must
        always exist -- it is the only exit)."""
        ot = self.state["open_trade"]
        if not ot:
            return

        if not ot.get("tp_order_id") or ot.get("tp_order_id") == "None":
            tp_id = self.place_tp(ot["symbol"], ot["qty"], ot["tp_price"])
            if tp_id:
                ot["tp_order_id"] = str(tp_id)
                persistence.save_state(self.state)
            return

        try:
            order = self.trading.get_order_by_id(ot["tp_order_id"])
        except Exception as exc:
            log(f"[TP] WARNING: could not query TP order: {exc}")
            return

        if order.status in TERMINAL_FILL:
            exit_price = float(order.filled_avg_price)
            exit_time = order.filled_at.astimezone(ET)
            self.finalize_trade(exit_price, exit_time)
        elif order.status in TERMINAL_DEAD:
            log(f"[TP] WARNING: TP order ended {order.status} unexpectedly; re-placing")
            ot["tp_order_id"] = None
            persistence.save_state(self.state)

    def finalize_trade(self, exit_price: float, exit_time: datetime):
        ot = self.state["open_trade"]
        # Bring the extremes fully up to the exit moment before computing MAE/MFE.
        self.update_extremes(until=exit_time)
        ot = self.state["open_trade"]

        entry_price = ot["entry_price"]
        entry_time = datetime.fromisoformat(ot["entry_time"])
        qty = ot["qty"]
        mae_pct = (ot["lowest_low"] / entry_price - 1.0) * 100.0
        mfe_pct = (ot["highest_high"] / entry_price - 1.0) * 100.0
        touched_040 = ot["highest_high"] >= entry_price * (1 + config.TOUCH_PCT)

        try:
            equity_after = float(self.trading.get_account().equity)
        except Exception:
            equity_after = ""

        row = {
            "trade_id": ot["trade_id"],
            "symbol": ot["symbol"],
            "entry_date": ot["entry_date"],
            "signal_bar_time": ot["signal_bar_time"],
            "entry_time": ot["entry_time"],
            "entry_price": entry_price,
            "rsi_at_signal": ot["rsi_at_signal"],
            "ema9_at_signal": ot["ema9_at_signal"],
            "ema21_at_signal": ot["ema21_at_signal"],
            "signal_score": ot["signal_score"],
            "num_competing_signals": ot["num_competing_signals"],
            "time_confidence": ot["time_confidence"],
            "bar_range_pct_at_entry": ot["bar_range_pct_at_entry"],
            "exit_date": exit_time.date().isoformat(),
            "exit_time": exit_time.isoformat(),
            "exit_price": exit_price,
            "exit_reason": "TP_HIT",
            "pnl_pct": round((exit_price / entry_price - 1.0) * 100.0, 4),
            "pnl_dollars": round((exit_price - entry_price) * qty, 2),
            "max_adverse_excursion_pct": round(mae_pct, 4),
            "max_favorable_excursion_pct": round(mfe_pct, 4),
            "touched_040": touched_040,
            "days_held": (exit_time.date() - entry_time.date()).days,
            "time_in_trade_minutes": self.market_minutes_between(entry_time, exit_time),
            "account_equity_after": equity_after,
        }
        persistence.append_trade(row)
        self.state["open_trade"] = None
        persistence.save_state(self.state)
        log(f"[EXIT] trade #{row['trade_id']} {row['symbol']} TP_HIT @ {exit_price:.4f} | "
            f"pnl={row['pnl_pct']}% (${row['pnl_dollars']}) | MAE={row['max_adverse_excursion_pct']}% "
            f"MFE={row['max_favorable_excursion_pct']}% | days_held={row['days_held']} | "
            f"equity=${equity_after}")
        log("[SCAN] flat again -- resuming signal scanning with compounded balance")

    # ------------------------------------------------------------------
    # Startup reconciliation (crash/restart resilience)
    # ------------------------------------------------------------------
    def reconcile_on_startup(self):
        log("[STARTUP] reconciling local state with Alpaca...")
        # The paper account may be shared with other bots or manual trades
        # (options contracts, out-of-universe symbols). Only positions whose
        # symbol is in this bot's universe AND whose asset class is us_equity
        # are eligible for adoption; everything else is logged as
        # FOREIGN_POSITION and never touched.
        positions = []
        for pos in self.trading.get_all_positions():
            asset_class = getattr(pos, "asset_class", None)
            if pos.symbol in config.SYMBOLS and asset_class == AssetClass.US_EQUITY:
                positions.append(pos)
            else:
                log(f"[STARTUP] FOREIGN_POSITION ignored: {pos.symbol} "
                    f"(asset_class={asset_class}, qty={pos.qty}) -- "
                    f"not this bot's; never touched")
                persistence.append_skip({
                    "timestamp": now_et().isoformat(),
                    "symbol": pos.symbol,
                    "reason": "FOREIGN_POSITION",
                    "note": f"asset_class={asset_class} qty={pos.qty}; "
                            f"ignored at startup reconciliation",
                })
        ot = self.state["open_trade"]

        if positions:
            # Prefer the position matching the tracked open trade, if any.
            pos = positions[0]
            if ot:
                for p in positions:
                    if p.symbol == ot["symbol"]:
                        pos = p
                        break
            if len(positions) > 1:
                others = ", ".join(p.symbol for p in positions if p is not pos)
                log(f"[STARTUP] WARNING: multiple in-universe equity positions "
                    f"found; managing {pos.symbol}, leaving untouched: {others}")
            sym = pos.symbol
            if ot and ot["symbol"] == sym:
                log(f"[STARTUP] resuming open trade #{ot['trade_id']} in {sym}")
            else:
                # Position exists but the state file does not know it -- rebuild
                # minimal metadata so MAE/MFE tracking and exit logging work.
                log(f"[STARTUP] found untracked open position in {sym}; rebuilding metadata")
                entry_price = float(pos.avg_entry_price)
                entry_time = self._find_entry_fill_time(sym) or now_et()
                trade_id = self.state["next_trade_id"]
                self.state["next_trade_id"] = trade_id + 1
                tp_price = math.ceil(entry_price * (1 + config.TP_PCT) * 100) / 100.0
                self.state["open_trade"] = {
                    "trade_id": trade_id, "symbol": sym, "qty": float(pos.qty),
                    "entry_price": entry_price,
                    "entry_time": entry_time.isoformat(),
                    "entry_date": entry_time.date().isoformat(),
                    "signal_bar_time": "", "rsi_at_signal": "", "ema9_at_signal": "",
                    "ema21_at_signal": "", "signal_score": "", "num_competing_signals": "",
                    "time_confidence": "", "bar_range_pct_at_entry": "",
                    "tp_order_id": None, "tp_price": tp_price,
                    "lowest_low": entry_price, "highest_high": entry_price,
                    "extremes_cursor": entry_time.isoformat(),
                }
            # Make sure the GTC TP order is in place.
            ot = self.state["open_trade"]
            tp_id = self._find_open_tp_order(sym)
            if tp_id:
                ot["tp_order_id"] = str(tp_id)
            elif not ot.get("tp_order_id"):
                ot["tp_order_id"] = None  # check_position() will place it
                log(f"[STARTUP] no open TP order found for {sym}; will place one")
            persistence.save_state(self.state)
            # Backfill MAE/MFE over any downtime, then check for a fill.
            self.update_extremes()
            self.check_position()

        elif ot:
            # State says in-position but Alpaca is flat: the TP filled while
            # the bot was down (the TP is the only exit). Recover the fill.
            log(f"[STARTUP] {ot['symbol']} position closed while offline; recovering exit")
            try:
                order = self.trading.get_order_by_id(ot["tp_order_id"])
                if order.status in TERMINAL_FILL:
                    self.finalize_trade(
                        float(order.filled_avg_price),
                        order.filled_at.astimezone(ET),
                    )
                else:
                    log(f"[STARTUP] WARNING: TP order status is {order.status} but no "
                        f"position exists; clearing state without logging a trade")
                    self.state["open_trade"] = None
                    persistence.save_state(self.state)
            except Exception as exc:
                log(f"[STARTUP] ERROR recovering exit: {exc}; clearing state")
                self.state["open_trade"] = None
                persistence.save_state(self.state)
        else:
            log("[STARTUP] flat, no open trade in state -- clean start")

    def _find_open_tp_order(self, sym: str):
        try:
            orders = self.trading.get_orders(GetOrdersRequest(
                status=QueryOrderStatus.OPEN, symbols=[sym]))
            for o in orders:
                if o.side == OrderSide.SELL and o.order_type and "limit" in str(o.order_type):
                    return o.id
        except Exception as exc:
            log(f"[STARTUP] WARNING: open-order lookup failed: {exc}")
        return None

    def _find_entry_fill_time(self, sym: str):
        try:
            orders = self.trading.get_orders(GetOrdersRequest(
                status=QueryOrderStatus.CLOSED, symbols=[sym], limit=50))
            buys = [o for o in orders
                    if o.side == OrderSide.BUY and o.status in TERMINAL_FILL and o.filled_at]
            if buys:
                buys.sort(key=lambda o: o.filled_at)
                return buys[-1].filled_at.astimezone(ET)
        except Exception as exc:
            log(f"[STARTUP] WARNING: entry fill lookup failed: {exc}")
        return None

    # ------------------------------------------------------------------
    # Daily refresh (earnings blackout)
    # ------------------------------------------------------------------
    def refresh_blackouts(self, today: date):
        cached = earnings.load_cached_blackouts(today)
        if cached is not None:
            self.blackouts = cached
            log("[EARNINGS] blackout map loaded from today's cache")
            return
        log("[EARNINGS] refreshing upcoming earnings dates (yfinance)...")
        self.blackouts = earnings.build_blackout_map(
            config.SYMBOLS, self.prev_trading_day, log_fn=log)
        earnings.save_cached_blackouts(today, self.blackouts)

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self):
        log("=" * 70)
        log("Paper-trading bot starting (Alpaca PAPER endpoint, data feed="
            f"{self.feed.value})")
        log(f"Universe: {', '.join(config.SYMBOLS)}")
        log(f"Exit: single GTC TP at +{config.TP_PCT*100:.2f}% -- no stop, no EOD close")
        log("=" * 70)
        self.reconcile_on_startup()

        current_day = None
        session = None
        last_bar_processed = None

        while True:
            now = now_et()

            # --- day rollover: refresh calendar + earnings blackouts -------
            if current_day != now.date():
                current_day = now.date()
                session = self.session_for(current_day)
                if session:
                    log(f"[DAY] {current_day} trading session "
                        f"{session[0].strftime('%H:%M')}-{session[1].strftime('%H:%M')} ET"
                        + (" (early close)" if session[1].time() < time(16, 0) else ""))
                    if current_day in config.FOMC_DECISION_DAYS:
                        log("[DAY] FOMC decision day -- no new entries in ANY symbol today")
                    self.refresh_blackouts(current_day)
                else:
                    log(f"[DAY] {current_day} market closed (weekend/holiday)")
                last_bar_processed = None

            # --- outside market hours: sleep in short chunks ---------------
            if session is None or now >= session[1]:
                time_mod.sleep(60)
                continue
            if now < session[0]:
                wait = min(60.0, (session[0] - now).total_seconds())
                time_mod.sleep(max(wait, 1.0))
                continue

            # --- market open: 15-min bar events ----------------------------
            boundary = floor_quarter(now)
            if (boundary != last_bar_processed
                    and boundary > session[0]
                    and (now - boundary).total_seconds() >= config.BAR_FETCH_DELAY_SEC):
                try:
                    self.on_bar(boundary, session[0], session[1])
                except Exception as exc:
                    log(f"[ERROR] bar processing failed: {exc}")
                last_bar_processed = boundary

            # --- while in a position: 1-min MAE/MFE + TP fill check --------
            if self.state["open_trade"]:
                last = self._last_extremes_check
                if last is None or (now - last).total_seconds() >= config.MAE_POLL_SEC:
                    try:
                        self.update_extremes()
                        self.check_position()
                    except Exception as exc:
                        log(f"[ERROR] position polling failed: {exc}")
                    self._last_extremes_check = now_et()

            time_mod.sleep(config.POLL_SLEEP_SEC)


if __name__ == "__main__":
    try:
        Bot().run()
    except KeyboardInterrupt:
        log("Stopped by user. State is persisted; restart any time to resume.")
