#!/usr/bin/env python3
"""
Backtest for the 0.48% compounding strategy.
Replicates the live bot's signal logic exactly on historical data.

Run: python backtest.py
"""
import math
import warnings
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import TwoSlopeNorm
import matplotlib.ticker as mticker

warnings.filterwarnings("ignore")

ET = ZoneInfo("America/New_York")

# ---------------------------------------------------------------------------
# Config (mirrors config.py exactly)
# ---------------------------------------------------------------------------
SYMBOLS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA", "JPM", "V", "UNH"]
EMA_FAST = 9
EMA_SLOW = 21
RSI_PERIOD = 14
RSI_MIN = 45.0
RSI_MAX = 65.0
MIN_BARS_REQUIRED = 40
VOLUME_AVG_BARS = 20
TP_PCT = 0.0048
SAFETY_FACTOR = 1.5
RANGE_BARS = 20
W_CROSSOVER = 0.50
W_RSI_QUALITY = 0.25
W_VOLUME = 0.25

SIGNAL_FIRST_BAR_OPEN = time(9, 45)
SIGNAL_LAST_BAR_CLOSE = time(15, 30)
MARKET_CLOSE = time(16, 0)

STARTING_CAPITAL = 100_000.0
SLIPPAGE_PCT = 0.0005
MAX_HOLD_DAYS = 30

FOMC_DAYS = {
    date(2026, 1, 28), date(2026, 3, 18), date(2026, 4, 29),
    date(2026, 6, 17), date(2026, 7, 29), date(2026, 9, 16),
    date(2026, 10, 28), date(2026, 12, 9),
}

STOP_LEVELS = [None, 0.005, 0.010, 0.015, 0.020, 0.030]  # None = no stop

# ---------------------------------------------------------------------------
# Indicator math (identical to indicators.py)
# ---------------------------------------------------------------------------

def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.fillna(100.0).where(avg_loss != 0, 100.0)
    rsi = rsi.where(~((avg_gain == 0) & (avg_loss == 0)), 50.0)
    return rsi

# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------

def fetch_15m(symbols):
    print("Fetching 15-min bars (60 days)...")
    raw = yf.download(
        symbols, period="60d", interval="15m",
        auto_adjust=True, progress=False, group_by="ticker"
    )
    out = {}
    for sym in symbols:
        try:
            df = raw.copy() if len(symbols) == 1 else raw[sym].copy()
            df.columns = [c.lower() for c in df.columns]
            df.index = pd.to_datetime(df.index)
            if df.index.tz is None:
                df.index = df.index.tz_localize("UTC")
            df.index = df.index.tz_convert(ET)
            t = pd.Series(df.index.time, index=df.index)
            df = df[(t >= time(9, 30)) & (t <= time(15, 45))]
            df = df.dropna(subset=["close"])
            if len(df) >= MIN_BARS_REQUIRED:
                out[sym] = df
        except Exception as e:
            print(f"  WARNING: could not load 15m bars for {sym}: {e}")
    print(f"  Loaded 15-min data for: {sorted(out)}")
    return out


def fetch_daily(symbols):
    print("Fetching daily bars (6 months)...")
    raw = yf.download(
        symbols, period="6mo", interval="1d",
        auto_adjust=True, progress=False, group_by="ticker"
    )
    out = {}
    for sym in symbols:
        try:
            df = raw.copy() if len(symbols) == 1 else raw[sym].copy()
            df.columns = [c.lower() for c in df.columns]
            df.index = pd.to_datetime(df.index)
            df = df.dropna(subset=["close"])
            out[sym] = df
        except Exception as e:
            print(f"  WARNING: could not load daily bars for {sym}: {e}")
    print(f"  Loaded daily data for: {sorted(out)}")
    return out


def fetch_earnings_blackouts(symbols):
    print("Fetching earnings blackout dates...")
    blackouts = {}
    for sym in symbols:
        blocked = set()
        try:
            tk = yf.Ticker(sym)
            dates = []
            try:
                cal = tk.calendar
                if isinstance(cal, dict):
                    raw = cal.get("Earnings Date") or []
                    if not isinstance(raw, (list, tuple)):
                        raw = [raw]
                    for d in raw:
                        if isinstance(d, datetime):
                            dates.append(d.date())
                        elif isinstance(d, date):
                            dates.append(d)
            except Exception:
                pass
            if not dates:
                try:
                    df = tk.get_earnings_dates(limit=20)
                    if df is not None and not df.empty:
                        for ts in df.index:
                            dates.append(ts.date() if hasattr(ts, "date") else ts)
                except Exception:
                    pass
            for d in dates:
                blocked.add(d)
                prev = d - timedelta(days=1)
                while prev.weekday() >= 5:
                    prev -= timedelta(days=1)
                blocked.add(prev)
        except Exception as e:
            print(f"  WARNING: earnings fetch failed for {sym}: {e}")
        blackouts[sym] = blocked
    print("  Earnings blackouts loaded.")
    return blackouts

# ---------------------------------------------------------------------------
# Signal evaluation
# ---------------------------------------------------------------------------

def evaluate_bar(df_up_to_bar: pd.DataFrame):
    if len(df_up_to_bar) < MIN_BARS_REQUIRED:
        return None
    close = df_up_to_bar["close"]
    ema_fast = ema(close, EMA_FAST)
    ema_slow = ema(close, EMA_SLOW)
    rsi = rsi_wilder(close, RSI_PERIOD)

    e9_prev, e21_prev = ema_fast.iloc[-2], ema_slow.iloc[-2]
    e9_cur, e21_cur = ema_fast.iloc[-1], ema_slow.iloc[-1]
    rsi_cur = rsi.iloc[-1]

    fresh_cross = (e9_prev <= e21_prev) and (e9_cur > e21_cur)
    rsi_ok = RSI_MIN <= rsi_cur <= RSI_MAX
    if not (fresh_cross and rsi_ok):
        return None

    vol = float(df_up_to_bar["volume"].iloc[-1])
    avg_vol = float(df_up_to_bar["volume"].iloc[-VOLUME_AVG_BARS:].mean())
    vol_ratio = vol / avg_vol if avg_vol > 0 else 0.0
    if vol_ratio <= 1.0:
        return None

    return {
        "ema9": float(e9_cur),
        "ema21": float(e21_cur),
        "rsi": float(rsi_cur),
        "crossover_strength_raw": (float(e9_cur) - float(e21_cur)) / float(e21_cur),
        "volume_ratio_raw": vol_ratio,
    }


def time_confidence_ok(df_up_to_bar: pd.DataFrame, bar_time: datetime) -> bool:
    if len(df_up_to_bar) < RANGE_BARS:
        return False
    recent = df_up_to_bar.iloc[-RANGE_BARS:]
    bar_range_pct = float(((recent["high"] - recent["low"]) / recent["close"]).mean())
    if bar_range_pct <= 0:
        return False
    bars_needed = (TP_PCT / bar_range_pct) * SAFETY_FACTOR
    session_close = bar_time.replace(hour=15, minute=30, second=0, microsecond=0)
    minutes_remaining = (session_close - bar_time).total_seconds() / 60.0
    bars_remaining = minutes_remaining / 15.0
    tc = bars_remaining / bars_needed if bars_needed > 0 else 0.0
    return tc >= 1.0


def score_candidates(cands: list) -> list:
    def minmax(values):
        lo, hi = min(values), max(values)
        if hi == lo:
            return [1.0] * len(values)
        return [(v - lo) / (hi - lo) for v in values]

    cross_n = minmax([c["crossover_strength_raw"] for c in cands])
    vol_n = minmax([c["volume_ratio_raw"] for c in cands])
    for c, cn, vn in zip(cands, cross_n, vol_n):
        rsi_q = max(0.0, min(1.0, 1.0 - abs(c["rsi"] - 55.0) / 10.0))
        c["score"] = W_CROSSOVER * cn + W_RSI_QUALITY * rsi_q + W_VOLUME * vn
    return sorted(cands, key=lambda x: x["score"], reverse=True)

# ---------------------------------------------------------------------------
# Core backtest engine
# ---------------------------------------------------------------------------

def run_backtest(bars_15m: dict, bars_daily: dict, blackouts: dict,
                 stop_pct: float = None):
    """
    Event-driven backtest. stop_pct is a positive fraction (e.g. 0.005 = -0.5%
    stop). None means no stop (live bot behaviour).

    Tracks mark-to-market equity each bar and MAE (max adverse excursion)
    using 15-min bar lows for every trade.

    Returns (trades_df, equity_curve_df).
    """
    all_times = sorted(set(
        ts for sym_df in bars_15m.values() for ts in sym_df.index
    ))

    trades = []
    realized_equity = STARTING_CAPITAL
    equity_curve = []
    open_trade = None

    def _mtm_equity(bar_close):
        if open_trade is None:
            return realized_equity
        sym = open_trade["symbol"]
        if sym in bars_15m and bar_close in bars_15m[sym].index:
            price = float(bars_15m[sym].loc[bar_close, "close"])
        else:
            price = open_trade["entry_price"]
        unrealized = (price - open_trade["entry_price"]) * open_trade["qty"]
        return realized_equity + open_trade["cost_basis"] + unrealized

    def _close_trade(sym, exit_price, bar_date, days_held, outcome):
        nonlocal realized_equity, open_trade
        pnl_pct = (exit_price / open_trade["entry_price"] - 1.0) * 100.0
        pnl_dollars = (exit_price - open_trade["entry_price"]) * open_trade["qty"]
        mae_pct = (open_trade["lowest_low"] / open_trade["entry_price"] - 1.0) * 100.0
        realized_equity += open_trade["cost_basis"] + pnl_dollars
        trades.append({
            "symbol": sym,
            "entry_date": open_trade["entry_date"].isoformat(),
            "entry_price": round(open_trade["entry_price"], 4),
            "exit_date": bar_date.isoformat() if not isinstance(bar_date, str) else bar_date,
            "exit_price": round(exit_price, 4),
            "pnl_pct": round(pnl_pct, 4),
            "pnl_dollars": round(pnl_dollars, 2),
            "days_held": days_held,
            "max_adverse_excursion_pct": round(mae_pct, 4),
            "outcome": outcome,
        })
        open_trade = None

    for bar_close in all_times:
        bar_date = bar_close.date()
        bar_time_et = bar_close.time()

        if open_trade is not None:
            sym = open_trade["symbol"]
            if sym in bars_15m and bar_close in bars_15m[sym].index:
                bar_row = bars_15m[sym].loc[bar_close]
                bar_high = float(bar_row["high"])
                bar_low = float(bar_row["low"])
                days_held = (bar_date - open_trade["entry_date"]).days

                # Update MAE tracker
                open_trade["lowest_low"] = min(open_trade["lowest_low"], bar_low)

                # TP check (takes priority — GTC order already resting)
                if bar_high >= open_trade["tp_price"]:
                    _close_trade(sym, open_trade["tp_price"], bar_date,
                                 days_held, "TP_HIT")
                    equity_curve.append({"timestamp": bar_close,
                                         "equity": realized_equity})
                    continue

                # Stop check
                if stop_pct is not None and bar_low <= open_trade["stop_price"]:
                    _close_trade(sym, open_trade["stop_price"], bar_date,
                                 days_held, "STOP_HIT")
                    equity_curve.append({"timestamp": bar_close,
                                         "equity": realized_equity})
                    continue

                # 30-day timeout
                if days_held >= MAX_HOLD_DAYS:
                    exit_price = float(bars_15m[sym].loc[bar_close, "close"])
                    _close_trade(sym, exit_price, bar_date, days_held, "TIMEOUT")
                    equity_curve.append({"timestamp": bar_close,
                                         "equity": realized_equity})
                    continue

        # Mark-to-market equity this bar
        equity_curve.append({"timestamp": bar_close, "equity": _mtm_equity(bar_close)})

        if open_trade is not None:
            continue

        if not (SIGNAL_FIRST_BAR_OPEN <= bar_time_et <= SIGNAL_LAST_BAR_CLOSE):
            continue

        if bar_date in FOMC_DAYS:
            continue

        candidates = []
        for sym, df in bars_15m.items():
            df_slice = df[df.index <= bar_close]
            if len(df_slice) < MIN_BARS_REQUIRED:
                continue
            if df_slice.index[-1] != bar_close:
                continue
            if bar_date in blackouts.get(sym, set()):
                continue
            sig = evaluate_bar(df_slice)
            if sig is None:
                continue
            if not time_confidence_ok(df_slice, bar_close):
                continue
            sig["symbol"] = sym
            sig["close"] = float(df_slice["close"].iloc[-1])
            candidates.append(sig)

        if not candidates:
            continue

        ranked = score_candidates(candidates)
        winner = ranked[0]
        sym = winner["symbol"]

        raw_entry = winner["close"] * (1.0 + SLIPPAGE_PCT)
        qty = math.floor(realized_equity / raw_entry)
        if qty < 1:
            continue
        cost_basis = qty * raw_entry
        realized_equity -= cost_basis
        tp_price = math.ceil(raw_entry * (1.0 + TP_PCT) * 100) / 100.0
        stop_price = raw_entry * (1.0 - stop_pct) if stop_pct else None

        open_trade = {
            "symbol": sym,
            "entry_date": bar_date,
            "entry_price": raw_entry,
            "tp_price": tp_price,
            "stop_price": stop_price,
            "qty": qty,
            "cost_basis": cost_basis,
            "lowest_low": raw_entry,   # MAE tracker starts at entry
        }

    # Force-close any position still open when data ends
    if open_trade is not None:
        sym = open_trade["symbol"]
        df = bars_15m[sym]
        exit_price = float(df["close"].iloc[-1])
        days_held = (df.index[-1].date() - open_trade["entry_date"]).days
        _close_trade(sym, exit_price, df.index[-1].date(), days_held, "DATA_END")
        equity_curve.append({
            "timestamp": df.index[-1] + pd.Timedelta(minutes=15),
            "equity": realized_equity,
        })

    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame(
        columns=["symbol", "entry_date", "entry_price", "exit_date", "exit_price",
                 "pnl_pct", "pnl_dollars", "days_held",
                 "max_adverse_excursion_pct", "outcome"]
    )
    equity_curve_df = pd.DataFrame(equity_curve).set_index("timestamp")
    return trades_df, equity_curve_df

# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(trades_df: pd.DataFrame, equity_curve: pd.DataFrame,
                    verbose: bool = True):
    if trades_df.empty:
        if verbose:
            print("\nNo trades generated.")
        return {}

    closed = trades_df[trades_df["outcome"] != "DATA_END"]
    data_end = trades_df[trades_df["outcome"] == "DATA_END"]
    total = len(trades_df)
    total_closed = len(closed)
    winners = closed[closed["outcome"] == "TP_HIT"]
    timeouts = closed[closed["outcome"] == "TIMEOUT"]
    stopped = closed[closed["outcome"] == "STOP_HIT"]
    win_rate = len(winners) / total_closed * 100 if total_closed > 0 else float("nan")

    avg_days_winners = winners["days_held"].mean() if len(winners) else float("nan")
    avg_days_losers = (closed[closed["outcome"] != "TP_HIT"]["days_held"].mean()
                       if len(closed[closed["outcome"] != "TP_HIT"]) else float("nan"))
    avg_pnl = closed["pnl_dollars"].mean() if len(closed) else float("nan")

    outcomes = list(closed["outcome"])
    max_consec_loss = cur_loss = 0
    for o in outcomes:
        if o != "TP_HIT":
            cur_loss += 1
            max_consec_loss = max(max_consec_loss, cur_loss)
        else:
            cur_loss = 0

    eq = equity_curve["equity"]
    rolling_max = eq.cummax()
    drawdown = (eq - rolling_max) / rolling_max * 100
    max_drawdown = drawdown.min()

    daily_eq = equity_curve["equity"].resample("1D").last().dropna()
    daily_ret = daily_eq.pct_change().dropna()
    if len(daily_ret) > 1 and daily_ret.std() > 0:
        sharpe = (daily_ret.mean() / daily_ret.std()) * math.sqrt(252)
    else:
        sharpe = float("nan")

    final_equity = equity_curve["equity"].iloc[-1]
    mtm_return = (final_equity / STARTING_CAPITAL - 1.0) * 100
    closed_pnl = closed["pnl_dollars"].sum() if len(closed) else 0.0
    closed_return = closed_pnl / STARTING_CAPITAL * 100
    worst_loss = closed["pnl_pct"].min() if len(closed) else float("nan")

    if verbose:
        avg_days_w_str = f"{avg_days_winners:.1f}" if not math.isnan(avg_days_winners) else "n/a"
        avg_days_l_str = f"{avg_days_losers:.1f}" if not math.isnan(avg_days_losers) else "n/a"
        avg_pnl_str = f"${avg_pnl:,.2f}" if not math.isnan(avg_pnl) else "n/a"
        sharpe_str = f"{sharpe:.2f}" if not math.isnan(sharpe) else "n/a"

        print("\n" + "=" * 60)
        print("  BACKTEST RESULTS — 0.48% COMPOUNDING STRATEGY")
        print("=" * 60)
        print(f"  Total trades:           {total}  ({total_closed} closed, {len(data_end)} open at data end)")
        print(f"  Win rate (TP hit):      {win_rate:.1f}%  (of {total_closed} closed trades)")
        print(f"  TP hits / stops / TO:   {len(winners)} / {len(stopped)} / {len(timeouts)}")
        print(f"  Avg days held (W):      {avg_days_w_str}")
        print(f"  Avg days held (L):      {avg_days_l_str}")
        print(f"  Avg P&L per trade:      {avg_pnl_str}  (closed trades)")
        print(f"  Max consecutive losses: {max_consec_loss}")
        print(f"  Max drawdown:           {max_drawdown:.2f}%  (mark-to-market)")
        print(f"  Sharpe ratio:           {sharpe_str}  (annualized, daily equity returns)")
        print(f"  Starting capital:       ${STARTING_CAPITAL:,.2f}")
        print(f"  Final equity (M2M):     ${final_equity:,.2f}")
        print(f"  Return (closed only):   {closed_return:.2f}%")
        print(f"  Return (mark-to-mkt):   {mtm_return:.2f}%")
        if not data_end.empty:
            for _, t in data_end.iterrows():
                print(f"\n  NOTE: {t['symbol']} still open at data end "
                      f"(held {t['days_held']}d, unrealized {t['pnl_pct']:.2f}%). "
                      f"Live bot continues holding — 30-day TP target still active.")
        print("=" * 60)

    return {
        "total_trades": total, "total_closed": total_closed,
        "tp_hits": len(winners), "stopped": len(stopped), "timeouts": len(timeouts),
        "win_rate": win_rate, "avg_days_winners": avg_days_winners,
        "avg_pnl": avg_pnl, "max_consec_losses": max_consec_loss,
        "max_drawdown": max_drawdown, "sharpe": sharpe,
        "final_equity": final_equity, "closed_return": closed_return,
        "mtm_return": mtm_return, "worst_loss": worst_loss,
    }

# ---------------------------------------------------------------------------
# Stop comparison
# ---------------------------------------------------------------------------

def run_stop_comparison(bars_15m, bars_daily, blackouts):
    """Run 6 scenarios (no stop + 5 stop levels), print table, return curves."""
    print("\n" + "=" * 70)
    print("  STOP LEVEL COMPARISON")
    print("=" * 70)

    scenarios = []
    equity_curves = {}

    for stop in STOP_LEVELS:
        label = "NO STOP" if stop is None else f"-{stop*100:.1f}%"
        trades_df, eq_curve = run_backtest(
            bars_15m, bars_daily, blackouts, stop_pct=stop
        )
        m = compute_metrics(trades_df, eq_curve, verbose=False)
        m["label"] = label
        m["equity_curve"] = eq_curve
        scenarios.append(m)
        equity_curves[label] = eq_curve

    # Table header
    hdr = (f"{'Stop Level':>10} | {'Final Equity':>13} | {'Return':>8} | "
           f"{'Win Rate':>9} | {'TP Hits':>8} | {'Stopped':>8} | "
           f"{'Max DD':>8} | {'Worst Loss':>11}")
    sep = "-" * len(hdr)
    print(f"\n{hdr}")
    print(sep)
    for s in scenarios:
        wr = f"{s['win_rate']:.1f}%" if not math.isnan(s.get("win_rate", float("nan"))) else "n/a"
        dd = f"{s['max_drawdown']:.2f}%" if not math.isnan(s.get("max_drawdown", float("nan"))) else "n/a"
        wl = f"{s['worst_loss']:.2f}%" if not math.isnan(s.get("worst_loss", float("nan"))) else "n/a"
        print(
            f"{s['label']:>10} | "
            f"${s['final_equity']:>12,.2f} | "
            f"{s['mtm_return']:>7.2f}% | "
            f"{wr:>9} | "
            f"{s['tp_hits']:>8} | "
            f"{s['stopped']:>8} | "
            f"{dd:>8} | "
            f"{wl:>11}"
        )
    print(sep)

    return scenarios, equity_curves


def plot_stop_comparison(equity_curves: dict):
    """Equity curves for all stop scenarios on one chart."""
    colors = ["#4fc3f7", "#66bb6a", "#ffb74d", "#ff8a65", "#ef5350", "#ce93d8"]
    fig, ax = plt.subplots(figsize=(16, 8))
    fig.patch.set_facecolor("#0f0f1a")
    ax.set_facecolor("#0f0f1a")
    ax.tick_params(colors="#cccccc")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    ax.axhline(STARTING_CAPITAL, color="#555577", linewidth=0.8,
               linestyle="--", label="Starting capital")

    for (label, eq_curve), color in zip(equity_curves.items(), colors):
        eq = eq_curve["equity"]
        ax.plot(eq.index, eq.values, color=color, linewidth=1.6, label=label)

    ax.set_ylabel("Equity ($)", color="#cccccc")
    ax.set_xlabel("Date", color="#cccccc")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax.set_title("Stop Level Comparison — Equity Curves", color="white", fontsize=13)
    ax.legend(facecolor="#1a1a2e", labelcolor="white", fontsize=9)
    plt.tight_layout()
    plt.savefig("backtest_stop_comparison.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print("  Saved: backtest_stop_comparison.png")

# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def plot_equity_curve(equity_curve: pd.DataFrame, trades_df: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8),
                                    gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    fig.patch.set_facecolor("#0f0f1a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#0f0f1a")
        ax.tick_params(colors="#cccccc")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")

    eq = equity_curve["equity"]
    rolling_max = eq.cummax()
    drawdown = (eq - rolling_max) / rolling_max * 100

    ax1.plot(eq.index, eq.values, color="#4fc3f7", linewidth=1.5, label="Equity")
    ax1.fill_between(eq.index, STARTING_CAPITAL, eq.values,
                     where=eq.values >= STARTING_CAPITAL, alpha=0.15, color="#4fc3f7")
    ax1.fill_between(eq.index, STARTING_CAPITAL, eq.values,
                     where=eq.values < STARTING_CAPITAL, alpha=0.15, color="#ef5350")
    ax1.axhline(STARTING_CAPITAL, color="#555577", linewidth=0.8, linestyle="--")
    ax1.set_ylabel("Equity ($)", color="#cccccc")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
    ax1.set_title("Equity Curve — 0.48% Compounding Strategy (No Stop)", color="white", fontsize=13)
    ax1.legend(facecolor="#1a1a2e", labelcolor="white")

    ax2.fill_between(drawdown.index, 0, drawdown.values, color="#ef5350", alpha=0.8)
    ax2.set_ylabel("Drawdown %", color="#cccccc")
    ax2.set_xlabel("Date", color="#cccccc")

    plt.tight_layout()
    plt.savefig("backtest_equity.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print("  Saved: backtest_equity.png")


def plot_signals(bars_15m: dict, trades_df: pd.DataFrame):
    if trades_df.empty:
        return
    # Use closed trades for best-symbol selection
    closed = trades_df[trades_df["outcome"] != "DATA_END"]
    if closed.empty:
        return
    by_sym = closed.groupby("symbol")["pnl_dollars"].sum()
    best_sym = by_sym.idxmax()
    df = bars_15m.get(best_sym)
    if df is None or df.empty:
        return

    sym_trades = trades_df[trades_df["symbol"] == best_sym].copy()
    sym_trades["entry_date"] = pd.to_datetime(sym_trades["entry_date"])
    sym_trades["exit_date"] = pd.to_datetime(sym_trades["exit_date"])

    fig, ax = plt.subplots(figsize=(16, 7))
    fig.patch.set_facecolor("#0f0f1a")
    ax.set_facecolor("#0f0f1a")
    ax.tick_params(colors="#cccccc")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    ax.plot(df.index, df["close"], color="#90caf9", linewidth=0.9, label=f"{best_sym} close")
    ax.plot(df.index, ema(df["close"], EMA_FAST), color="#ffb74d",
            linewidth=0.7, alpha=0.8, label="EMA9")
    ax.plot(df.index, ema(df["close"], EMA_SLOW), color="#ce93d8",
            linewidth=0.7, alpha=0.8, label="EMA21")

    for _, t in sym_trades.iterrows():
        entry_ts = df[df.index.date == t["entry_date"].date()]
        if not entry_ts.empty:
            ax.axvline(entry_ts.index[0], color="#26c6da", linewidth=0.7, alpha=0.5)
            ax.scatter([entry_ts.index[0]], [t["entry_price"]],
                       color="#26c6da", s=60, zorder=5, marker="^")
        exit_ts = df[df.index.date == t["exit_date"].date()]
        color = "#66bb6a" if t["outcome"] == "TP_HIT" else "#ef5350"
        if not exit_ts.empty:
            ax.scatter([exit_ts.index[-1]], [t["exit_price"]],
                       color=color, s=60, zorder=5, marker="v")

    entry_patch = mpatches.Patch(color="#26c6da", label="Entry")
    win_patch = mpatches.Patch(color="#66bb6a", label="Exit TP")
    loss_patch = mpatches.Patch(color="#ef5350", label="Exit Loss/Timeout")
    ax.legend(handles=[entry_patch, win_patch, loss_patch] +
              ax.get_legend_handles_labels()[0][1:],
              facecolor="#1a1a2e", labelcolor="white", fontsize=8)
    ax.set_title(f"Price + Signals — {best_sym} (best performing symbol, no stop)",
                 color="white", fontsize=13)
    ax.set_ylabel("Price ($)", color="#cccccc")
    ax.set_xlabel("Date", color="#cccccc")
    plt.tight_layout()
    plt.savefig("backtest_signals.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"  Saved: backtest_signals.png  (symbol: {best_sym})")


def plot_monthly_returns(trades_df: pd.DataFrame):
    if trades_df.empty:
        return
    trades_df = trades_df.copy()
    trades_df["exit_date"] = pd.to_datetime(trades_df["exit_date"])
    trades_df["year"] = trades_df["exit_date"].dt.year
    trades_df["month"] = trades_df["exit_date"].dt.month

    monthly = trades_df.groupby(["year", "month"])["pnl_pct"].sum().reset_index()
    if monthly.empty:
        return

    years = sorted(monthly["year"].unique())
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                   "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    data = np.full((len(years), 12), np.nan)
    for _, row in monthly.iterrows():
        yi = years.index(row["year"])
        mi = int(row["month"]) - 1
        data[yi, mi] = row["pnl_pct"]

    vmax = np.nanmax(np.abs(data)) if not np.all(np.isnan(data)) else 1.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

    fig, ax = plt.subplots(figsize=(14, max(3, len(years) * 1.2)))
    fig.patch.set_facecolor("#0f0f1a")
    ax.set_facecolor("#0f0f1a")

    im = ax.imshow(data, cmap="RdYlGn", norm=norm, aspect="auto")
    ax.set_xticks(range(12))
    ax.set_xticklabels(month_names, color="#cccccc")
    ax.set_yticks(range(len(years)))
    ax.set_yticklabels([str(y) for y in years], color="#cccccc")
    ax.tick_params(colors="#cccccc")

    for yi in range(len(years)):
        for mi in range(12):
            val = data[yi, mi]
            if not np.isnan(val):
                ax.text(mi, yi, f"{val:.2f}%", ha="center", va="center",
                        fontsize=8, color="black" if abs(val) < vmax * 0.6 else "white")

    plt.colorbar(im, ax=ax, label="Total P&L %")
    ax.set_title("Monthly Returns Heatmap — 0.48% Strategy", color="white", fontsize=13)
    for spine in ax.spines.values():
        spine.set_edgecolor("#333355")

    plt.tight_layout()
    plt.savefig("backtest_monthly.png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print("  Saved: backtest_monthly.png")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("\n" + "=" * 60)
    print("  0.48% COMPOUNDING STRATEGY — BACKTEST + STOP ANALYSIS")
    print("=" * 60)

    bars_15m = fetch_15m(SYMBOLS)
    bars_daily = fetch_daily(SYMBOLS)
    blackouts = fetch_earnings_blackouts(SYMBOLS)

    if not bars_15m:
        print("ERROR: No 15-min data available.")
        return

    # --- Primary backtest (no stop, exact live bot behaviour) ---
    print("\nRunning primary backtest (no stop)...")
    trades_df, equity_curve = run_backtest(bars_15m, bars_daily, blackouts,
                                           stop_pct=None)
    compute_metrics(trades_df, equity_curve, verbose=True)

    trades_df.to_csv("backtest_trades.csv", index=False)
    print(f"\n  Saved: backtest_trades.csv  ({len(trades_df)} trades, MAE column included)")

    print("\nGenerating base charts...")
    plot_equity_curve(equity_curve, trades_df)
    plot_signals(bars_15m, trades_df)
    plot_monthly_returns(trades_df)

    # --- Stop comparison ---
    scenarios, equity_curves = run_stop_comparison(bars_15m, bars_daily, blackouts)

    print("\nGenerating stop comparison chart...")
    plot_stop_comparison(equity_curves)

    print("\nDone.\n")


if __name__ == "__main__":
    main()
