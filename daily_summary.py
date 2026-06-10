#!/usr/bin/env python3
"""Daily summary: open position status, closed-trade stats, and the equity
curve from trades.csv.

Usage:  python daily_summary.py
"""
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
from dotenv import load_dotenv

import config
import persistence

ET = ZoneInfo("America/New_York")


def fetch_current_price(symbol: str):
    """Latest trade price via Alpaca; returns None if keys/network unavailable."""
    try:
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockLatestTradeRequest
        from alpaca.data.enums import DataFeed

        load_dotenv()
        api_key = os.getenv("ALPACA_API_KEY")
        secret_key = os.getenv("ALPACA_SECRET_KEY")
        if not api_key or not secret_key:
            return None
        feed_name = (os.getenv("ALPACA_DATA_FEED") or "iex").lower()
        feed = DataFeed.SIP if feed_name == "sip" else DataFeed.IEX
        client = StockHistoricalDataClient(api_key, secret_key)
        trade = client.get_stock_latest_trade(
            StockLatestTradeRequest(symbol_or_symbols=symbol, feed=feed))
        return float(trade[symbol].price)
    except Exception:
        return None


def print_open_position():
    print("=" * 64)
    print("OPEN POSITION")
    print("=" * 64)
    state = persistence.load_state()
    ot = state.get("open_trade")
    if not ot:
        print("  (flat -- no open position)")
        return

    entry_price = float(ot["entry_price"])
    entry_time = datetime.fromisoformat(ot["entry_time"])
    days_held = (datetime.now(tz=ET).date() - entry_time.date()).days
    mae_pct = (float(ot["lowest_low"]) / entry_price - 1.0) * 100.0
    mfe_pct = (float(ot["highest_high"]) / entry_price - 1.0) * 100.0

    print(f"  Symbol:          {ot['symbol']}  (trade #{ot['trade_id']})")
    print(f"  Entry:           {entry_price:.4f} on {ot['entry_date']} "
          f"({float(ot['qty'])} shares)")
    print(f"  TP (GTC limit):  {float(ot['tp_price']):.2f} (+{config.TP_PCT*100:.2f}%)")

    price = fetch_current_price(ot["symbol"])
    if price is not None:
        upnl = (price / entry_price - 1.0) * 100.0
        print(f"  Current price:   {price:.4f}  ->  unrealized P&L: {upnl:+.3f}%")
    else:
        print("  Current price:   (unavailable -- check .env keys / network)")
    print(f"  Current MAE:     {mae_pct:+.3f}%   (MFE: {mfe_pct:+.3f}%)")
    print(f"  Days held:       {days_held}")


def print_closed_stats():
    print()
    print("=" * 64)
    print("CLOSED TRADES")
    print("=" * 64)
    if not os.path.exists(config.TRADES_CSV):
        print("  (no closed trades yet)")
        return None
    df = pd.read_csv(config.TRADES_CSV)
    if df.empty:
        print("  (no closed trades yet)")
        return None

    # Compounded total return: product of per-trade returns (100% of equity
    # is deployed in every trade, so this matches the account path).
    total_return = ((1 + df["pnl_pct"] / 100.0).prod() - 1.0) * 100.0
    tc = pd.to_numeric(df["time_confidence"], errors="coerce")

    print(f"  Trades closed:           {len(df)}")
    print(f"  Total return (compound): {total_return:+.3f}%")
    print(f"  Total P&L dollars:       ${df['pnl_dollars'].sum():,.2f}")
    print(f"  Average days held:       {df['days_held'].mean():.2f}")
    print(f"  Average MAE:             {df['max_adverse_excursion_pct'].mean():+.3f}%")
    print(f"  Worst MAE:               {df['max_adverse_excursion_pct'].min():+.3f}%")
    print(f"  Average time_confidence: {tc.mean():.3f}")
    print(f"  Touched +0.40% first:    "
          f"{df['touched_040'].astype(str).str.lower().isin(['true', '1']).mean()*100:.1f}% of trades")
    return df


def print_equity_curve(df: pd.DataFrame):
    print()
    print("=" * 64)
    print("EQUITY CURVE (account_equity_after per closed trade)")
    print("=" * 64)
    eq = pd.to_numeric(df["account_equity_after"], errors="coerce").dropna()
    if eq.empty:
        print("  (no equity data recorded)")
        return
    lo, hi = eq.min(), eq.max()
    span = (hi - lo) or 1.0
    width = 40
    for idx in eq.index:
        row = df.loc[idx]
        bar = "#" * (1 + int((eq[idx] - lo) / span * (width - 1)))
        print(f"  #{int(row['trade_id']):<4} {row['exit_date']}  "
              f"${eq[idx]:>12,.2f}  |{bar}")


def main():
    print(f"\nDaily summary -- {datetime.now(tz=ET).strftime('%Y-%m-%d %H:%M %Z')}\n")
    print_open_position()
    df = print_closed_stats()
    if df is not None:
        print_equity_curve(df)
    print()


if __name__ == "__main__":
    sys.exit(main())
