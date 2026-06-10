"""Indicator math, implemented explicitly with pandas (no TA library).

- EMA: standard exponential moving average, alpha = 2 / (period + 1).
- RSI: Wilder's RSI -- gains/losses smoothed with Wilder's recursive
  smoothing (alpha = 1 / period), which pandas ewm(alpha=1/period,
  adjust=False) reproduces exactly.
"""
import pandas as pd


def ema(series: pd.Series, period: int) -> pd.Series:
    """Exponential moving average over a price series."""
    return series.ewm(span=period, adjust=False).mean()


def rsi_wilder(close: pd.Series, period: int = 14) -> pd.Series:
    """RSI using Wilder's smoothing.

    avg_gain[i] = (avg_gain[i-1] * (period-1) + gain[i]) / period
    which is an EWM with alpha = 1/period.
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()

    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss is zero, RS is inf and RSI should be 100.
    rsi = rsi.fillna(100.0).where(avg_loss != 0, 100.0)
    # Before any price movement exists both averages are 0 -> undefined; mark 50.
    rsi = rsi.where(~((avg_gain == 0) & (avg_loss == 0)), 50.0)
    return rsi
