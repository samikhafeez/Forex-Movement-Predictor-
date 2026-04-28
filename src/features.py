"""
features.py — Technical indicator feature engineering.

All indicators are computed from scratch using pandas/numpy (no TA-Lib
dependency) so the project runs anywhere with only standard packages.

Indicators implemented:
  Trend     : SMA, EMA, MACD, MACD histogram, ADX
  Momentum  : RSI, Stochastic %K/%D, Rate of Change (ROC), Williams %R
  Volatility: Bollinger Bands (width, %B), ATR, Historical Volatility
  Volume    : OBV, Volume SMA ratio
  Price     : Log returns, candle body size, upper/lower shadow
  Lags      : Lagged close returns, lagged RSI
  Target    : Binary direction label (1 = price up N days ahead)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import cfg
from src.utils import get_logger, timer

logger = get_logger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Low-level indicator functions (each returns a pd.Series)
# ─────────────────────────────────────────────────────────────────────────────

def sma(series: pd.Series, period: int) -> pd.Series:
    return series.rolling(period).mean().rename(f"SMA_{period}")


def ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean().rename(f"EMA_{period}")


def rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's RSI."""
    delta = series.diff()
    gain  = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss  = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs    = gain / loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).rename("RSI")


def macd(
    series: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """Return MACD line, signal line, and histogram."""
    fast_ema   = series.ewm(span=fast,   adjust=False).mean()
    slow_ema   = series.ewm(span=slow,   adjust=False).mean()
    macd_line  = (fast_ema - slow_ema).rename("MACD")
    signal_line = macd_line.ewm(span=signal, adjust=False).mean().rename("MACD_signal")
    histogram  = (macd_line - signal_line).rename("MACD_hist")
    return pd.concat([macd_line, signal_line, histogram], axis=1)


def bollinger_bands(
    series: pd.Series,
    period: int = 20,
    n_std: float = 2.0,
) -> pd.DataFrame:
    """Upper band, lower band, bandwidth, and %B."""
    mid   = series.rolling(period).mean()
    std   = series.rolling(period).std(ddof=0)
    upper = (mid + n_std * std).rename("BB_upper")
    lower = (mid - n_std * std).rename("BB_lower")
    width = ((upper - lower) / mid).rename("BB_width")
    pct_b = ((series - lower) / (upper - lower)).rename("BB_pctB")
    return pd.concat([upper, lower, width, pct_b], axis=1)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range."""
    high, low, prev_close = df["High"], df["Low"], df["Close"].shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean().rename("ATR")


def stochastic(
    df: pd.DataFrame,
    k_period: int = 14,
    d_period: int = 3,
) -> pd.DataFrame:
    """Stochastic oscillator %K and %D."""
    low_min  = df["Low"].rolling(k_period).min()
    high_max = df["High"].rolling(k_period).max()
    k = (100 * (df["Close"] - low_min) / (high_max - low_min)).rename("Stoch_K")
    d = k.rolling(d_period).mean().rename("Stoch_D")
    return pd.concat([k, d], axis=1)


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average Directional Index (trend strength 0–100)."""
    high, low, close = df["High"], df["Low"], df["Close"]
    prev_high  = high.shift(1)
    prev_low   = low.shift(1)
    prev_close = close.shift(1)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low  - prev_close).abs(),
    ], axis=1).max(axis=1)

    plus_dm  = (high - prev_high).clip(lower=0)
    minus_dm = (prev_low - low).clip(lower=0)
    # Zero out where the other is larger
    cond = plus_dm >= minus_dm
    plus_dm  = plus_dm.where(cond, 0)
    minus_dm = minus_dm.where(~cond, 0)

    smooth_tr   = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_di     = 100 * plus_dm.ewm(alpha=1 / period, adjust=False).mean() / smooth_tr
    minus_di    = 100 * minus_dm.ewm(alpha=1 / period, adjust=False).mean() / smooth_tr
    dx          = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / period, adjust=False).mean().rename("ADX")


def roc(series: pd.Series, period: int = 10) -> pd.Series:
    """Rate of Change (%)."""
    return ((series - series.shift(period)) / series.shift(period) * 100).rename(f"ROC_{period}")


def williams_r(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Williams %R."""
    high_max = df["High"].rolling(period).max()
    low_min  = df["Low"].rolling(period).min()
    wr = -100 * (high_max - df["Close"]) / (high_max - low_min)
    return wr.rename("Williams_R")


def obv(df: pd.DataFrame) -> pd.Series:
    """On-Balance Volume."""
    direction = np.sign(df["Close"].diff()).fillna(0)
    return (direction * df["Volume"]).cumsum().rename("OBV")


def historical_volatility(series: pd.Series, period: int = 20) -> pd.Series:
    """Annualised historical volatility from log returns."""
    log_ret = np.log(series / series.shift(1))
    return (log_ret.rolling(period).std() * np.sqrt(252)).rename("HV_20")


# ─────────────────────────────────────────────────────────────────────────────
# Master feature builder
# ─────────────────────────────────────────────────────────────────────────────

@timer
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all technical indicators to *df* (which must have OHLCV columns).

    Returns a new DataFrame with the original columns plus all features.
    Drops the initial NaN rows introduced by rolling windows.
    """
    out = df.copy()

    # ── Guarantee a plain DatetimeIndex so .dayofweek / .month work ──────────
    # This catches DataFrames loaded from cached CSVs where parse_dates may
    # have produced a plain Index instead of a DatetimeIndex.
    if not isinstance(out.index, pd.DatetimeIndex):
        out.index = pd.to_datetime(out.index)
    if out.index.tz is not None:
        out.index = out.index.tz_convert("UTC").tz_localize(None)
    out.index.name = "Date"
    close = out["Close"]

    # ── Trend ─────────────────────────────────────────────────────────────────
    for p in cfg.sma_periods:
        out[f"SMA_{p}"] = sma(close, p)
        out[f"Price_vs_SMA{p}"] = (close / out[f"SMA_{p}"] - 1) * 100

    for p in cfg.ema_periods:
        out[f"EMA_{p}"] = ema(close, p)

    macd_df = macd(close, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    out = pd.concat([out, macd_df], axis=1)

    out["ADX"] = adx(df)

    # ── Momentum ──────────────────────────────────────────────────────────────
    out["RSI"]        = rsi(close, cfg.rsi_period)
    out["RSI_signal"] = (out["RSI"] > 70).astype(int) - (out["RSI"] < 30).astype(int)

    stoch_df = stochastic(df, cfg.stoch_k_period, cfg.stoch_d_period)
    out = pd.concat([out, stoch_df], axis=1)

    out["ROC_5"]  = roc(close, 5)
    out["ROC_10"] = roc(close, 10)
    out["ROC_20"] = roc(close, 20)

    out["Williams_R"] = williams_r(df)

    # ── Volatility ────────────────────────────────────────────────────────────
    bb_df = bollinger_bands(close, cfg.bb_period, cfg.bb_std)
    out = pd.concat([out, bb_df], axis=1)

    out["ATR"]  = atr(df, cfg.atr_period)
    out["HV_20"] = historical_volatility(close)


    # ── Volume ────────────────────────────────────────────────────────────────
    out["OBV"] = obv(df)

    if df["Volume"].fillna(0).sum() == 0:
        out["Volume_ratio"] = 1.0
    else:
        vol_sma20 = df["Volume"].rolling(20).mean()
        out["Volume_ratio"] = (df["Volume"] / vol_sma20).replace([np.inf, -np.inf], np.nan)
    # ── Price structure ───────────────────────────────────────────────────────
    out["Log_return"]    = np.log(close / close.shift(1))
    out["Body_size"]     = ((df["Close"] - df["Open"]) / df["Open"] * 100).abs()
    out["Upper_shadow"]  = (df["High"] - df[["Open", "Close"]].max(axis=1)) / df["Open"] * 100
    out["Lower_shadow"]  = (df[["Open", "Close"]].min(axis=1) - df["Low"]) / df["Open"] * 100
    out["High_Low_range"] = (df["High"] - df["Low"]) / df["Low"] * 100

    # ── Lag features ──────────────────────────────────────────────────────────
    for lag in cfg.lag_periods:
        out[f"Return_lag{lag}"]  = out["Log_return"].shift(lag)
        out[f"RSI_lag{lag}"]     = out["RSI"].shift(lag)
        out[f"MACD_hist_lag{lag}"] = out["MACD_hist"].shift(lag)

    # ── Day-of-week (categorical) ─────────────────────────────────────────────
    out["DayOfWeek"] = out.index.dayofweek
    out["Month"]     = out.index.month

    # ── Target label ─────────────────────────────────────────────────────────
    fwd_return = close.pct_change(cfg.target_horizon).shift(-cfg.target_horizon)
    out["Target"] = (fwd_return > cfg.target_threshold).astype(int)
    out["Fwd_return"] = fwd_return   # keep raw return for regression / backtest

    # ── Drop rows with NaN (intro period of rolling windows + last N rows for target)
    before = len(out)
    out = out.dropna()
    logger.info(
        "Features built: %d columns, %d rows (dropped %d NaN rows)",
        len(out.columns), len(out), before - len(out),
    )
    return out


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return all feature column names (excludes OHLCV, Target, Fwd_return)."""
    exclude = {"Open", "High", "Low", "Close", "Volume", "Target", "Fwd_return"}
    return [c for c in df.columns if c not in exclude]
