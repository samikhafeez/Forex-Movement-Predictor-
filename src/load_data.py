"""
load_data.py — Data ingestion and preprocessing pipeline.

Data sources (all free):
  - yfinance Ticker.history() : Primary method — most reliable for forex =X tickers
  - yfinance yf.download()    : Fallback #1
  - Stooq (pandas-datareader) : Fallback #2 — no API key, very stable

Why Ticker.history() over yf.download()?
  yfinance >= 0.2.x changed the Yahoo Finance backend.  For forex =X tickers,
  yf.download() raises YFTzMissingError ("possibly delisted; No timezone found")
  because it hits a different Yahoo endpoint than Ticker.history().
  Ticker.history() uses the v8 chart API which reliably returns forex data.

Pipeline:
  download → validate → clean → cache to CSV → return DataFrame
"""

from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from src.config import cfg
from src.utils import get_logger, timer

warnings.filterwarnings("ignore")
logger = get_logger(__name__)

# ── Column name normalisation ─────────────────────────────────────────────────

_OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]


# ── Strategy 1: Ticker.history() ─────────────────────────────────────────────

def _download_via_ticker(symbol: str, start: str, end: str, interval: str) -> pd.DataFrame:
    """
    Use yf.Ticker.history() — the v8 chart API.
    This is the most reliable path for forex =X tickers in yfinance >= 0.2.x.
    """
    ticker = yf.Ticker(symbol)
    raw = ticker.history(start=start, end=end, interval=interval,
                         auto_adjust=True, raise_errors=True)
    if raw.empty:
        raise ValueError("Ticker.history() returned empty DataFrame")
    return raw


# ── Strategy 2: yf.download() ────────────────────────────────────────────────

def _download_via_download(symbol: str, start: str, end: str, interval: str) -> pd.DataFrame:
    """
    Fallback to yf.download(). Works on some yfinance builds / network configs.
    Passes multi_level_index=False (yfinance >= 0.2.50) to avoid MultiIndex columns.
    """
    kwargs: dict = dict(start=start, end=end, interval=interval,
                        auto_adjust=True, progress=False)
    # multi_level_index was added in 0.2.50 — pass it if supported
    try:
        raw = yf.download(symbol, multi_level_index=False, **kwargs)
    except TypeError:
        raw = yf.download(symbol, **kwargs)

    if raw.empty:
        raise ValueError("yf.download() returned empty DataFrame")

    # Flatten MultiIndex columns if still present
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    return raw


# ── Strategy 3: Stooq via pandas-datareader ──────────────────────────────────

def _download_via_stooq(symbol: str, start: str, end: str) -> pd.DataFrame:
    """
    Fallback to Stooq (pandas-datareader).  No API key required.
    Stooq symbol format: EURUSD → 'eurusd' (lowercase, no =X suffix).
    Stooq does not provide Volume for forex, so Volume is set to 0.
    """
    try:
        import pandas_datareader.data as web
    except ImportError:
        raise ImportError("pandas-datareader not installed. Run: pip install pandas-datareader")

    # Convert yfinance symbol format → Stooq format: 'EURUSD=X' → 'eurusd'
    stooq_sym = symbol.replace("=X", "").replace("/", "").lower()
    logger.info("Trying Stooq with symbol '%s' …", stooq_sym)
    raw = web.DataReader(stooq_sym, "stooq", start=start, end=end)

    if raw.empty:
        raise ValueError(f"Stooq returned empty DataFrame for '{stooq_sym}'")

    raw = raw.sort_index()
    raw["Volume"] = 0
    return raw


# ── Primary loader: tries all three strategies in order ──────────────────────

@timer
def download_forex(
    symbol: str,
    start: str | None = None,
    end: str | None = None,
    interval: str | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Download OHLCV data for *symbol* with automatic fallback.

    Strategy order:
      1. yf.Ticker.history()          — most reliable for forex
      2. yf.download()                — classic approach
      3. Stooq (pandas-datareader)    — independent data source

    Args:
        symbol    : yfinance ticker e.g. 'EURUSD=X'
        start     : Start date 'YYYY-MM-DD'
        end       : End date   'YYYY-MM-DD'
        interval  : Bar size ('1d', '1h', '1wk')
        use_cache : Load from CSV cache when available (skips all network calls)

    Returns:
        Cleaned DataFrame with [Open, High, Low, Close, Volume] indexed by Date.
    """
    start    = start    or cfg.start_date
    end      = end      or cfg.end_date
    interval = interval or cfg.interval

    # Sanitise symbol for filename
    safe_name = symbol.replace("=", "").replace("/", "")
    cache_path = cfg.raw_data_dir / f"{safe_name}_{interval}_{start}_{end}.csv"

    # ── Cache hit ─────────────────────────────────────────────────────────────
    if use_cache and cache_path.exists():
        logger.info("Loading cached data for %s from %s", symbol, cache_path)
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        # parse_dates=True doesn't always produce a DatetimeIndex when the
        # column name isn't recognised — force-convert to be safe.
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
        df.index.name = "Date"
        return df

    logger.info("Downloading %s  [%s → %s]  interval=%s", symbol, start, end, interval)

    # ── Try each strategy ─────────────────────────────────────────────────────
    strategies = [
        ("Ticker.history()",    lambda: _download_via_ticker(symbol, start, end, interval)),
        ("yf.download()",       lambda: _download_via_download(symbol, start, end, interval)),
        ("Stooq fallback",      lambda: _download_via_stooq(symbol, start, end)),
    ]

    raw = None
    last_error = None
    for strategy_name, strategy_fn in strategies:
        try:
            logger.info("  → trying %s …", strategy_name)
            raw = strategy_fn()
            logger.info("  ✓ %s succeeded (%d rows)", strategy_name, len(raw))
            break
        except Exception as exc:
            logger.warning("  ✗ %s failed: %s", strategy_name, exc)
            last_error = exc
            time.sleep(0.5)   # brief pause before next attempt

    if raw is None or (hasattr(raw, "empty") and raw.empty):
        raise ValueError(
            f"All download strategies failed for '{symbol}'.\n"
            f"Last error: {last_error}\n\n"
            f"Troubleshooting:\n"
            f"  1. Upgrade yfinance:  pip install 'yfinance>=0.2.54'\n"
            f"  2. Check internet connection\n"
            f"  3. Try a different symbol (e.g. 'GBPUSD=X')\n"
            f"  4. Check Yahoo Finance directly: https://finance.yahoo.com/quote/{symbol}"
        )

    df = _clean(raw)
    df.to_csv(cache_path)
    logger.info("Saved cache → %s  (%d rows)", cache_path, len(df))
    return df


def download_multiple(
    symbols: list[str] | None = None,
    **kwargs,
) -> dict[str, pd.DataFrame]:
    """Download data for multiple symbols. Returns {symbol: DataFrame}."""
    symbols = symbols or cfg.symbols
    result = {}
    for sym in symbols:
        try:
            result[sym] = download_forex(sym, **kwargs)
            logger.info("  ✓ %s  (%d rows)", sym, len(result[sym]))
        except Exception as exc:
            logger.warning("  ✗ %s failed: %s", sym, exc)
    return result


# ── Alternative loader: Alpha Vantage ────────────────────────────────────────

def download_alphavantage(symbol: str, api_key: str, outputsize: str = "full") -> pd.DataFrame:
    """
    Download daily forex data from Alpha Vantage.

    Requires a free API key from https://www.alphavantage.co/support/#api-key
    Rate limit: 5 requests/minute, 500/day on the free tier.

    Args:
        symbol    : Pair in AV format e.g. 'EURUSD'
        api_key   : Your Alpha Vantage API key
        outputsize: 'full' (~20 years) or 'compact' (100 days)
    """
    import requests

    from_sym, to_sym = symbol[:3], symbol[3:6]
    url = (
        "https://www.alphavantage.co/query"
        f"?function=FX_DAILY&from_symbol={from_sym}&to_symbol={to_sym}"
        f"&outputsize={outputsize}&apikey={api_key}&datatype=csv"
    )
    logger.info("Fetching Alpha Vantage %s …", symbol)
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()

    from io import StringIO
    df = pd.read_csv(StringIO(resp.text), index_col=0, parse_dates=True)
    df.index.name = "Date"
    df.columns = ["Open", "High", "Low", "Close"]
    df["Volume"] = 0
    df = df.sort_index()
    return _clean(df)


# ── Cleaning ──────────────────────────────────────────────────────────────────

def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardise and clean a raw OHLCV DataFrame.

    Steps:
      1. Keep only OHLCV columns (handle missing Volume gracefully).
      2. Drop rows where Close is NaN.
      3. Forward-fill remaining NaNs (weekend gaps in intraday, etc.).
      4. Remove duplicate index entries.
      5. Sort by date ascending.
      6. Ensure positive prices.
    """
    # ── Ensure a plain DatetimeIndex (strip timezone if present) ─────────────
    # yfinance Ticker.history() returns tz-aware timestamps (America/New_York
    # or UTC).  We strip tz so the index is naive UTC, which serialises cleanly
    # to CSV and is compatible with .dayofweek / .month in features.py.
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_convert("UTC").tz_localize(None)
    df.index.name = "Date"

    # Ensure expected columns exist
    present = [c for c in _OHLCV_COLS if c in df.columns]
    df = df[present].copy()

    if "Volume" not in df.columns:
        df["Volume"] = 0

    df = df[_OHLCV_COLS]

    # Drop NaN closes
    before = len(df)
    df = df.dropna(subset=["Close"])
    dropped = before - len(df)
    if dropped:
        logger.debug("Dropped %d rows with NaN Close", dropped)

    # Forward-fill tiny gaps
    df = df.ffill()

    # Deduplicate and sort
    df = df[~df.index.duplicated(keep="last")]
    df = df.sort_index()

    # Sanity: positive prices
    assert (df["Close"] > 0).all(), "Negative or zero Close prices detected"

    logger.info("Data cleaned: %d rows, %s → %s",
                len(df), df.index[0].date(), df.index[-1].date())
    return df


# ── Train / val / test split ──────────────────────────────────────────────────

def time_split(
    df: pd.DataFrame,
    test_size: float | None = None,
    val_size: float | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Chronological split into train / val / test sets.

    No shuffling — this preserves temporal order and prevents lookahead bias.
    """
    test_size = test_size or cfg.test_size
    val_size  = val_size  or cfg.val_size
    n = len(df)

    n_test  = int(n * test_size)
    n_val   = int(n * val_size)
    n_train = n - n_test - n_val

    train = df.iloc[:n_train]
    val   = df.iloc[n_train : n_train + n_val]
    test  = df.iloc[n_train + n_val :]

    logger.info(
        "Split → train=%d  val=%d  test=%d  (%.0f / %.0f / %.0f %%)",
        len(train), len(val), len(test),
        100 * len(train) / n, 100 * len(val) / n, 100 * len(test) / n,
    )
    return train, val, test


# ── Convenience: load-or-download ────────────────────────────────────────────

def get_data(symbol: str | None = None, **kwargs) -> pd.DataFrame:
    """Top-level convenience function used by other modules."""
    return download_forex(symbol or cfg.primary_symbol, **kwargs)
