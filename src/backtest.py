"""
backtest.py — Signal-based backtesting engine.

Strategy:
  - Long  (buy)  when model predicts 1 (price goes UP)
  - Short (sell) when model predicts 0 (price goes DOWN) [optional]
  - Applies transaction cost per trade
  - No leverage, no stop-loss (extendable)

Metrics reported:
  - Total return
  - Annualised return
  - Sharpe ratio
  - Sortino ratio
  - Maximum drawdown
  - Win rate
  - Number of trades

Usage:
    from src.backtest import run_backtest, plot_equity_curve
    results = run_backtest(signals, prices)
    fig = plot_equity_curve(results)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import cfg
from src.utils import get_logger

logger = get_logger(__name__)

TRADING_DAYS_PER_YEAR = 252


# ── Core backtest function ────────────────────────────────────────────────────

def run_backtest(
    signals: np.ndarray | pd.Series,
    prices: pd.Series,
    long_only: bool = True,
    initial_capital: float | None = None,
    transaction_cost: float | None = None,
) -> dict:
    """
    Simulate a trading strategy driven by model *signals*.

    Args:
        signals          : Array of 1 (go long) or 0 (go short / stay flat).
                           Length must equal len(prices).
        prices           : Close price series with DatetimeIndex.
        long_only        : If True, signal=0 means flat (not short).
        initial_capital  : Starting capital in base currency.
        transaction_cost : Per-trade cost as a fraction of trade value.

    Returns:
        Dict with equity_curve, trade_log, and performance metrics.
    """
    initial_capital  = initial_capital  or cfg.initial_capital
    transaction_cost = transaction_cost or cfg.transaction_cost

    if isinstance(signals, np.ndarray):
        signals = pd.Series(signals, index=prices.index)

    # Align indices
    signals, prices = signals.align(prices, join="inner")
    n = len(prices)

    # Daily returns of the underlying asset
    asset_returns = prices.pct_change().fillna(0.0)

    # Strategy returns: long → full asset return; flat/short → 0 (or negative)
    if long_only:
        position = signals.astype(float)          # 1 = long, 0 = flat
    else:
        position = signals.map({1: 1.0, 0: -1.0}) # 1 = long, -1 = short

    # Transaction cost: charged on days where position changes
    position_change = position.diff().abs().fillna(0.0)
    cost_series     = position_change * transaction_cost

    strategy_returns = (position.shift(1).fillna(0.0) * asset_returns) - cost_series

    # Equity curve
    equity = initial_capital * (1 + strategy_returns).cumprod()
    equity.iloc[0] = initial_capital

    # Buy-and-hold benchmark
    bnh_equity = initial_capital * (1 + asset_returns).cumprod()
    bnh_equity.iloc[0] = initial_capital

    # ── Performance metrics ───────────────────────────────────────────────────
    total_return      = float(equity.iloc[-1] / initial_capital - 1)
    bnh_return        = float(bnh_equity.iloc[-1] / initial_capital - 1)

    n_years = n / TRADING_DAYS_PER_YEAR
    annual_return = (1 + total_return) ** (1 / n_years) - 1 if n_years > 0 else 0.0

    # Sharpe (annualised, risk-free = 0)
    daily_mean = strategy_returns.mean()
    daily_std  = strategy_returns.std()
    sharpe = (daily_mean / daily_std * np.sqrt(TRADING_DAYS_PER_YEAR)
              if daily_std > 0 else 0.0)

    # Sortino
    downside = strategy_returns[strategy_returns < 0].std()
    sortino  = (daily_mean / downside * np.sqrt(TRADING_DAYS_PER_YEAR)
                if downside > 0 else 0.0)

    # Max drawdown
    rolling_max = equity.cummax()
    drawdown    = (equity - rolling_max) / rolling_max
    max_dd      = float(drawdown.min())

    # Win rate (count profitable trading days)
    winning_days = (strategy_returns[strategy_returns != 0] > 0).mean()
    n_trades     = int(position_change.sum())

    # Trade log: record each position entry / exit
    trade_log = _build_trade_log(position, prices, strategy_returns)

    metrics = {
        "total_return":    round(total_return * 100, 2),      # %
        "bnh_return":      round(bnh_return * 100, 2),        # %
        "annual_return":   round(annual_return * 100, 2),     # %
        "sharpe_ratio":    round(float(sharpe), 3),
        "sortino_ratio":   round(float(sortino), 3),
        "max_drawdown":    round(max_dd * 100, 2),            # %
        "win_rate":        round(float(winning_days) * 100, 2),  # %
        "n_trades":        n_trades,
        "final_equity":    round(float(equity.iloc[-1]), 2),
    }

    logger.info(
        "Backtest → return=%.2f%%  BnH=%.2f%%  Sharpe=%.3f  MaxDD=%.2f%%  trades=%d",
        metrics["total_return"], metrics["bnh_return"],
        metrics["sharpe_ratio"],  metrics["max_drawdown"],
        metrics["n_trades"],
    )

    return {
        "metrics":          metrics,
        "equity_curve":     equity,
        "bnh_equity":       bnh_equity,
        "drawdown":         drawdown,
        "strategy_returns": strategy_returns,
        "asset_returns":    asset_returns,
        "trade_log":        trade_log,
    }


def _build_trade_log(
    position: pd.Series,
    prices: pd.Series,
    strategy_returns: pd.Series,
) -> pd.DataFrame:
    """Build a simple trade log DataFrame."""
    changes = position.diff().fillna(0)
    entries = prices[changes != 0].copy()

    records = []
    for date, price in entries.items():
        pos = position[date]
        ret = strategy_returns[date]
        records.append({
            "date":       date,
            "price":      round(float(price), 6),
            "position":   "LONG" if pos == 1 else ("SHORT" if pos == -1 else "FLAT"),
            "day_return": round(float(ret) * 100, 4),
        })
    return pd.DataFrame(records)


# ── Plotly equity curve ───────────────────────────────────────────────────────

def plot_equity_curve(
    backtest_result: dict,
    model_name: str = "Strategy",
    save_path: Path | None = None,
) -> go.Figure:
    """
    Two-panel chart: equity curve (top) + drawdown (bottom).
    """
    eq   = backtest_result["equity_curve"]
    bnh  = backtest_result["bnh_equity"]
    dd   = backtest_result["drawdown"] * 100   # to %

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.7, 0.3],
        subplot_titles=[f"Equity Curve — {model_name}", "Drawdown (%)"],
        vertical_spacing=0.08,
    )

    fig.add_trace(go.Scatter(x=eq.index, y=eq.values, name=model_name,
                              line=dict(color="#00b4d8", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=bnh.index, y=bnh.values, name="Buy & Hold",
                              line=dict(color="#adb5bd", width=1.5, dash="dot")), row=1, col=1)
    fig.add_trace(go.Scatter(x=dd.index, y=dd.values, name="Drawdown",
                              fill="tozeroy", line=dict(color="#e63946", width=1),
                              fillcolor="rgba(230,57,70,0.2)"), row=2, col=1)

    m = backtest_result["metrics"]
    annotation = (
        f"Total Return: {m['total_return']}% | "
        f"Sharpe: {m['sharpe_ratio']} | "
        f"Max DD: {m['max_drawdown']}% | "
        f"Trades: {m['n_trades']}"
    )
    fig.update_layout(
        title=annotation,
        template=cfg.chart_theme,
        height=600,
        showlegend=True,
        legend=dict(x=0.01, y=0.99),
        yaxis_title="Portfolio Value ($)",
        yaxis2_title="Drawdown (%)",
    )

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.write_html(str(save_path))
        logger.info("Equity curve saved → %s", save_path)

    return fig


# ── Compare models ────────────────────────────────────────────────────────────

def compare_strategies(results_list: list[dict], names: list[str]) -> pd.DataFrame:
    """
    Tabulate backtest metrics for multiple models side by side.
    """
    rows = []
    for name, r in zip(names, results_list):
        row = {"Model": name}
        row.update(r["metrics"])
        rows.append(row)
    df = pd.DataFrame(rows).set_index("Model")
    logger.info("\nStrategy comparison:\n%s", df.to_string())
    return df
