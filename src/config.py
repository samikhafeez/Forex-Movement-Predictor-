"""
config.py — Central configuration for the Forex Movement Prediction system.

All tunable parameters are defined here so every module stays DRY.
Import: from src.config import cfg
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path

# ── Project root ──────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    # ── Data ──────────────────────────────────────────────────────────────────
    symbols: list[str] = field(default_factory=lambda: [
        "EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "USDCAD=X"
    ])
    primary_symbol: str = "EURUSD=X"
    start_date: str = "2018-01-01"
    end_date: str = "2024-12-31"
    interval: str = "1d"              # yfinance interval: 1d, 1h, etc.

    # ── Paths ─────────────────────────────────────────────────────────────────
    raw_data_dir: Path = ROOT / "data" / "raw"
    processed_data_dir: Path = ROOT / "data" / "processed"
    models_dir: Path = ROOT / "models"
    reports_dir: Path = ROOT / "reports"

    # ── Feature engineering ───────────────────────────────────────────────────
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    bb_period: int = 20
    bb_std: float = 2.0
    sma_periods: list[int] = field(default_factory=lambda: [10, 20, 50, 200])
    ema_periods: list[int] = field(default_factory=lambda: [9, 21, 55])
    atr_period: int = 14
    stoch_k_period: int = 14
    stoch_d_period: int = 3
    lag_periods: list[int] = field(default_factory=lambda: [1, 2, 3, 5, 10])

    # ── Target ────────────────────────────────────────────────────────────────
    target_horizon: int = 1           # predict N-day-ahead direction
    target_threshold: float = 0.0     # % change threshold for up/down (0 = any move)

    # ── Train / test split ────────────────────────────────────────────────────
    test_size: float = 0.2
    val_size: float = 0.1
    cv_folds: int = 5
    time_series_split: bool = True    # always walk-forward for financial data

    # ── Model hyperparameters ─────────────────────────────────────────────────
    random_state: int = 42
    n_jobs: int = 1

    # Random Forest
    rf_n_estimators: int = 300
    rf_max_depth: int | None = None
    rf_min_samples_leaf: int = 5

    # XGBoost
    xgb_n_estimators: int = 300
    xgb_max_depth: int = 5
    xgb_learning_rate: float = 0.05
    xgb_subsample: float = 0.8
    xgb_colsample_bytree: float = 0.8

    # ── LSTM ──────────────────────────────────────────────────────────────────
    lstm_lookback: int = 30           # sequence length
    lstm_hidden_size: int = 64
    lstm_num_layers: int = 2
    lstm_dropout: float = 0.2
    lstm_epochs: int = 50
    lstm_batch_size: int = 32
    lstm_learning_rate: float = 1e-3

    # ── Backtesting ───────────────────────────────────────────────────────────
    initial_capital: float = 10_000.0
    position_size: float = 1.0        # fraction of capital per trade
    transaction_cost: float = 0.0001  # 1 pip on major pairs

    # ── Dashboard ─────────────────────────────────────────────────────────────
    chart_theme: str = "plotly_dark"

    def __post_init__(self):
        for d in (self.raw_data_dir, self.processed_data_dir,
                  self.models_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)


# Module-level singleton
cfg = Config()
