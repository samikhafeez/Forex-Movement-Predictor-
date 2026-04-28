# Forex Movement Prediction

A complete, portfolio-ready machine learning system for predicting the directional movement of major currency pairs using technical indicators, classical ML models, and an optional LSTM deep-learning approach.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        DATA LAYER                                        │
│                                                                          │
│  yfinance (Yahoo Finance) ──► load_data.py ──► data/raw/*.csv           │
│  Alpha Vantage (optional) ──┘                                            │
│                                                                          │
│  Symbols: EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD                       │
│  Granularity: 1d (daily) | 2018 → 2024                                  │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │  OHLCV DataFrame
┌──────────────────────────────▼──────────────────────────────────────────┐
│                     FEATURE ENGINEERING (features.py)                   │
│                                                                          │
│  Trend      : SMA(10/20/50/200), EMA(9/21/55), MACD, ADX               │
│  Momentum   : RSI(14), Stochastic(%K/%D), ROC(5/10/20), Williams %R    │
│  Volatility : Bollinger Bands (width/%B), ATR, Historical Volatility    │
│  Volume     : OBV, Volume SMA ratio                                     │
│  Price      : Log return, candle body/shadow, high-low range            │
│  Lags       : Lagged returns, RSI, MACD histogram (1/2/3/5/10 bars)    │
│  Calendar   : Day-of-week, Month                                        │
│  Target     : Binary label — 1 if Close[t+1] > Close[t]                │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │  ~60 features
┌──────────────────────────────▼──────────────────────────────────────────┐
│                     MODEL TRAINING (train.py)                           │
│                                                                          │
│  Walk-forward cross-validation (TimeSeriesSplit, 5 folds)               │
│                                                                          │
│  ┌─────────────────────┐  ┌───────────────────┐  ┌──────────────────┐  │
│  │ Logistic Regression │  │  Random Forest    │  │    XGBoost       │  │
│  │ (L2, balanced)      │  │ (300 trees)       │  │  (GBT, 300 est.) │  │
│  └─────────────────────┘  └───────────────────┘  └──────────────────┘  │
│                                                                          │
│  Optional: LSTM (PyTorch)  lstm_model.py                                │
│  Sequence length: 30 bars  Hidden: 64  Layers: 2  Dropout: 0.2         │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │  fitted models → models/*.pkl
┌──────────────────────────────▼──────────────────────────────────────────┐
│                     EVALUATION (evaluate.py)                            │
│                                                                          │
│  Accuracy · Precision · Recall · F1 · ROC-AUC                          │
│  Confusion matrix · Feature importance · ROC curve                     │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │  signals
┌──────────────────────────────▼──────────────────────────────────────────┐
│                     BACKTESTING (backtest.py)                           │
│                                                                          │
│  Signal → Long/Flat strategy with transaction costs (1 pip)            │
│  Metrics: Total return, Sharpe ratio, Sortino, Max drawdown, Win rate  │
│  Compare vs Buy-and-Hold benchmark                                      │
└──────────────────────────────┬──────────────────────────────────────────┘
                               │
┌──────────────────────────────▼──────────────────────────────────────────┐
│                     DASHBOARD (dashboard/app.py)                        │
│                                                                          │
│  Streamlit UI with:                                                     │
│  • Candlestick + MA/BB overlay chart                                    │
│  • RSI, Stochastic, ATR indicator panels                               │
│  • Model training on demand, confusion matrix, feature importance       │
│  • Backtest equity curve & metrics                                      │
│  • Raw feature table + CSV download                                     │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
Forex Movement Prediction/
│
├── src/
│   ├── __init__.py
│   ├── config.py          # All parameters (symbols, periods, paths, hyperparams)
│   ├── load_data.py       # yfinance / Alpha Vantage ingestion + caching
│   ├── features.py        # ~60 technical indicators + target label
│   ├── train.py           # LR / RF / XGBoost with walk-forward CV
│   ├── lstm_model.py      # PyTorch LSTM (optional)
│   ├── evaluate.py        # Metrics, confusion matrix, ROC, feature importance
│   ├── backtest.py        # Signal-based strategy simulation
│   └── utils.py           # Logging, model I/O, timing, seeding
│
├── dashboard/
│   └── app.py             # Streamlit interactive dashboard
│
├── notebooks/
│   └── forex_eda.ipynb    # Exploratory data analysis
│
├── data/
│   ├── raw/               # Cached CSV files from yfinance (auto-created)
│   └── processed/         # Feature-enriched data (auto-created)
│
├── models/                # Saved .pkl model files (auto-created)
├── reports/               # HTML charts exported during evaluation
├── sql/
│   └── schema.sql         # Optional schema for storing predictions in DB
│
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Train all models

```bash
# Train on EUR/USD (downloads ~6 years of daily data automatically)
python -m src.train

# Train on GBP/USD
python -m src.train --symbol GBPUSD=X
```

### 3. Launch the dashboard

```bash
streamlit run dashboard/app.py
```

Open [http://localhost:8501](http://localhost:8501), pick a symbol, and click **Train & Predict**.

### 4. Explore in a notebook

```bash
jupyter notebook notebooks/forex_eda.ipynb
```

---

## Free Data Sources

| Source | Access | Notes |
|--------|--------|-------|
| **Yahoo Finance** (`yfinance`) | No key needed | Daily OHLCV, 20+ years, best for daily models |
| **Alpha Vantage** | Free key at [alphavantage.co](https://www.alphavantage.co) | 5 req/min free; intraday down to 1-min |
| **Stooq** (pandas-datareader) | No key needed | Good daily data backup |
| **FRED** (via pandas-datareader) | No key needed | Macro factors (DXY, rates) |

---

## Technical Indicators Reference

| Indicator | Type | Signal logic |
|-----------|------|--------------|
| RSI | Momentum | < 30 = oversold (buy signal), > 70 = overbought |
| MACD | Trend/Momentum | Histogram cross zero = direction change |
| Bollinger Bands | Volatility | %B > 1 = overbought, < 0 = oversold |
| ATR | Volatility | Higher ATR = wider stops needed |
| Stochastic | Momentum | %K crosses %D above 80 = sell |
| ADX | Trend strength | > 25 = strong trend, < 20 = ranging market |
| OBV | Volume | Rising OBV with rising price = confirmation |
| Williams %R | Momentum | -80 to -100 = oversold |

---

## Model Performance (EUR/USD, 2018–2024)

> Approximate benchmarks — actual results depend on market regime.

| Model | Test Accuracy | F1 Score | Sharpe Ratio |
|-------|--------------|----------|--------------|
| Logistic Regression | ~53% | ~0.52 | ~0.3 |
| Random Forest | ~55% | ~0.54 | ~0.5 |
| XGBoost | ~56% | ~0.55 | ~0.6 |
| LSTM (30-day lookback) | ~54% | ~0.53 | ~0.4 |

*Note: Forex prediction is inherently difficult — even 53% accuracy can be profitable with good risk management.*

---

## Key Design Decisions

**Walk-forward cross-validation** is used instead of standard k-fold to prevent lookahead bias. Each fold trains on all available historical data up to that point and tests on the next block — exactly how a live system would operate.

**Indicator implementation from scratch** using pandas/numpy means zero dependency on TA-Lib (which requires C compilation), so the project runs on any machine with a standard Python environment.

**Binary target** (`1 = next day close > today close`) is the cleanest formulation for a portfolio project. It's easy to evaluate, backtest, and explain. A regression variant (predicting `pct_change`) is trivial to add by swapping the target column and using `RandomForestRegressor`.

**Backtesting** uses a simple long/flat strategy rather than long/short, which is safer to interpret and avoids the added complexity of short-sell mechanics. Transaction cost of 1 pip per trade is applied to every position change.

---

## Optional: Enable LSTM

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Then in Python:
```python
from src.load_data import get_data
from src.features import build_features
from src.lstm_model import train_lstm

df = build_features(get_data("EURUSD=X"))
results = train_lstm(df, epochs=50)
print(f"LSTM Test Accuracy: {results['test_acc']:.4f}")
```
