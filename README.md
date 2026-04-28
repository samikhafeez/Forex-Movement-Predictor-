# Forex Movement Prediction

A complete machine learning system for predicting the directional movement of major currency pairs using technical indicators, classical ML models, and an optional PyTorch LSTM. An interactive Streamlit dashboard enables exploratory analysis, on-demand model training, and backtesting — all without leaving the browser.

---

## Problem Statement

Forex markets generate large volumes of structured time-series data but are notoriously difficult to forecast. Classical statistical approaches struggle to capture the non-linear interactions between technical indicators. This project investigates whether a systematic feature engineering pipeline combined with walk-forward validated ML models can produce signals with a consistent directional edge over a buy-and-hold benchmark.

---

## Solution Approach

Daily OHLCV data for four currency pairs is downloaded from Yahoo Finance. Approximately 60 technical features are computed across trend, momentum, volatility, and volume dimensions. Three classical classifiers are trained with walk-forward cross-validation to prevent lookahead bias. The trained models generate daily long/flat signals which are backtested against a buy-and-hold benchmark with transaction costs applied. An optional PyTorch LSTM provides a deep-learning comparison.

---

## Features

- **Automated data download** — daily OHLCV via `yfinance` with local CSV caching; Stooq available as a fallback
- **~60 technical indicators** — SMA, EMA, MACD, RSI, Bollinger Bands, ATR, Stochastic, ADX, OBV, Williams %R, and lagged returns
- **Three ML classifiers** — Logistic Regression, Random Forest (300 trees), XGBoost (300 estimators)
- **Walk-forward cross-validation** — `TimeSeriesSplit` with 5 folds; no lookahead bias
- **Optional LSTM** — two-layer PyTorch LSTM with 30-bar lookback (requires `torch`)
- **Backtesting engine** — long/flat signal strategy with 1-pip transaction cost; Sharpe, Sortino, max drawdown, win rate
- **Interactive Streamlit dashboard** — five tabs: Candlestick Chart, Indicators, Model Training, Backtest, Raw Data
- **Trained model persistence** — serialised `.pkl` files in `models/`
- **EDA notebook** — `notebooks/forex_eda.ipynb` for exploratory analysis

---

## Tech Stack

| Layer | Technology |
|---|---|
| Data acquisition | yfinance, pandas-datareader |
| Feature engineering | pandas, numpy |
| ML models | scikit-learn (LR, RF), XGBoost |
| Deep learning | PyTorch (optional LSTM) |
| Evaluation | scikit-learn metrics, custom backtest |
| Visualisation | Plotly, Streamlit |
| Model persistence | joblib |
| Notebook | Jupyter |

---

## Architecture

```
DATA LAYER
  yfinance → src/load_data.py → data/raw/*.csv (cached)
  Supported pairs: EURUSD, GBPUSD, USDJPY, USDCAD
  Granularity: 1-day (daily) | 2018 → present
        │  OHLCV DataFrame
        ▼
FEATURE ENGINEERING  (src/features.py)
  Trend      : SMA(10/20/50/200), EMA(9/21/55), MACD, ADX
  Momentum   : RSI(14), Stochastic(%K/%D), ROC(5/10/20), Williams %R
  Volatility : Bollinger Bands (width/%B), ATR, Historical Volatility
  Volume     : OBV, Volume SMA ratio
  Price      : Log return, candle body/shadow, high-low range
  Lags       : Lagged returns, RSI, MACD histogram (1/2/3/5/10 bars)
  Calendar   : Day-of-week, Month
  Target     : Binary — 1 if Close[t+1] > Close[t]
        │  ~60 features
        ▼
MODEL TRAINING  (src/train.py)
  Walk-forward CV (TimeSeriesSplit, 5 folds)
  ├── Logistic Regression (L2, class-balanced)
  ├── Random Forest (300 trees, class-balanced)
  └── XGBoost (300 estimators, gradient-boosted trees)
  Optional: LSTM (src/lstm_model.py) — requires torch
        │  fitted models → models/*.pkl
        ▼
EVALUATION  (src/evaluate.py)
  Accuracy · Precision · Recall · F1 · ROC-AUC
  Confusion matrix · Feature importance · ROC curve
        │  signals
        ▼
BACKTESTING  (src/backtest.py)
  Long/flat strategy · 1-pip transaction cost
  Total return · Sharpe · Sortino · Max drawdown · Win rate
  Benchmark comparison (buy-and-hold)
        │
        ▼
DASHBOARD  (dashboard/app.py)
  Streamlit — Candlestick, Indicators, Model, Backtest, Data tabs
```

---

## Project Structure

```
Forex Movement Prediction/
├── src/
│   ├── __init__.py
│   ├── config.py          # All parameters — symbols, paths, hyperparams
│   ├── load_data.py       # yfinance / Stooq ingestion with CSV caching
│   ├── features.py        # ~60 technical indicators and target label
│   ├── train.py           # LR / RF / XGBoost with walk-forward CV
│   ├── lstm_model.py      # PyTorch LSTM (optional)
│   ├── evaluate.py        # Metrics, confusion matrix, ROC, feature importance
│   ├── backtest.py        # Signal-based strategy simulation
│   └── utils.py           # Logging, model I/O, timing, seeding
├── dashboard/
│   └── app.py             # Streamlit interactive dashboard
├── notebooks/
│   └── forex_eda.ipynb    # Exploratory data analysis
├── data/
│   ├── raw/               # Cached CSV files from yfinance
│   └── processed/         # Feature-enriched data (populated at runtime)
├── models/                # Serialised .pkl model files
├── outputs/
│   ├── charts/            # Exported chart images
│   └── metrics/           # Evaluation metric files
├── sql/
│   └── schema.sql         # Optional schema for storing predictions in a DB
├── requirements.txt
└── README.md
```

---

## Setup Instructions

### Prerequisites

- Python 3.10+
- No API keys required — data is sourced from Yahoo Finance (free)

### 1. Clone the repository

```bash
git clone <repo-url>
cd "Forex Movement Prediction"
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. (Optional) Enable the LSTM model

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## How to Run

### Train all models from the command line

```bash
# Train on EUR/USD (downloads data automatically)
python -m src.train

# Train on GBP/USD
python -m src.train --symbol GBPUSD=X
```

### Launch the interactive dashboard

```bash
streamlit run dashboard/app.py
```

Open [http://localhost:8501](http://localhost:8501), select a currency pair, and click **Train & Predict** to train models and view backtest results interactively.

### Run the EDA notebook

```bash
jupyter notebook notebooks/forex_eda.ipynb
```

---

## Example Usage

**Programmatic training and evaluation:**

```python
from src.load_data import get_data
from src.features import build_features
from src.train import train_all
from src.backtest import run_backtest

df = build_features(get_data("EURUSD=X"))
results = train_all(symbol="EURUSD=X")

for model_name, result in results.items():
    print(f"{model_name}: accuracy={result['test_acc']:.4f}, AUC={result['auc']:.4f}")
```

**Optional LSTM:**

```python
from src.lstm_model import train_lstm

lstm_result = train_lstm(df, epochs=50)
print(f"LSTM Test Accuracy: {lstm_result['test_acc']:.4f}")
```

---

## Model Performance (EUR/USD, 2018–2024)

> Approximate benchmarks — results vary by market regime and training period.

| Model | Test Accuracy | F1 Score | Sharpe Ratio |
|---|---|---|---|
| Logistic Regression | ~53% | ~0.52 | ~0.3 |
| Random Forest | ~55% | ~0.54 | ~0.5 |
| XGBoost | ~56% | ~0.55 | ~0.6 |
| LSTM (30-bar lookback) | ~54% | ~0.53 | ~0.4 |

*Note: Forex direction prediction is inherently difficult. Modest accuracy can still produce a positive Sharpe ratio with disciplined risk management.*

---

## Technical Indicators Reference

| Indicator | Category | Signal Logic |
|---|---|---|
| RSI | Momentum | < 30 oversold, > 70 overbought |
| MACD | Trend/Momentum | Histogram crossing zero signals direction change |
| Bollinger Bands | Volatility | %B > 1 overbought, < 0 oversold |
| ATR | Volatility | Higher ATR indicates wider stops needed |
| Stochastic | Momentum | %K crossing %D above 80 signals sell |
| ADX | Trend strength | > 25 strong trend, < 20 ranging market |
| OBV | Volume | Rising OBV with rising price confirms trend |
| Williams %R | Momentum | −80 to −100 indicates oversold territory |

---

## Key Engineering Decisions

**Walk-forward cross-validation** prevents lookahead bias by training exclusively on data prior to each test fold — exactly as a live system would operate. Standard k-fold cross-validation is inappropriate for time-series data and is not used.

**Custom indicator implementation** using pandas and numpy avoids a dependency on TA-Lib, which requires C compilation and is difficult to install on many platforms. This makes the project fully reproducible with a standard Python environment.

**Binary target formulation** (`1 = next-day close > today close`) is the cleanest framing for a portfolio project. It is straightforward to evaluate, backtest, and explain. A regression variant predicting percentage change requires only swapping the target column and using a regressor.

**Long/flat backtesting** (rather than long/short) avoids the added complexity of short-sell mechanics and is safer to interpret. A 1-pip transaction cost is applied to every position change to produce realistic return estimates.

---

## Limitations

- Models are trained and evaluated on daily bar data only. Intraday signals would require a different data source and feature set.
- The binary target ignores the magnitude of price moves. A large adverse move and a small one are penalised equally.
- No position sizing or risk management rules are applied in the backtest; all-in/all-out trades are assumed.
- The LSTM implementation requires a manual `pip install torch` step and is not included in the default `requirements.txt`.
- AUDUSD data is not currently included in the raw data directory.

---

## Future Work

- Add position sizing and stop-loss logic to the backtesting engine
- Incorporate macroeconomic features (interest rates, DXY) via FRED
- Implement a live paper-trading mode using a broker API
- Add hyperparameter tuning with Optuna or Hyperopt
- Extend LSTM to a Transformer architecture for sequence modelling

---

## Screenshots

> _Add screenshots of the Streamlit dashboard tabs (Candlestick, Indicators, Model, Backtest) here._

---

## Author

**Samik Hafeez** — BSc Computer Science Portfolio Project  
This project demonstrates time-series machine learning, technical analysis, and financial backtesting applied to currency market prediction.
