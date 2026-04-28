"""
dashboard/app.py — Streamlit Forex Prediction Dashboard.

Features:
  - Symbol & date range selector
  - Candlestick chart with overlay indicators (MA, BB)
  - RSI, MACD sub-charts
  - Model prediction (train on demand or load cached)
  - Backtest equity curve & metrics
  - Feature importance chart
  - Raw data table

Run:
    streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path


import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import cfg
from src.load_data import download_forex
from src.features import build_features, get_feature_columns

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Forex Movement Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS (dark card style) ─────────────────────────────────────────────

st.markdown("""
<style>
    .metric-card {
        background: #1e2130; border-radius: 10px; padding: 16px;
        text-align: center; border: 1px solid #2d3250;
    }
    .metric-value { font-size: 1.8rem; font-weight: 700; color: #00b4d8; }
    .metric-label { font-size: 0.8rem; color: #adb5bd; margin-top: 4px; }
    .positive { color: #06d6a0 !important; }
    .negative { color: #e63946 !important; }
</style>
""", unsafe_allow_html=True)


# ── Sidebar controls ──────────────────────────────────────────────────────────

with st.sidebar:
    st.title("⚙️ Configuration")

    symbol = st.selectbox(
        "Currency Pair",
        options=["EURUSD=X", "GBPUSD=X", "USDJPY=X", "AUDUSD=X", "USDCAD=X"],
        index=0,
    )

    col1, col2 = st.columns(2)
    start_date = col1.date_input("Start", value=pd.Timestamp("2020-01-01"))
    end_date   = col2.date_input("End",   value=pd.Timestamp("2024-12-31"))

    st.divider()
    st.subheader("📊 Chart Settings")
    show_sma   = st.checkbox("Show SMA (20/50)", value=True)
    show_ema   = st.checkbox("Show EMA (21)", value=False)
    show_bb    = st.checkbox("Bollinger Bands", value=True)
    show_vol   = st.checkbox("Volume bars", value=True)

    st.divider()
    st.subheader("🤖 Model")
    model_choice = st.selectbox(
        "Algorithm",
        ["Random Forest", "Logistic Regression", "XGBoost"],
    )
    run_training = st.button("🚀 Train & Predict", width="stretch")

    st.divider()
    st.caption("Data: Yahoo Finance (yfinance)")
    st.caption("Models: sklearn + optional XGBoost")


# ── Data loading ──────────────────────────────────────────────────────────────
# ── Data loading ──────────────────────────────────────────────────────────────
state_key = f"{symbol}_{start_date}_{end_date}_{model_choice}"

if st.session_state.get("active_state_key") != state_key:
    for key in ["model", "y_test", "y_pred", "y_prob", "metrics", "feature_cols", "df_test"]:
        st.session_state.pop(key, None)
    st.session_state["active_state_key"] = state_key
if pd.Timestamp(start_date) > pd.Timestamp(end_date):
    st.error("Start date must be earlier than or equal to end date.")
    st.stop()

date_span_days = (pd.Timestamp(end_date) - pd.Timestamp(start_date)).days
if date_span_days < 320:
    st.sidebar.warning(
        "Short ranges may fail because feature engineering uses long-window indicators "
        "such as SMA_200. Try at least 10–12 months of data."
    )

@st.cache_data(ttl=3600, show_spinner=False)
def load_and_feature(symbol: str, start: str, end: str) -> pd.DataFrame:
    raw = download_forex(symbol, start=start, end=end, use_cache=True)
    return build_features(raw)

with st.spinner("Loading market data …"):
    try:
        df = load_and_feature(symbol, str(start_date), str(end_date))
    except Exception as exc:
        st.error(f"❌ Data load failed: {exc}")
        st.stop()

if df.empty:
    st.warning(
        "No rows remain after feature engineering for this date range."
    )
    st.info(
        "Please choose a wider date range. This app uses long-window indicators such as SMA_200, "
        "so short ranges can produce an empty dataset."
    )
    st.stop()

if len(df) < 2:
    st.warning("Not enough rows are available to calculate dashboard KPIs.")
    st.stop()

# ── Header KPIs ───────────────────────────────────────────────────────────────

# ── Header KPIs ───────────────────────────────────────────────────────────────

st.title(f"📈 Forex Movement Predictor — {symbol.replace('=X', '')}")

last_close  = df["Close"].iloc[-1]
prev_close  = df["Close"].iloc[-2] if len(df) >= 2 else df["Close"].iloc[-1]
day_change  = ((last_close - prev_close) / prev_close * 100) if prev_close != 0 else 0.0
last_rsi    = df["RSI"].iloc[-1]
last_macd   = df["MACD"].iloc[-1]
last_signal = df["MACD_signal"].iloc[-1]
last_atr    = df["ATR"].iloc[-1]
last_bb_pct = df["BB_pctB"].iloc[-1]

k1, k2, k3, k4, k5 = st.columns(5)
for col, label, value, fmt, pos_good in [
    (k1, "Last Close",    last_close,  f"{last_close:.5f}",  None),
    (k2, "Day Change",    day_change,  f"{day_change:+.3f}%", True),
    (k3, "RSI (14)",      last_rsi,    f"{last_rsi:.1f}",    None),
    (k4, "ATR",           last_atr,    f"{last_atr:.5f}",    None),
    (k5, "BB %B",         last_bb_pct, f"{last_bb_pct:.2f}", None),
]:
    colour = ""
    if pos_good is True:
        colour = "positive" if value > 0 else "negative"
    col.markdown(
        f'<div class="metric-card">'
        f'<div class="metric-value {colour}">{fmt}</div>'
        f'<div class="metric-label">{label}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)


# ── Tabs ──────────────────────────────────────────────────────────────────────

tab_chart, tab_indicators, tab_model, tab_backtest, tab_data = st.tabs([
    "📊 Price Chart", "📉 Indicators", "🤖 Model", "💰 Backtest", "🗃 Raw Data"
])


# ── Tab 1: Price chart ────────────────────────────────────────────────────────

with tab_chart:
    rows = 3 if show_vol else 2
    row_heights = [0.6, 0.2, 0.2] if show_vol else [0.7, 0.3]
    subplot_titles = ["Price", "Volume", "MACD"] if show_vol else ["Price", "MACD"]

    fig = make_subplots(
        rows=rows, cols=1, shared_xaxes=True,
        row_heights=row_heights,
        subplot_titles=subplot_titles,
        vertical_spacing=0.05,
    )

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"],
        low=df["Low"], close=df["Close"], name="OHLC",
        increasing_line_color="#06d6a0", decreasing_line_color="#e63946",
    ), row=1, col=1)

    if show_sma:
        fig.add_trace(go.Scatter(x=df.index, y=df["SMA_20"], name="SMA 20",
                                  line=dict(color="#ffd166", width=1.2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["SMA_50"], name="SMA 50",
                                  line=dict(color="#ef8c8c", width=1.2)), row=1, col=1)
    if show_ema:
        fig.add_trace(go.Scatter(x=df.index, y=df["EMA_21"], name="EMA 21",
                                  line=dict(color="#a8dadc", width=1.2, dash="dot")), row=1, col=1)
    if show_bb:
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_upper"], name="BB Upper",
                                  line=dict(color="#457b9d", width=1, dash="dash")), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["BB_lower"], name="BB Lower",
                                  line=dict(color="#457b9d", width=1, dash="dash"),
                                  fill="tonexty", fillcolor="rgba(69,123,157,0.1)"), row=1, col=1)

    # Volume
    if show_vol:
        colours = ["#06d6a0" if c >= o else "#e63946"
                   for c, o in zip(df["Close"], df["Open"])]
        fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume",
                              marker_color=colours, opacity=0.7), row=2, col=1)

    # MACD
    macd_row = 3 if show_vol else 2
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD",
                              line=dict(color="#00b4d8", width=1.5)), row=macd_row, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD_signal"], name="Signal",
                              line=dict(color="#ffd166", width=1.5)), row=macd_row, col=1)
    hist_colours = ["#06d6a0" if v >= 0 else "#e63946" for v in df["MACD_hist"]]
    fig.add_trace(go.Bar(x=df.index, y=df["MACD_hist"], name="Histogram",
                          marker_color=hist_colours), row=macd_row, col=1)

    fig.update_layout(
        template=cfg.chart_theme, height=650,
        xaxis_rangeslider_visible=False,
        showlegend=True,
    )
    st.plotly_chart(fig, width="stretch")


# ── Tab 2: Indicators ─────────────────────────────────────────────────────────

with tab_indicators:
    col_l, col_r = st.columns(2)

    # RSI
    with col_l:
        fig_rsi = go.Figure()
        fig_rsi.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI",
                                      line=dict(color="#00b4d8")))
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="#e63946", annotation_text="Overbought")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="#06d6a0", annotation_text="Oversold")
        fig_rsi.update_layout(template=cfg.chart_theme, title="RSI (14)", height=350,
                               yaxis=dict(range=[0, 100]))
        st.plotly_chart(fig_rsi, width="stretch")

    # Stochastic
    with col_r:
        fig_stoch = go.Figure()
        fig_stoch.add_trace(go.Scatter(x=df.index, y=df["Stoch_K"], name="%K",
                                        line=dict(color="#ffd166")))
        fig_stoch.add_trace(go.Scatter(x=df.index, y=df["Stoch_D"], name="%D",
                                        line=dict(color="#ef8c8c")))
        fig_stoch.add_hline(y=80, line_dash="dash", line_color="#e63946")
        fig_stoch.add_hline(y=20, line_dash="dash", line_color="#06d6a0")
        fig_stoch.update_layout(template=cfg.chart_theme, title="Stochastic (%K/%D)", height=350)
        st.plotly_chart(fig_stoch, width="stretch")

    # ATR
    fig_atr = go.Figure()
    fig_atr.add_trace(go.Scatter(x=df.index, y=df["ATR"], name="ATR",
                                  fill="tozeroy", line=dict(color="#a8dadc")))
    fig_atr.update_layout(template=cfg.chart_theme, title="Average True Range (ATR)", height=300)
    st.plotly_chart(fig_atr, width="stretch")


# ── Tab 3: Model ──────────────────────────────────────────────────────────────

with tab_model:
    from src.evaluate import (
        compute_metrics,
        plot_confusion_matrix,
        get_feature_importance,
        plot_feature_importance,
    )
    if run_training:
        with st.spinner(f"Training {model_choice} …"):
            

            feature_cols = get_feature_columns(df)
            X = df[feature_cols].values
            y = df["Target"].values

            n = len(X)
            n_test  = int(n * cfg.test_size)
            n_val   = int(n * cfg.val_size)
            n_train = n - n_test - n_val
            if n < 30 or n_train <= 0 or n_val <= 0 or n_test <= 0:
                st.error(
                    "Not enough data to train/validate/test the model for this date range. "
                    "Please select a wider range."
)

                st.stop()

            X_train = X[:n_train + n_val]
            y_train = y[:n_train + n_val]
            X_test  = X[n_train + n_val:]
            y_test  = y[n_train + n_val:]

            from sklearn.preprocessing import StandardScaler
            from sklearn.pipeline import Pipeline

            if model_choice == "Logistic Regression":
                from sklearn.linear_model import LogisticRegression
                model = Pipeline([("s", StandardScaler()), ("m", LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=42))])
            elif model_choice == "Random Forest":
                from sklearn.ensemble import RandomForestClassifier
                model = Pipeline([("s", StandardScaler()), ("m", RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced", random_state=42))])
            else:
                try:
                    from xgboost import XGBClassifier
                    model = Pipeline([("s", StandardScaler()), ("m", XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.05, random_state=42, eval_metric="logloss"))])
                except ImportError:
                    st.warning("XGBoost not installed. Falling back to Random Forest.")
                    from sklearn.ensemble import RandomForestClassifier
                    model = Pipeline([("s", StandardScaler()), ("m", RandomForestClassifier(n_estimators=200, random_state=42))])

            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

            metrics = compute_metrics(y_test, y_pred, y_prob)

            st.session_state["model"]        = model
            st.session_state["y_test"]       = y_test
            st.session_state["y_pred"]       = y_pred
            st.session_state["y_prob"]       = y_prob
            st.session_state["metrics"]      = metrics
            st.session_state["feature_cols"] = feature_cols
            st.session_state["df_test"]      = df.iloc[n_train + n_val:]

    if "metrics" in st.session_state:
        m = st.session_state["metrics"]
        st.subheader(f"📋 {model_choice} — Test Set Results")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy",  f"{m['accuracy']:.2%}")
        c2.metric("Precision", f"{m['precision']:.2%}")
        c3.metric("Recall",    f"{m['recall']:.2%}")
        c4.metric("F1 Score",  f"{m['f1']:.4f}")
        if "roc_auc" in m:
            st.metric("ROC AUC", f"{m['roc_auc']:.4f}")

        col_a, col_b = st.columns(2)
        with col_a:
            cm_fig = plot_confusion_matrix(
                st.session_state["y_test"],
                st.session_state["y_pred"],
                model_choice,
            )
            st.plotly_chart(cm_fig, width="stretch")

        with col_b:
            imp_df = get_feature_importance(
                st.session_state["model"],
                st.session_state["feature_cols"],
            )
            if not imp_df.empty:
                imp_fig = plot_feature_importance(imp_df, top_n=15, model_name=model_choice)
                st.plotly_chart(imp_fig, width="stretch")

        # Prediction signal chart
        st.subheader("🔮 Predicted Direction on Test Period")
        df_test = st.session_state["df_test"]
        preds   = st.session_state["y_pred"]

        fig_pred = go.Figure()
        fig_pred.add_trace(go.Scatter(x=df_test.index, y=df_test["Close"],
                                       name="Close", line=dict(color="#adb5bd")))
        up_idx   = df_test.index[preds == 1]
        down_idx = df_test.index[preds == 0]
        fig_pred.add_trace(go.Scatter(x=up_idx, y=df_test.loc[up_idx, "Close"],
                                       mode="markers", marker=dict(color="#06d6a0", size=5),
                                       name="Predicted UP"))
        fig_pred.add_trace(go.Scatter(x=down_idx, y=df_test.loc[down_idx, "Close"],
                                       mode="markers", marker=dict(color="#e63946", size=5),
                                       name="Predicted DOWN"))
        fig_pred.update_layout(template=cfg.chart_theme, height=350, title="Test Period Predictions")
        st.plotly_chart(fig_pred, width="stretch")

    else:
        st.info("👈 Click **Train & Predict** in the sidebar to run the model.")


# ── Tab 4: Backtest ───────────────────────────────────────────────────────────

with tab_backtest:
    if "y_pred" in st.session_state:
        from src.backtest import run_backtest, plot_equity_curve, compare_strategies

        df_test   = st.session_state["df_test"]
        signals   = st.session_state["y_pred"]
        prices    = df_test["Close"]

        bt = run_backtest(signals, prices)

        m = bt["metrics"]
        c1, c2, c3, c4, c5 = st.columns(5)
        for col, label, val, positive in [
            (c1, "Total Return",   f"{m['total_return']}%",  m["total_return"] > 0),
            (c2, "Buy & Hold",     f"{m['bnh_return']}%",    m["bnh_return"] > 0),
            (c3, "Sharpe Ratio",   f"{m['sharpe_ratio']}",   m["sharpe_ratio"] > 1),
            (c4, "Max Drawdown",   f"{m['max_drawdown']}%",  False),
            (c5, "Win Rate",       f"{m['win_rate']}%",      m["win_rate"] > 50),
        ]:
            colour = "positive" if positive else "negative"
            col.markdown(
                f'<div class="metric-card">'
                f'<div class="metric-value {colour}">{val}</div>'
                f'<div class="metric-label">{label}</div>'
                f'</div>', unsafe_allow_html=True,
            )

        st.markdown("<br>", unsafe_allow_html=True)
        eq_fig = plot_equity_curve(bt, model_name=model_choice)
        st.plotly_chart(eq_fig, width="stretch")

        with st.expander("📋 Trade Log"):
            st.dataframe(bt["trade_log"], width="stretch")

    else:
        st.info("👈 Train a model first to run the backtest.")


# ── Tab 5: Raw data ───────────────────────────────────────────────────────────

with tab_data:
    st.subheader(f"Feature-enriched DataFrame — {symbol.replace('=X', '')}")
    st.caption(f"{len(df):,} rows × {len(df.columns)} columns")

    col_filter = st.multiselect(
        "Select columns to display",
        options=df.columns.tolist(),
        default=["Open", "High", "Low", "Close", "Volume", "RSI", "MACD", "BB_pctB", "Target"],
    )
    st.dataframe(df[col_filter].tail(200), width="stretch")

    csv = df[col_filter].to_csv().encode()
    st.download_button("📥 Download CSV", csv, f"{symbol}_features.csv", "text/csv")
