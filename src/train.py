"""
train.py — Model training pipeline.

Models:
  1. Logistic Regression   — fast baseline with L2 regularisation
  2. Random Forest         — ensemble tree model
  3. XGBoost               — gradient-boosted trees (best performance)
  4. (Optional) LSTM       — see lstm_model.py for the deep-learning path

Each model is trained with walk-forward cross-validation to respect the
time-series nature of the data (no future leakage).

Usage:
    python -m src.train                        # train all models on EUR/USD
    python -m src.train --symbol GBPUSD=X      # train on GBP/USD
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import cfg
from src.features import build_features, get_feature_columns
from src.load_data import get_data, time_split
from src.utils import get_logger, save_model, seed_everything, timer

logger = get_logger(__name__)

# Optional XGBoost import (graceful fallback)
try:
    from xgboost import XGBClassifier
    _HAS_XGB = True
except ImportError:
    _HAS_XGB = False
    logger.warning("xgboost not installed — skipping XGBoost model.")


# ── Model definitions ─────────────────────────────────────────────────────────

def build_lr_pipeline() -> Pipeline:
    """Logistic Regression with standard scaling."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model",  LogisticRegression(
            C=0.1,
            max_iter=1000,
            class_weight="balanced",
            random_state=cfg.random_state,
            n_jobs=cfg.n_jobs,
        )),
    ])


def build_rf_pipeline() -> Pipeline:
    """Random Forest (no scaling needed but kept in pipeline for consistency)."""
    return Pipeline([
        ("scaler", StandardScaler()),   # RF doesn't need it, but pipeline is uniform
        ("model",  RandomForestClassifier(
            n_estimators=cfg.rf_n_estimators,
            max_depth=cfg.rf_max_depth,
            min_samples_leaf=cfg.rf_min_samples_leaf,
            class_weight="balanced",
            random_state=cfg.random_state,
            n_jobs=cfg.n_jobs,
        )),
    ])


def build_xgb_pipeline() -> Pipeline | None:
    if not _HAS_XGB:
        return None
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model",  XGBClassifier(
            n_estimators=cfg.xgb_n_estimators,
            max_depth=cfg.xgb_max_depth,
            learning_rate=cfg.xgb_learning_rate,
            subsample=cfg.xgb_subsample,
            colsample_bytree=cfg.xgb_colsample_bytree,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=cfg.random_state,
            n_jobs=cfg.n_jobs,
        )),
    ])


# ── Walk-forward cross-validation ─────────────────────────────────────────────

def walk_forward_cv(
    pipeline,
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
) -> dict:
    """
    Time-series cross-validation using sklearn's TimeSeriesSplit.

    Returns per-fold accuracy and F1, plus mean and std.
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    fold_acc, fold_f1 = [], []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X), 1):
        X_tr, X_va = X[train_idx], X[val_idx]
        y_tr, y_va = y[train_idx], y[val_idx]

        pipeline.fit(X_tr, y_tr)
        preds = pipeline.predict(X_va)

        acc = accuracy_score(y_va, preds)
        f1  = f1_score(y_va, preds, zero_division=0)
        fold_acc.append(acc)
        fold_f1.append(f1)
        logger.info("  Fold %d — acc=%.4f  f1=%.4f", fold, acc, f1)

    return {
        "fold_acc":  fold_acc,
        "fold_f1":   fold_f1,
        "mean_acc":  float(np.mean(fold_acc)),
        "std_acc":   float(np.std(fold_acc)),
        "mean_f1":   float(np.mean(fold_f1)),
        "std_f1":    float(np.std(fold_f1)),
    }


# ── Main training function ────────────────────────────────────────────────────

@timer
def train_all(symbol: str | None = None) -> dict:
    """
    Full training pipeline:
      1. Download data
      2. Build features
      3. Split train/val/test
      4. Walk-forward CV
      5. Retrain on train+val
      6. Save models
      7. Return results dict

    Returns:
        {model_name: {"cv": cv_results, "model": fitted_pipeline, "features": [...]}}
    """
    seed_everything(cfg.random_state)
    symbol = symbol or cfg.primary_symbol

    # 1. Data
    raw = get_data(symbol)
    df  = build_features(raw)

    feature_cols = get_feature_columns(df)
    X = df[feature_cols].values
    y = df["Target"].values

    logger.info("Dataset: %d samples × %d features  |  positive rate=%.2f%%",
                len(X), len(feature_cols), 100 * y.mean())

    # 2. Chronological split
    n       = len(df)
    n_test  = int(n * cfg.test_size)
    n_val   = int(n * cfg.val_size)
    n_train = n - n_test - n_val

    X_train, X_val, X_test = X[:n_train], X[n_train:n_train+n_val], X[n_train+n_val:]
    y_train, y_val, y_test = y[:n_train], y[n_train:n_train+n_val], y[n_train+n_val:]
    X_trainval = np.vstack([X_train, X_val])
    y_trainval = np.concatenate([y_train, y_val])

    results = {}
    models = {
        "logistic_regression": build_lr_pipeline(),
        "random_forest":       build_rf_pipeline(),
    }
    if _HAS_XGB:
        models["xgboost"] = build_xgb_pipeline()

    for name, pipeline in models.items():
        logger.info("\n── Training %s ──", name.upper())

        # Walk-forward CV on train set
        cv = walk_forward_cv(pipeline, X_train, y_train, n_splits=cfg.cv_folds)
        logger.info(
            "%s CV: acc=%.4f ± %.4f  f1=%.4f ± %.4f",
            name, cv["mean_acc"], cv["std_acc"], cv["mean_f1"], cv["std_f1"],
        )

        # Final fit on train+val
        pipeline.fit(X_trainval, y_trainval)

        # Hold-out test evaluation
        test_preds = pipeline.predict(X_test)
        test_acc   = accuracy_score(y_test, test_preds)
        test_f1    = f1_score(y_test, test_preds, zero_division=0)
        logger.info("%s Test: acc=%.4f  f1=%.4f", name, test_acc, test_f1)

        # Save
        model_path = save_model(pipeline, cfg.models_dir, f"{name}_{symbol.replace('=X','').lower()}")

        results[name] = {
            "cv":           cv,
            "test_acc":     test_acc,
            "test_f1":      test_f1,
            "model":        pipeline,
            "model_path":   str(model_path),
            "feature_cols": feature_cols,
            "X_test":       X_test,
            "y_test":       y_test,
            "test_preds":   test_preds,
            "df":           df,
        }

    logger.info("\n✅  Training complete for %s", symbol)
    return results


# ── CLI entrypoint ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Forex ML models")
    parser.add_argument("--symbol", default=cfg.primary_symbol, help="Forex symbol e.g. EURUSD=X")
    args = parser.parse_args()
    results = train_all(symbol=args.symbol)

    print("\n═══ SUMMARY ═══")
    for name, r in results.items():
        print(f"  {name:25s}  test_acc={r['test_acc']:.4f}  test_f1={r['test_f1']:.4f}")
