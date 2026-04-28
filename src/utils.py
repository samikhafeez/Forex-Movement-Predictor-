"""
utils.py — Shared helper utilities.

Covers: logging setup, model persistence, reproducibility seeding,
        performance timing, and common plot helpers.
"""

from __future__ import annotations

import logging
import pickle
import random
import time
from functools import wraps
from pathlib import Path
from typing import Any

import numpy as np

# ── Logging ───────────────────────────────────────────────────────────────────

def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """Return a consistently formatted logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger


logger = get_logger(__name__)


# ── Reproducibility ───────────────────────────────────────────────────────────

def seed_everything(seed: int = 42) -> None:
    """Seed Python, NumPy, and (if installed) PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    logger.debug("Seeds set to %d", seed)


# ── Timing decorator ──────────────────────────────────────────────────────────

def timer(func):
    """Log execution time of a function."""
    @wraps(func)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - t0
        logger.info("⏱  %s completed in %.2fs", func.__name__, elapsed)
        return result
    return wrapper


# ── Model persistence ─────────────────────────────────────────────────────────

def save_model(model: Any, path: Path | str, name: str) -> Path:
    """Pickle a sklearn-compatible model to disk."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    fpath = path / f"{name}.pkl"
    with open(fpath, "wb") as f:
        pickle.dump(model, f)
    logger.info("Model saved → %s", fpath)
    return fpath


def load_model(path: Path | str) -> Any:
    """Load a pickled model from disk."""
    with open(path, "rb") as f:
        model = pickle.load(f)
    logger.info("Model loaded ← %s", path)
    return model


def save_results(results: dict, path: Path | str) -> None:
    """Save a results dict as a pickle file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(results, f)
    logger.info("Results saved → %s", path)


# ── Data helpers ──────────────────────────────────────────────────────────────

def pct_change_label(series, horizon: int = 1, threshold: float = 0.0) -> "pd.Series":
    """
    Convert a price series to directional labels.

    Returns 1 (price goes up by > threshold) or 0 (price goes down or flat).
    """
    import pandas as pd
    fwd_return = series.pct_change(horizon).shift(-horizon)
    return (fwd_return > threshold).astype(int)


def walk_forward_splits(n: int, n_splits: int = 5, min_train: int = 252):
    """
    Generate (train_idx, test_idx) slices for walk-forward cross-validation.

    Each fold uses all data up to the split point for training and the next
    block for testing — avoids lookahead bias.
    """
    fold_size = (n - min_train) // n_splits
    splits = []
    for i in range(n_splits):
        train_end = min_train + i * fold_size
        test_end  = train_end + fold_size
        if test_end > n:
            break
        splits.append((list(range(0, train_end)), list(range(train_end, test_end))))
    return splits


def scale_features(X_train, X_test, X_val=None):
    """
    Fit StandardScaler on train, transform train/val/test.
    Returns scaled arrays and the fitted scaler.
    """
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)
    if X_val is not None:
        return X_train_s, scaler.transform(X_val), X_test_s, scaler
    return X_train_s, X_test_s, scaler


def print_section(title: str, width: int = 60) -> None:
    """Pretty-print a section header to stdout."""
    print(f"\n{'─' * width}")
    print(f"  {title}")
    print(f"{'─' * width}")
