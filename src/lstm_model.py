"""
lstm_model.py — LSTM sequence model for Forex direction prediction.

Architecture:
  Input  → LSTM (stacked, bidirectional optional) → Dropout → FC → Sigmoid

Uses PyTorch. Falls back to a clear ImportError message if torch is missing.

Usage:
    from src.lstm_model import train_lstm, predict_lstm
    results = train_lstm(df_features)
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import cfg
from src.features import get_feature_columns
from src.utils import get_logger, save_model

logger = get_logger(__name__)

# ── PyTorch availability check ────────────────────────────────────────────────

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    _HAS_TORCH = True
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("PyTorch %s detected. Device: %s", torch.__version__, DEVICE)
except ImportError:
    _HAS_TORCH = False
    logger.warning("PyTorch not installed. LSTM model unavailable.")
    DEVICE = None


# ── Dataset builder ───────────────────────────────────────────────────────────

def build_sequences(
    X: np.ndarray,
    y: np.ndarray,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a flat feature matrix into overlapping sequences.

    Args:
        X        : (n_samples, n_features) array
        y        : (n_samples,) label array
        lookback : sequence length

    Returns:
        X_seq: (n_samples - lookback, lookback, n_features)
        y_seq: (n_samples - lookback,)
    """
    X_seq, y_seq = [], []
    for i in range(lookback, len(X)):
        X_seq.append(X[i - lookback:i])
        y_seq.append(y[i])
    return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32)


# ── Model architecture ────────────────────────────────────────────────────────

class ForexLSTM(nn.Module):
    """
    Stacked LSTM for binary classification.

    Input shape:  (batch, seq_len, n_features)
    Output shape: (batch, 1) — raw logit (use sigmoid for probability)
    """

    def __init__(
        self,
        n_features: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        bidirectional: bool = False,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )
        lstm_out_size = hidden_size * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(lstm_out_size, 1)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        lstm_out, _ = self.lstm(x)
        # Take the last timestep output
        last = lstm_out[:, -1, :]
        return self.fc(self.dropout(last))


# ── Training loop ─────────────────────────────────────────────────────────────

def train_lstm(
    df: pd.DataFrame,
    lookback: int | None = None,
    epochs: int | None = None,
    batch_size: int | None = None,
    lr: float | None = None,
    symbol: str = "eurusd",
) -> dict:
    """
    Train a ForexLSTM and return a results dict with the trained model,
    training history, and test predictions.

    Args:
        df        : Feature-engineered DataFrame (output of build_features)
        lookback  : Sequence length (default: cfg.lstm_lookback)
        epochs    : Number of training epochs
        batch_size: Batch size
        lr        : Learning rate
        symbol    : Used for model filename
    """
    if not _HAS_TORCH:
        raise ImportError(
            "PyTorch is required for the LSTM model.\n"
            "Install with: pip install torch --index-url https://download.pytorch.org/whl/cpu"
        )

    lookback   = lookback   or cfg.lstm_lookback
    epochs     = epochs     or cfg.lstm_epochs
    batch_size = batch_size or cfg.lstm_batch_size
    lr         = lr         or cfg.lstm_learning_rate

    feature_cols = get_feature_columns(df)
    X_all = df[feature_cols].values.astype(np.float32)
    y_all = df["Target"].values.astype(np.float32)
    n = len(X_all)

    # Chronological split
    n_test  = int(n * cfg.test_size)
    n_val   = int(n * cfg.val_size)
    n_train = n - n_test - n_val

    # Scale (fit on train only)
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_raw = scaler.fit_transform(X_all[:n_train])
    X_val_raw   = scaler.transform(X_all[n_train:n_train + n_val])
    X_test_raw  = scaler.transform(X_all[n_train + n_val:])
    y_train_raw = y_all[:n_train]
    y_val_raw   = y_all[n_train:n_train + n_val]
    y_test_raw  = y_all[n_train + n_val:]

    # Build sequences
    X_train, y_train = build_sequences(X_train_raw, y_train_raw, lookback)
    X_val,   y_val   = build_sequences(X_val_raw,   y_val_raw,   lookback)
    X_test,  y_test  = build_sequences(X_test_raw,  y_test_raw,  lookback)

    logger.info(
        "LSTM sequences — train=%d  val=%d  test=%d  features=%d",
        len(X_train), len(X_val), len(X_test), X_train.shape[2],
    )

    # DataLoaders
    def to_loader(X, y, shuffle=False):
        ds = TensorDataset(torch.tensor(X), torch.tensor(y).unsqueeze(1))
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader = to_loader(X_train, y_train, shuffle=False)   # no shuffle for time series
    val_loader   = to_loader(X_val,   y_val)

    # Model
    n_features = X_train.shape[2]
    model = ForexLSTM(
        n_features=n_features,
        hidden_size=cfg.lstm_hidden_size,
        num_layers=cfg.lstm_num_layers,
        dropout=cfg.lstm_dropout,
    ).to(DEVICE)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5, verbose=False
    )

    # Training
    history: dict[str, list] = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        # ── Train ──────────────────────────────────────────────
        model.train()
        train_losses = []
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss   = criterion(logits, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_losses.append(loss.item())

        # ── Validate ────────────────────────────────────────────
        model.eval()
        val_losses, val_preds, val_true = [], [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(DEVICE), y_batch.to(DEVICE)
                logits = model(X_batch)
                val_losses.append(criterion(logits, y_batch).item())
                probs = torch.sigmoid(logits).cpu().numpy().flatten()
                val_preds.extend((probs > 0.5).astype(int).tolist())
                val_true.extend(y_batch.cpu().numpy().flatten().astype(int).tolist())

        train_loss = np.mean(train_losses)
        val_loss   = np.mean(val_losses)
        val_acc    = np.mean(np.array(val_preds) == np.array(val_true))
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch % 10 == 0 or epoch == 1:
            logger.info(
                "Epoch %3d/%d — train_loss=%.4f  val_loss=%.4f  val_acc=%.4f",
                epoch, epochs, train_loss, val_loss, val_acc,
            )

    # Restore best weights
    if best_state:
        model.load_state_dict(best_state)

    # Test evaluation
    model.eval()
    with torch.no_grad():
        X_test_t = torch.tensor(X_test).to(DEVICE)
        logits   = model(X_test_t)
        probs    = torch.sigmoid(logits).cpu().numpy().flatten()
        test_preds = (probs > 0.5).astype(int)

    from sklearn.metrics import accuracy_score, f1_score
    test_acc = accuracy_score(y_test.astype(int), test_preds)
    test_f1  = f1_score(y_test.astype(int), test_preds, zero_division=0)
    logger.info("LSTM Test: acc=%.4f  f1=%.4f", test_acc, test_f1)

    # Save model weights
    model_path = cfg.models_dir / f"lstm_{symbol}.pt"
    torch.save({
        "state_dict": model.state_dict(),
        "n_features":  n_features,
        "lookback":    lookback,
        "hidden_size": cfg.lstm_hidden_size,
        "num_layers":  cfg.lstm_num_layers,
        "dropout":     cfg.lstm_dropout,
    }, model_path)
    logger.info("LSTM saved → %s", model_path)

    return {
        "model":       model,
        "history":     history,
        "test_acc":    test_acc,
        "test_f1":     test_f1,
        "test_preds":  test_preds,
        "y_test":      y_test.astype(int),
        "probs":       probs,
        "model_path":  str(model_path),
        "scaler":      scaler,
        "feature_cols": feature_cols,
    }


def predict_lstm(
    model: "ForexLSTM",
    X_seq: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run inference on a prepared sequence array.

    Returns (predictions, probabilities).
    """
    if not _HAS_TORCH:
        raise ImportError("PyTorch not available.")
    model.eval()
    with torch.no_grad():
        X_t  = torch.tensor(X_seq.astype(np.float32)).to(DEVICE)
        logits = model(X_t)
        probs  = torch.sigmoid(logits).cpu().numpy().flatten()
    return (probs > 0.5).astype(int), probs
