"""LSTM-Autoencoder trainer.

Training pipeline (in order):
    1. Load normal feature Parquet from DATA_RAW_NORMAL_PATH.
    2. Split 80% train / 20% validation (both normal-only).
    3. Train LSTM-AE on normal training set (Adam, lr=1e-3, batch=64).
    4. Validate on normal val set — early stopping monitors val MSE.
    5. Build percentile curve via AnomalyScorer.fit() on training set.
    6. Log model + curve artifact to MLflow.

CRITICAL:
    - This file NEVER imports or calls ctgan_augmenter.
    - Anomalous data (data/raw/anomalous/) is NEVER passed to this trainer.
    - Persistence is via MLflow only — never torch.save().
"""

import json
import logging
import os
import tempfile
from datetime import datetime
from typing import Optional

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader

from src.models.anomaly_scorer import AnomalyScorer
from src.models.data_loader import build_dataloaders
from src.models.lstm_autoencoder import LSTMAutoencoder

logger = logging.getLogger(__name__)

# ── Environment-driven hyper-parameters ───────────────────────────────────────
_LR: float = float(os.getenv("TRAIN_LEARNING_RATE", "1e-3"))
_BATCH_SIZE: int = int(os.getenv("TRAIN_BATCH_SIZE", "64"))
_MAX_EPOCHS: int = int(os.getenv("TRAIN_MAX_EPOCHS", "100"))
_PATIENCE: int = int(os.getenv("TRAIN_EARLY_STOPPING_PATIENCE", "10"))
_EXPERIMENT: str = os.getenv("MLFLOW_EXPERIMENT_NAME", "lstm-autoencoder")
_RUN_PREFIX: str = os.getenv("MLFLOW_RUN_PREFIX", "run")
_TRACKING_URI: str = os.getenv(
    "MLFLOW_TRACKING_URI_INTERNAL",
    os.getenv("MLFLOW_TRACKING_URI_EXTERNAL", "http://localhost:5000"),
)
_DEVICE: str = os.getenv("TORCH_DEVICE", "cpu")

# ── Data provenance tags ───────────────────────────────────────────────────────
# Read at module load time so callers can override via env vars before importing.
_DATA_TAG: str = os.getenv("TRAIN_DATA_TAG", "normal_only")
_DATA_SEED: str = os.getenv("TRAIN_DATA_SEED", "42")
_DATA_ANOMALY_RATIO: str = os.getenv("TRAIN_DATA_ANOMALY_RATIO", "0.0")

# Threshold: mean reconstruction error + N standard deviations over training set.
_THRESHOLD_SIGMA: float = float(os.getenv("TRAIN_THRESHOLD_SIGMA", "3.0"))
_THRESHOLD_JSON_PATH: str = os.getenv("THRESHOLD_JSON_PATH", "/app/data/threshold.json")


def _run_epoch(
    model: LSTMAutoencoder,
    loader: DataLoader,
    criterion: nn.MSELoss,
    optimizer: Optional[Adam],
    device: torch.device,
) -> float:
    """Run one full pass over a DataLoader.

    Args:
        model: The autoencoder.
        loader: DataLoader to iterate.
        criterion: MSE loss function.
        optimizer: If provided, performs a backward pass (training mode).
                   If None, runs in eval mode (validation).
        device: Torch device.

    Returns:
        Mean MSE loss over all batches.
    """
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    n_batches = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in loader:
            x = batch.to(device)
            x_hat = model(x)
            loss = criterion(x_hat, x)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                # Clip gradients to prevent exploding gradient divergence
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(n_batches, 1)


def train(
    parquet_path: Optional[str] = None,
    device_str: Optional[str] = None,
) -> tuple[LSTMAutoencoder, AnomalyScorer, str]:
    """Train the LSTM-Autoencoder and log everything to MLflow.

    Args:
        parquet_path: Path to normal feature Parquet directory.
            Defaults to DATA_RAW_NORMAL_PATH env var.
        device_str: Torch device string ('cpu' or 'cuda').
            Defaults to TORCH_DEVICE env var.

    Returns:
        Tuple of (trained_model, fitted_scorer, mlflow_run_id).
    """
    device = torch.device(device_str or _DEVICE)
    logger.info("Training on device: %s", device)

    # ── Step 1-2: Build DataLoaders ───────────────────────────────────────────
    train_loader, val_loader = build_dataloaders(
        parquet_path=parquet_path,
        batch_size=_BATCH_SIZE,
    )

    # ── Initialise model, loss, optimiser ────────────────────────────────────
    model = LSTMAutoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=_LR)

    # ── MLflow setup ──────────────────────────────────────────────────────────
    mlflow.set_tracking_uri(_TRACKING_URI)
    mlflow.set_experiment(_EXPERIMENT)
    run_name = f"{_RUN_PREFIX}_{datetime.utcnow().strftime('%Y%m%dT%H%M%S')}"

    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id
        mlflow.log_params({
            "learning_rate": _LR,
            "batch_size": _BATCH_SIZE,
            "max_epochs": _MAX_EPOCHS,
            "early_stopping_patience": _PATIENCE,
            "device": str(device),
        })
        # Tag this run with data provenance so contaminated runs are
        # distinguishable from clean normal-only runs in the MLflow UI.
        mlflow.set_tags({
            "data": _DATA_TAG,
            "seed": _DATA_SEED,
            "anomaly_ratio": _DATA_ANOMALY_RATIO,
        })

        # ── Step 3-4: Training loop with early stopping ───────────────────────
        best_val_loss = float("inf")
        epochs_without_improvement = 0
        best_state: Optional[dict] = None

        for epoch in range(1, _MAX_EPOCHS + 1):
            train_loss = _run_epoch(model, train_loader, criterion, optimizer, device)
            val_loss = _run_epoch(model, val_loader, criterion, None, device)

            mlflow.log_metrics(
                {"train_loss": train_loss, "val_loss": val_loss},
                step=epoch,
            )
            logger.info(
                "Epoch %d/%d — train_loss=%.6f val_loss=%.6f",
                epoch, _MAX_EPOCHS, train_loss, val_loss,
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                # Keep a snapshot of the best weights in memory
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= _PATIENCE:
                logger.info(
                    "Early stopping triggered at epoch %d (patience=%d)",
                    epoch, _PATIENCE,
                )
                break

        mlflow.log_metric("best_val_loss", best_val_loss)

        # Restore best weights
        if best_state is not None:
            model.load_state_dict(best_state)
        model.to(device)

        # ── Step 5: Build percentile curve ────────────────────────────────────
        scorer = AnomalyScorer()
        scorer.fit(model, train_loader, device=str(device))

        # ── Step 6: Log model + curve artifact to MLflow ──────────────────────
        mlflow.pytorch.log_model(model, artifact_path="model")

        with tempfile.TemporaryDirectory() as tmp:
            curve_path = os.path.join(tmp, "percentile_curve.npy")
            scorer.save_curve(curve_path)
            mlflow.log_artifact(curve_path, artifact_path="scorer")

        # ── Step 7: Compute and log reconstruction error threshold ────────────
        # Threshold = mean + THRESHOLD_SIGMA * std over normal training errors.
        # Also saved as threshold.json for evaluate.py to consume.
        curve = scorer.percentile_curve
        if curve is not None and len(curve) > 0:
            err_mean = float(np.mean(curve))
            err_std  = float(np.std(curve))
            err_p95  = float(np.percentile(curve, 95))
            threshold_val = float(err_mean + _THRESHOLD_SIGMA * err_std)

            mlflow.log_metrics({
                "recon_error_mean": err_mean,
                "recon_error_std":  err_std,
                "recon_error_p95":  err_p95,
                "recon_error_threshold_mean_plus_3std": threshold_val,
            })

            threshold_payload = {
                "mean": err_mean,
                "std":  err_std,
                "p95":  err_p95,
                "threshold": threshold_val,
                "sigma": _THRESHOLD_SIGMA,
                "run_id": run_id,
                "data_tag": _DATA_TAG,
                "anomaly_ratio": _DATA_ANOMALY_RATIO,
                "seed": _DATA_SEED,
            }

            with tempfile.TemporaryDirectory() as tmp2:
                tj_path = os.path.join(tmp2, "threshold.json")
                with open(tj_path, "w") as fh:
                    json.dump(threshold_payload, fh, indent=2)
                mlflow.log_artifact(tj_path, artifact_path="")

                # Also write to the configured path for evaluate.py
                try:
                    import pathlib
                    pathlib.Path(_THRESHOLD_JSON_PATH).parent.mkdir(
                        parents=True, exist_ok=True
                    )
                    pathlib.Path(_THRESHOLD_JSON_PATH).write_text(
                        json.dumps(threshold_payload, indent=2),
                        encoding="utf-8",
                    )
                    logger.info("threshold.json written to %s", _THRESHOLD_JSON_PATH)
                except OSError as exc:
                    logger.warning(
                        "Could not write threshold.json to %s: %s",
                        _THRESHOLD_JSON_PATH, exc,
                    )

            logger.info(
                "Threshold: mean=%.6f  std=%.6f  p95=%.6f  "
                "mean+%gσ=%.6f",
                err_mean, err_std, err_p95, _THRESHOLD_SIGMA, threshold_val,
            )

        logger.info("MLflow run %s completed — best_val_loss=%.6f", run_id, best_val_loss)

    return model, scorer, run_id
