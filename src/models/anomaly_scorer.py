"""Anomaly scorer — maps LSTM reconstruction error to a [0, 1] score.

Normalization method: percentile-based (fixed — see CLAUDE.md).

During training:
    1. Compute reconstruction errors for ALL normal training sessions.
    2. Sort into a numpy array → the "percentile curve".
    3. Store curve as a .npy artifact in MLflow alongside the model.

At inference:
    lstm_score = fraction of training errors ≤ new_error
    Errors above the maximum training error return 1.0.

Why percentile (not min-max or sigmoid):
    Maps directly to the FPR ≤ 5% SLO — the 95th-percentile normal error
    becomes score ≈ 0.95, making threshold tuning intuitive.
"""

import logging
import os
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.models.lstm_autoencoder import LSTMAutoencoder

logger = logging.getLogger(__name__)

_DEVICE: str = os.getenv("TORCH_DEVICE", "cpu")


class AnomalyScorer:
    """Percentile-based anomaly scorer for LSTM reconstruction errors.

    Usage:
        scorer = AnomalyScorer()
        scorer.fit(model, train_loader)          # build percentile curve
        score = scorer.score(reconstruction_mse) # single float → [0, 1]
        scorer.save_curve("/tmp/curve.npy")       # persist for MLflow
    """

    def __init__(self) -> None:
        self._percentile_curve: Optional[np.ndarray] = None

    # ── Fitting ───────────────────────────────────────────────────────────────

    def fit(
        self,
        model: LSTMAutoencoder,
        dataloader: DataLoader,
        device: Optional[str] = None,
    ) -> np.ndarray:
        """Build the percentile curve from normal training sessions.

        Computes reconstruction errors for every batch in dataloader,
        sorts them, and stores the result internally.

        Args:
            model: Trained LSTMAutoencoder (eval mode enforced internally).
            dataloader: DataLoader yielding normal-session tensors.
            device: Torch device string. Falls back to TORCH_DEVICE env var.

        Returns:
            Sorted numpy array of per-session reconstruction errors (the curve).
        """
        dev = torch.device(device or _DEVICE)
        model.eval()
        model.to(dev)

        errors: list[float] = []
        with torch.no_grad():
            for batch in dataloader:
                x = batch.to(dev)
                per_sample = model.reconstruction_error(x)
                errors.extend(per_sample.cpu().numpy().tolist())

        self._percentile_curve = np.sort(np.array(errors, dtype=np.float32))
        logger.info(
            "Percentile curve built from %d normal sessions — "
            "min=%.6f p50=%.6f p95=%.6f max=%.6f",
            len(errors),
            float(self._percentile_curve[0]),
            float(np.percentile(self._percentile_curve, 50)),
            float(np.percentile(self._percentile_curve, 95)),
            float(self._percentile_curve[-1]),
        )
        return self._percentile_curve

    # ── Scoring ───────────────────────────────────────────────────────────────

    def score(self, reconstruction_error: float) -> float:
        """Normalise a single reconstruction error to [0, 1].

        Args:
            reconstruction_error: Raw MSE from LSTMAutoencoder.reconstruction_error().

        Returns:
            Percentile rank in [0.0, 1.0].

        Raises:
            RuntimeError: If fit() has not been called yet.
        """
        if self._percentile_curve is None:
            raise RuntimeError("AnomalyScorer.fit() must be called before score().")

        curve = self._percentile_curve
        if reconstruction_error >= curve[-1]:
            return 1.0

        rank = float(np.searchsorted(curve, reconstruction_error, side="right")) / len(curve)
        return float(np.clip(rank, 0.0, 1.0))

    def score_batch(self, errors: np.ndarray) -> np.ndarray:
        """Normalise an array of reconstruction errors to [0, 1].

        Args:
            errors: 1-D numpy array of raw MSE values.

        Returns:
            1-D float32 numpy array of percentile ranks.
        """
        if self._percentile_curve is None:
            raise RuntimeError("AnomalyScorer.fit() must be called before score_batch().")

        scores = np.array(
            [self.score(float(e)) for e in errors],
            dtype=np.float32,
        )
        return scores

    # ── Persistence ───────────────────────────────────────────────────────────

    def save_curve(self, path: str) -> None:
        """Save the percentile curve to a .npy file (for MLflow artifact upload).

        Args:
            path: File path ending in .npy.

        Raises:
            RuntimeError: If fit() has not been called.
        """
        if self._percentile_curve is None:
            raise RuntimeError("Nothing to save — call fit() first.")
        np.save(path, self._percentile_curve)
        logger.info("Percentile curve saved to %s (%d points)", path, len(self._percentile_curve))

    def load_curve(self, path: str) -> None:
        """Load a percentile curve from a .npy file.

        Args:
            path: File path ending in .npy.
        """
        self._percentile_curve = np.load(path).astype(np.float32)
        logger.info("Percentile curve loaded from %s (%d points)", path, len(self._percentile_curve))

    @property
    def percentile_curve(self) -> Optional[np.ndarray]:
        """The sorted array of training reconstruction errors, or None if unfit."""
        return self._percentile_curve
