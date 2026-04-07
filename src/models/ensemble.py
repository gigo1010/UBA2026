"""Ensemble scorer — merges LSTM and C3P anomaly scores into a unified alert.

Formula (fixed — see CLAUDE.md Architecture Decisions):
    ensemble_score = ENSEMBLE_LSTM_WEIGHT * lstm_score
                   + ENSEMBLE_C3P_WEIGHT  * c3p_score

    is_anomaly = ensemble_score >= ANOMALY_THRESHOLD

Default weights: 0.6 (LSTM) + 0.4 (C3P) — must sum to 1.0.
Default threshold: 0.65.

Both weights and threshold are configurable via environment variables.
"""

import logging
import os

logger = logging.getLogger(__name__)

# ── Environment-driven parameters ─────────────────────────────────────────────
_LSTM_WEIGHT: float = float(os.getenv("ENSEMBLE_LSTM_WEIGHT", "0.6"))
_C3P_WEIGHT: float = float(os.getenv("ENSEMBLE_C3P_WEIGHT", "0.4"))
_THRESHOLD: float = float(os.getenv("ANOMALY_THRESHOLD", "0.65"))


class EnsembleScorer:
    """Weighted ensemble of LSTM and C3P anomaly scores.

    Args:
        lstm_weight: Weight applied to lstm_score (default 0.6).
        c3p_weight: Weight applied to c3p_score (default 0.4).
        threshold: Decision boundary for is_anomaly (default 0.65).

    Raises:
        ValueError: If weights do not sum to 1.0 (within floating-point tolerance).
    """

    def __init__(
        self,
        lstm_weight: float = _LSTM_WEIGHT,
        c3p_weight: float = _C3P_WEIGHT,
        threshold: float = _THRESHOLD,
    ) -> None:
        if abs(lstm_weight + c3p_weight - 1.0) > 1e-6:
            raise ValueError(
                f"Ensemble weights must sum to 1.0, "
                f"got lstm_weight={lstm_weight} + c3p_weight={c3p_weight} "
                f"= {lstm_weight + c3p_weight:.6f}"
            )
        self._lstm_weight = lstm_weight
        self._c3p_weight = c3p_weight
        self._threshold = threshold

        logger.info(
            "EnsembleScorer initialised — lstm_weight=%.2f c3p_weight=%.2f threshold=%.2f",
            lstm_weight, c3p_weight, threshold,
        )

    def score(self, lstm_score: float, c3p_score: float) -> dict:
        """Compute ensemble score and anomaly decision.

        Args:
            lstm_score: LSTM reconstruction error percentile score in [0, 1].
            c3p_score: C3P pattern surprisal percentile score in [0, 1].

        Returns:
            Dict with keys:
                ensemble_score (float): Weighted sum in [0, 1].
                is_anomaly (bool): True if ensemble_score >= threshold.
                threshold (float): The threshold used for this decision.
        """
        ensemble_score = float(
            self._lstm_weight * lstm_score + self._c3p_weight * c3p_score
        )
        is_anomaly = ensemble_score >= self._threshold

        logger.debug(
            "EnsembleScorer.score — lstm=%.4f c3p=%.4f ensemble=%.4f "
            "threshold=%.2f is_anomaly=%s",
            lstm_score, c3p_score, ensemble_score, self._threshold, is_anomaly,
        )

        return {
            "ensemble_score": ensemble_score,
            "is_anomaly": is_anomaly,
            "threshold": self._threshold,
        }

    @property
    def lstm_weight(self) -> float:
        return self._lstm_weight

    @property
    def c3p_weight(self) -> float:
        return self._c3p_weight

    @property
    def threshold(self) -> float:
        return self._threshold
