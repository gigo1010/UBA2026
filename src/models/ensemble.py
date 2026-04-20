"""Ensemble scorer — merges LSTM and C3P anomaly scores into a unified alert.

Supports two scoring modes (SCORING_MODE env var):
  ensemble — weighted average with single threshold (legacy, backward-compatible)
  dual     — each detector has its own threshold; alert fires on OR logic

LSTM inference can be disabled independently of scoring mode via
LSTM_INFERENCE_ENABLED=false.  When disabled lstm_score is forced to 0.0
and the LSTM forward pass is skipped by the caller; the LSTM code, model,
and tests remain intact in the project.

Formula (ensemble mode):
    ensemble_score = ENSEMBLE_LSTM_WEIGHT * lstm_score
                   + ENSEMBLE_C3P_WEIGHT  * c3p_score

Formula (dual mode):
    lstm_anomaly = lstm_enabled AND lstm_score >= ANOMALY_THRESHOLD_LSTM
    c3p_anomaly  = c3p_score  >= ANOMALY_THRESHOLD_C3P
    is_anomaly   = lstm_anomaly OR c3p_anomaly

Default weights: 0.6 (LSTM) + 0.4 (C3P) — must sum to 1.0.
"""

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

# Module-level defaults (read once at import for weight/threshold parameters)
_LSTM_WEIGHT: float = float(os.getenv("ENSEMBLE_LSTM_WEIGHT", "0.6"))
_C3P_WEIGHT: float = float(os.getenv("ENSEMBLE_C3P_WEIGHT", "0.4"))
_THRESHOLD: float = float(os.getenv("ANOMALY_THRESHOLD", "0.65"))


class EnsembleScorer:
    """Weighted ensemble of LSTM and C3P anomaly scores.

    Args:
        lstm_weight: Weight applied to lstm_score (default 0.6).
        c3p_weight: Weight applied to c3p_score (default 0.4).
        threshold: Decision boundary for ensemble mode (default 0.65).
        threshold_lstm: Per-detector threshold for dual mode (default 0.80).
        threshold_c3p: Per-detector threshold for dual mode (default 0.65).
        scoring_mode: 'ensemble' or 'dual' — reads SCORING_MODE env var if None.

    Raises:
        ValueError: If weights do not sum to 1.0 (within floating-point tolerance).
    """

    def __init__(
        self,
        lstm_weight: float = _LSTM_WEIGHT,
        c3p_weight: float = _C3P_WEIGHT,
        threshold: float = _THRESHOLD,
        threshold_lstm: Optional[float] = None,
        threshold_c3p: Optional[float] = None,
        scoring_mode: Optional[str] = None,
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
        self._threshold_lstm = (
            threshold_lstm if threshold_lstm is not None
            else float(os.getenv("ANOMALY_THRESHOLD_LSTM", "0.80"))
        )
        self._threshold_c3p = (
            threshold_c3p if threshold_c3p is not None
            else float(os.getenv("ANOMALY_THRESHOLD_C3P", "0.65"))
        )
        # Read SCORING_MODE fresh at init so tests can monkeypatch it
        self._scoring_mode: str = scoring_mode or os.getenv("SCORING_MODE", "dual")
        self._lstm_enabled: bool = os.getenv("LSTM_INFERENCE_ENABLED", "true").lower() == "true"
        self._lstm_disabled_logged: bool = False

        logger.info(
            "EnsembleScorer initialised — lstm_weight=%.2f c3p_weight=%.2f "
            "threshold=%.2f scoring_mode=%s",
            lstm_weight, c3p_weight, threshold, self._scoring_mode,
        )

    def score(self, lstm_score: float, c3p_score: float) -> dict:
        """Compute ensemble score and anomaly decision.

        Args:
            lstm_score: LSTM reconstruction error percentile score in [0, 1].
            c3p_score: C3P pattern surprisal percentile score in [0, 1].

        Returns:
            Dict with keys: ensemble_score, lstm_score, c3p_score, is_anomaly,
            lstm_anomaly, c3p_anomaly, trigger_source, threshold.
        """
        # ── LSTM standby mode ─────────────────────────────────────────────────
        lstm_enabled: bool = self._lstm_enabled

        if not lstm_enabled:
            if not self._lstm_disabled_logged:
                logger.info("LSTM inference disabled via LSTM_INFERENCE_ENABLED=false")
                self._lstm_disabled_logged = True
            lstm_score = 0.0

        # ── Ensemble score (always computed) ──────────────────────────────────
        ensemble_score = float(
            self._lstm_weight * lstm_score + self._c3p_weight * c3p_score
        )

        # ── Per-detector flags ────────────────────────────────────────────────
        lstm_anomaly: bool = lstm_enabled and lstm_score >= self._threshold_lstm
        c3p_anomaly: bool = c3p_score >= self._threshold_c3p

        # ── Anomaly decision ──────────────────────────────────────────────────
        trigger_source: Optional[str]
        if self._scoring_mode == "dual":
            is_anomaly: bool = lstm_anomaly or c3p_anomaly
            if lstm_anomaly and c3p_anomaly:
                trigger_source = "both"
            elif lstm_anomaly:
                trigger_source = "lstm"
            elif c3p_anomaly:
                trigger_source = "c3p"
            else:
                trigger_source = None
        else:
            is_anomaly = ensemble_score >= self._threshold
            trigger_source = None

        logger.debug(
            "EnsembleScorer.score — lstm=%.4f c3p=%.4f ensemble=%.4f "
            "is_anomaly=%s mode=%s trigger=%s",
            lstm_score, c3p_score, ensemble_score,
            is_anomaly, self._scoring_mode, trigger_source,
        )

        return {
            "ensemble_score": ensemble_score,
            "lstm_score": lstm_score,
            "c3p_score": c3p_score,
            "is_anomaly": is_anomaly,
            "lstm_anomaly": lstm_anomaly,
            "c3p_anomaly": c3p_anomaly,
            "trigger_source": trigger_source,
            "threshold": self._threshold,
            "threshold_lstm": self._threshold_lstm,
            "threshold_c3p": self._threshold_c3p,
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
