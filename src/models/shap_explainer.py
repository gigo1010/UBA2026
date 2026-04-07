"""SHAP explainer for LSTM-Autoencoder feature attribution.

Computes per-feature SHAP values using GradientExplainer on the
LSTMAutoencoder model.  Returns the top-3 feature importances as a
named dict that is passed into the LLM prompt template.

CRITICAL (see CLAUDE.md):
    - Called ONLY after is_anomaly has been determined.
    - Never influences ensemble_score, is_anomaly, or any threshold.
    - Output is used solely for generating human-readable explanations.

Feature names (index → name, fixed by features.py schema):
    0: event_type_encoded
    1: time_delta_s
    2: hour_of_day
    3: resource_sensitivity
    4: bytes_normalized
"""

import logging
from typing import Optional

import numpy as np
import shap
import torch

from src.models.lstm_autoencoder import LSTMAutoencoder

logger = logging.getLogger(__name__)

_FEATURE_NAMES: list[str] = [
    "event_type_encoded",
    "time_delta_s",
    "hour_of_day",
    "resource_sensitivity",
    "bytes_normalized",
]


class SHAPExplainer:
    """SHAP GradientExplainer wrapper for the LSTM-Autoencoder.

    Computes attribution as the mean absolute SHAP value across all
    timesteps for each of the 5 features, then returns the top-3.

    Args:
        model: Trained LSTMAutoencoder (must be in eval mode).
        background: Background tensor of shape [n_bg, seq_len, feature_dim]
            used by GradientExplainer as the baseline distribution.
            Typically a small random sample from the normal training set.
    """

    def __init__(
        self,
        model: LSTMAutoencoder,
        background: torch.Tensor,
    ) -> None:
        model.eval()
        self._model = model
        self._background = background

        # GradientExplainer requires the model to be wrapped so the input
        # passes through the full forward() call.
        self._explainer = shap.GradientExplainer(model, background)
        logger.info(
            "SHAPExplainer initialised — background_samples=%d seq_len=%d feature_dim=%d",
            background.shape[0], background.shape[1], background.shape[2],
        )

    def explain(self, x: torch.Tensor) -> dict[str, float]:
        """Compute per-feature SHAP attributions and return the top-3.

        Args:
            x: Input tensor of shape [1, seq_len, feature_dim] — a single
               session to explain.  Must be on the same device as background.

        Returns:
            Dict mapping feature name → mean absolute SHAP value,
            containing only the 3 most important features, sorted
            descending by importance value.

        Raises:
            ValueError: If x does not have exactly one sample.
        """
        if x.shape[0] != 1:
            raise ValueError(
                f"SHAPExplainer.explain() expects a single sample (batch=1), "
                f"got batch={x.shape[0]}."
            )

        self._model.eval()

        # shap_values shape: [batch, seq_len, feature_dim]
        shap_values = self._explainer.shap_values(x)

        # Handle the case where shap returns a list (multi-output models)
        if isinstance(shap_values, list):
            arr = np.array(shap_values[0])
        else:
            arr = np.array(shap_values)

        # Mean absolute attribution over timesteps → [feature_dim]
        feature_importance = np.abs(arr).mean(axis=(0, 1))  # mean over batch + seq_len

        # Build named attribution dict
        attribution = {
            name: float(feature_importance[i])
            for i, name in enumerate(_FEATURE_NAMES)
        }

        # Return top-3 features sorted by importance (descending)
        top3 = dict(
            sorted(attribution.items(), key=lambda kv: kv[1], reverse=True)[:3]
        )

        logger.debug("SHAP top-3 attribution: %s", top3)
        return top3

    @property
    def feature_names(self) -> list[str]:
        """Ordered list of the 5 feature names."""
        return list(_FEATURE_NAMES)
