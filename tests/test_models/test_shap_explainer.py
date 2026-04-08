"""Tests for src/models/shap_explainer.py — TEST 4.5

Covers:
- explain(): raises ValueError for batch > 1
- explain(): returns exactly 3 features (top-3)
- explain(): returned keys are a subset of the 5 canonical feature names
- explain(): values are non-negative floats
- explain(): output is deterministic for the same input
- feature_names property: returns the 5 canonical names in order

No running Docker services required — shap.GradientExplainer is mocked.
"""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from src.models.lstm_autoencoder import LSTMAutoencoder
from src.models.shap_explainer import SHAPExplainer

_SEQ_LEN = 10
_FEATURE_DIM = 5
_FEATURE_NAMES = [
    "event_type_encoded",
    "time_delta_s",
    "hour_of_day",
    "resource_sensitivity",
    "bytes_normalized",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_explainer(shap_return: np.ndarray | None = None) -> SHAPExplainer:
    """Return a SHAPExplainer with a mocked GradientExplainer."""
    model = LSTMAutoencoder(
        input_size=_FEATURE_DIM,
        hidden_dim=8,
        latent_dim=4,
        num_layers=2,
        dropout=0.0,
        seq_len=_SEQ_LEN,
    )
    background = torch.zeros(3, _SEQ_LEN, _FEATURE_DIM)

    if shap_return is None:
        # Default: random SHAP values shaped [batch, seq_len, feature_dim]
        shap_return = np.random.rand(1, _SEQ_LEN, _FEATURE_DIM).astype(np.float32)

    with patch("src.models.shap_explainer.shap.GradientExplainer") as mock_cls:
        mock_explainer = MagicMock()
        mock_explainer.shap_values.return_value = shap_return
        mock_cls.return_value = mock_explainer
        explainer = SHAPExplainer(model, background)
        explainer._explainer = mock_explainer  # store mock for later assertions

    return explainer


# ── Input validation ──────────────────────────────────────────────────────────

class TestSHAPExplainerInputValidation:
    """SHAPExplainer.explain() must reject non-singleton batches."""

    def test_raises_for_batch_size_2(self) -> None:
        explainer = _make_explainer()
        x = torch.zeros(2, _SEQ_LEN, _FEATURE_DIM)
        with pytest.raises(ValueError, match="batch=1"):
            explainer.explain(x)

    def test_raises_for_batch_size_0(self) -> None:
        explainer = _make_explainer()
        x = torch.zeros(0, _SEQ_LEN, _FEATURE_DIM)
        with pytest.raises(ValueError):
            explainer.explain(x)

    def test_accepts_batch_size_1(self) -> None:
        explainer = _make_explainer()
        x = torch.zeros(1, _SEQ_LEN, _FEATURE_DIM)
        result = explainer.explain(x)
        assert isinstance(result, dict)


# ── Return value structure ────────────────────────────────────────────────────

class TestSHAPExplainerOutput:
    """Tests for the explain() return value."""

    def test_returns_exactly_3_features(self) -> None:
        explainer = _make_explainer()
        x = torch.zeros(1, _SEQ_LEN, _FEATURE_DIM)
        result = explainer.explain(x)
        assert len(result) == 3

    def test_returned_keys_are_valid_feature_names(self) -> None:
        explainer = _make_explainer()
        x = torch.zeros(1, _SEQ_LEN, _FEATURE_DIM)
        result = explainer.explain(x)
        for key in result:
            assert key in _FEATURE_NAMES, f"Unexpected feature name: {key}"

    def test_values_are_non_negative_floats(self) -> None:
        explainer = _make_explainer()
        x = torch.zeros(1, _SEQ_LEN, _FEATURE_DIM)
        result = explainer.explain(x)
        for key, val in result.items():
            assert isinstance(val, float), f"{key} value is not float"
            assert val >= 0.0, f"{key} value {val} is negative"

    def test_top_3_are_highest_importance(self) -> None:
        """Returned features must have higher values than the excluded 2."""
        fixed_importances = np.array([0.5, 0.1, 0.9, 0.3, 0.7], dtype=np.float32)
        # SHAP values shaped [1, seq_len, 5] — broadcast across timesteps
        shap_vals = np.tile(fixed_importances, (1, _SEQ_LEN, 1))
        explainer = _make_explainer(shap_return=shap_vals)
        x = torch.zeros(1, _SEQ_LEN, _FEATURE_DIM)
        result = explainer.explain(x)

        # Top-3 by mean abs value: indices 2(0.9), 4(0.7), 0(0.5)
        assert set(result.keys()) == {
            _FEATURE_NAMES[2],
            _FEATURE_NAMES[4],
            _FEATURE_NAMES[0],
        }

    def test_output_is_deterministic(self) -> None:
        """Same input + same SHAP mock must produce identical results."""
        fixed_shap = np.ones((1, _SEQ_LEN, _FEATURE_DIM), dtype=np.float32)
        explainer = _make_explainer(shap_return=fixed_shap)
        x = torch.zeros(1, _SEQ_LEN, _FEATURE_DIM)
        r1 = explainer.explain(x)
        r2 = explainer.explain(x)
        assert r1 == r2

    def test_handles_shap_values_as_list(self) -> None:
        """SHAP may return a list for multi-output models — must handle gracefully."""
        shap_vals = [np.random.rand(1, _SEQ_LEN, _FEATURE_DIM).astype(np.float32)]
        explainer = _make_explainer(shap_return=shap_vals)
        x = torch.zeros(1, _SEQ_LEN, _FEATURE_DIM)
        result = explainer.explain(x)
        assert len(result) == 3


# ── feature_names property ────────────────────────────────────────────────────

class TestSHAPExplainerFeatureNames:
    """Tests for the feature_names property."""

    def test_feature_names_returns_5_names(self) -> None:
        explainer = _make_explainer()
        assert len(explainer.feature_names) == 5

    def test_feature_names_match_expected_names(self) -> None:
        explainer = _make_explainer()
        assert explainer.feature_names == _FEATURE_NAMES

    def test_feature_names_returns_copy(self) -> None:
        """Mutating the returned list must not affect the internal state."""
        explainer = _make_explainer()
        names = explainer.feature_names
        names.clear()
        assert len(explainer.feature_names) == 5
