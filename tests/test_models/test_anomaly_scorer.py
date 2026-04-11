"""Tests for src/models/anomaly_scorer.py — TEST 4.7

Covers:
- fit(): builds a sorted percentile curve from reconstruction errors
- score(): raises before fit, returns [0,1], error above max returns 1.0
- score_batch(): vectorised equivalent of score()
- save_curve() / load_curve(): roundtrip persistence
- Anomalous errors score strictly higher than normal baseline

No running Docker services required — LSTMAutoencoder is mocked.
"""

import pathlib
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from src.models.anomaly_scorer import AnomalyScorer


# ── Helpers ───────────────────────────────────────────────────────────────────

def _mock_model(errors: list[float]) -> MagicMock:
    """Return a mock LSTMAutoencoder whose reconstruction_error() returns fixed values."""
    model = MagicMock()
    # Each call to reconstruction_error returns the next slice of errors
    tensors = [torch.tensor([e], dtype=torch.float32) for e in errors]
    model.reconstruction_error.side_effect = tensors
    return model


def _dataloader_of(n: int) -> DataLoader:
    """Return a DataLoader with n dummy single-session batches.

    Uses SessionDataset (not TensorDataset) so batches are tensors with .to().
    """
    from src.models.data_loader import SessionDataset
    tensors = [torch.zeros(50, 5) for _ in range(n)]
    return DataLoader(SessionDataset(tensors), batch_size=1, shuffle=False)


def _fitted_scorer(errors: list[float]) -> AnomalyScorer:
    """Return an AnomalyScorer already fitted on the given errors."""
    scorer = AnomalyScorer()
    model = _mock_model(errors)
    dl = _dataloader_of(len(errors))
    scorer.fit(model, dl)
    return scorer


# ── Pre-fit guards ────────────────────────────────────────────────────────────

class TestAnomalyScorerPreFit:
    """Methods must raise RuntimeError before fit() is called."""

    def test_score_raises_before_fit(self) -> None:
        with pytest.raises(RuntimeError, match="fit\\(\\)"):
            AnomalyScorer().score(0.5)

    def test_score_batch_raises_before_fit(self) -> None:
        with pytest.raises(RuntimeError, match="fit\\(\\)"):
            AnomalyScorer().score_batch(np.array([0.5]))

    def test_save_curve_raises_before_fit(self) -> None:
        with pytest.raises(RuntimeError, match="fit\\(\\)"):
            AnomalyScorer().save_curve("/tmp/curve.npy")

    def test_percentile_curve_is_none_before_fit(self) -> None:
        assert AnomalyScorer().percentile_curve is None


# ── fit() ─────────────────────────────────────────────────────────────────────

class TestAnomalyScorerFit:
    """Tests for AnomalyScorer.fit()."""

    def test_fit_returns_sorted_array(self) -> None:
        """Curve must be sorted ascending; compare via numpy isclose to handle float32."""
        errors = [0.5, 0.1, 0.9, 0.3]
        scorer = _fitted_scorer(errors)
        curve = scorer.percentile_curve
        assert curve is not None
        assert list(curve) == sorted(curve.tolist())  # sorted(curve) == curve

    def test_fit_curve_length_matches_sessions(self) -> None:
        errors = [0.1, 0.2, 0.3, 0.4, 0.5]
        scorer = _fitted_scorer(errors)
        assert len(scorer.percentile_curve) == len(errors)

    def test_fit_curve_is_float32(self) -> None:
        scorer = _fitted_scorer([0.1, 0.2, 0.3])
        assert scorer.percentile_curve.dtype == np.float32


# ── score() ───────────────────────────────────────────────────────────────────

class TestAnomalyScorerScore:
    """Tests for AnomalyScorer.score()."""

    def test_score_returns_float(self) -> None:
        scorer = _fitted_scorer([0.1, 0.2, 0.3, 0.4, 0.5])
        result = scorer.score(0.3)
        assert isinstance(result, float)

    def test_score_in_0_1_range(self) -> None:
        scorer = _fitted_scorer([0.1, 0.2, 0.3, 0.4, 0.5])
        for val in [0.0, 0.15, 0.3, 0.5, 1.0]:
            s = scorer.score(val)
            assert 0.0 <= s <= 1.0, f"score({val}) = {s} out of [0,1]"

    def test_error_above_max_returns_1(self) -> None:
        scorer = _fitted_scorer([0.1, 0.2, 0.3])
        assert scorer.score(999.0) == pytest.approx(1.0)

    def test_error_equal_to_max_returns_1(self) -> None:
        """Querying with the exact stored max value must return 1.0.

        Uses the actual curve value to avoid float32/float64 rounding mismatch.
        """
        scorer = _fitted_scorer([0.1, 0.2, 0.3])
        max_val = float(scorer.percentile_curve[-1])
        assert scorer.score(max_val) == pytest.approx(1.0)

    def test_error_below_min_returns_near_0(self) -> None:
        scorer = _fitted_scorer([0.5, 0.6, 0.7, 0.8, 0.9])
        s = scorer.score(0.0)
        assert s == pytest.approx(0.0)

    def test_known_percentile_rank_correct(self) -> None:
        """score() must return the fraction of training errors ≤ query error.

        Uses the actual stored curve value to avoid float32/float64 precision mismatch
        (torch tensors → float32 → numpy; Python literals are float64).
        """
        errors = [0.1, 0.2, 0.3, 0.4, 0.5]
        scorer = _fitted_scorer(errors)
        # Read the exact 3rd value from the stored float32 curve
        third_val = float(scorer.percentile_curve[2])
        # searchsorted(curve, third_val, side="right") = 3 → rank = 3/5
        assert scorer.score(third_val) == pytest.approx(3 / 5)

    def test_higher_error_produces_higher_score(self) -> None:
        scorer = _fitted_scorer([0.1, 0.2, 0.3, 0.4, 0.5])
        assert scorer.score(0.4) > scorer.score(0.2)


# ── score_batch() ─────────────────────────────────────────────────────────────

class TestAnomalyScorerScoreBatch:
    """Tests for AnomalyScorer.score_batch()."""

    def test_score_batch_matches_individual_scores(self) -> None:
        errors = [0.1, 0.2, 0.3, 0.4, 0.5]
        scorer = _fitted_scorer(errors)
        queries = np.array([0.15, 0.35, 0.55], dtype=np.float32)
        batch_result = scorer.score_batch(queries)
        for i, q in enumerate(queries):
            assert batch_result[i] == pytest.approx(scorer.score(float(q)))

    def test_score_batch_returns_float32_array(self) -> None:
        scorer = _fitted_scorer([0.1, 0.2, 0.3])
        result = scorer.score_batch(np.array([0.1, 0.2]))
        assert result.dtype == np.float32

    def test_score_batch_all_values_in_0_1(self) -> None:
        scorer = _fitted_scorer([0.1, 0.2, 0.3])
        result = scorer.score_batch(np.array([0.0, 0.2, 999.0]))
        assert ((result >= 0.0) & (result <= 1.0)).all()


# ── Persistence ───────────────────────────────────────────────────────────────

class TestAnomalyScorerPersistence:
    """Tests for save_curve() and load_curve()."""

    def test_save_and_load_roundtrip(self, tmp_path: pathlib.Path) -> None:
        errors = [0.1, 0.2, 0.3, 0.4, 0.5]
        scorer = _fitted_scorer(errors)
        curve_path = str(tmp_path / "curve.npy")
        scorer.save_curve(curve_path)

        loader = AnomalyScorer()
        loader.load_curve(curve_path)
        assert np.allclose(loader.percentile_curve, scorer.percentile_curve)

    def test_loaded_scorer_produces_same_scores(self, tmp_path: pathlib.Path) -> None:
        errors = [0.1, 0.2, 0.3, 0.4, 0.5]
        scorer = _fitted_scorer(errors)
        curve_path = str(tmp_path / "curve.npy")
        scorer.save_curve(curve_path)

        loader = AnomalyScorer()
        loader.load_curve(curve_path)
        assert loader.score(0.3) == pytest.approx(scorer.score(0.3))


# ── Anomalous vs normal ───────────────────────────────────────────────────────

class TestAnomalyVsNormal:
    """Anomalous errors must consistently score higher than normal errors."""

    def test_anomalous_scores_strictly_higher_than_normal_median(self) -> None:
        normal_errors = list(np.linspace(0.01, 0.10, 100))
        scorer = _fitted_scorer(normal_errors)
        normal_score = scorer.score(0.05)   # typical normal error
        anomalous_score = scorer.score(0.50)  # clearly anomalous
        assert anomalous_score > normal_score
