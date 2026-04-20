"""Tests for src/models/ensemble.py — TEST 4.10

Covers:
- Weight validation: weights must sum to 1.0
- score() formula: ensemble_score = 0.6 * lstm_score + 0.4 * c3p_score
- is_anomaly: True when ensemble_score >= threshold, False when below
- Threshold boundary: exactly at threshold triggers is_anomaly=True
- Return dict contains required keys

No running Docker services required — pure logic, no mocking needed.
"""

import pytest

from src.models.ensemble import EnsembleScorer


# ── Initialisation ────────────────────────────────────────────────────────────

class TestEnsembleScorerInit:
    """Tests for EnsembleScorer.__init__()."""

    def test_default_weights_sum_to_one(self) -> None:
        scorer = EnsembleScorer()
        assert scorer.lstm_weight + scorer.c3p_weight == pytest.approx(1.0)

    def test_default_lstm_weight(self) -> None:
        scorer = EnsembleScorer()
        assert scorer.lstm_weight == pytest.approx(0.6)

    def test_default_c3p_weight(self) -> None:
        scorer = EnsembleScorer()
        assert scorer.c3p_weight == pytest.approx(0.4)

    def test_default_threshold(self) -> None:
        scorer = EnsembleScorer()
        assert scorer.threshold == pytest.approx(0.65)

    def test_invalid_weights_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match="sum to 1.0"):
            EnsembleScorer(lstm_weight=0.5, c3p_weight=0.3)

    def test_zero_weights_raise_value_error(self) -> None:
        with pytest.raises(ValueError):
            EnsembleScorer(lstm_weight=0.0, c3p_weight=0.0)

    def test_custom_valid_weights_accepted(self) -> None:
        scorer = EnsembleScorer(lstm_weight=0.7, c3p_weight=0.3)
        assert scorer.lstm_weight == pytest.approx(0.7)

    def test_custom_threshold_stored(self) -> None:
        scorer = EnsembleScorer(threshold=0.8)
        assert scorer.threshold == pytest.approx(0.8)


# ── score() formula ───────────────────────────────────────────────────────────

class TestEnsembleScorerFormula:
    """Tests for the weighted ensemble formula."""

    def test_score_formula_with_default_weights(self) -> None:
        scorer = EnsembleScorer()
        result = scorer.score(lstm_score=0.8, c3p_score=0.4)
        expected = 0.6 * 0.8 + 0.4 * 0.4
        assert result["ensemble_score"] == pytest.approx(expected)

    def test_score_formula_with_custom_weights(self) -> None:
        scorer = EnsembleScorer(lstm_weight=0.7, c3p_weight=0.3)
        result = scorer.score(lstm_score=1.0, c3p_score=0.0)
        assert result["ensemble_score"] == pytest.approx(0.7)

    def test_both_scores_zero_gives_zero_ensemble(self) -> None:
        scorer = EnsembleScorer()
        result = scorer.score(0.0, 0.0)
        assert result["ensemble_score"] == pytest.approx(0.0)

    def test_both_scores_one_gives_one_ensemble(self) -> None:
        scorer = EnsembleScorer()
        result = scorer.score(1.0, 1.0)
        assert result["ensemble_score"] == pytest.approx(1.0)


# ── is_anomaly decision ───────────────────────────────────────────────────────

class TestEnsembleScorerIsAnomaly:
    """Tests for the is_anomaly threshold logic."""

    def test_is_anomaly_true_when_above_threshold(self) -> None:
        scorer = EnsembleScorer(threshold=0.65)
        result = scorer.score(lstm_score=0.9, c3p_score=0.9)
        assert result["is_anomaly"] is True

    def test_is_anomaly_false_when_below_threshold(self) -> None:
        scorer = EnsembleScorer(threshold=0.65)
        result = scorer.score(lstm_score=0.1, c3p_score=0.1)
        assert result["is_anomaly"] is False

    def test_is_anomaly_true_at_exact_threshold(self) -> None:
        """ensemble_score == threshold must trigger is_anomaly=True."""
        scorer = EnsembleScorer(lstm_weight=1.0, c3p_weight=0.0, threshold=0.65)
        result = scorer.score(lstm_score=0.65, c3p_score=0.0)
        assert result["ensemble_score"] == pytest.approx(0.65)
        assert result["is_anomaly"] is True

    def test_is_anomaly_false_just_below_threshold(self) -> None:
        scorer = EnsembleScorer(lstm_weight=1.0, c3p_weight=0.0, threshold=0.65)
        result = scorer.score(lstm_score=0.649, c3p_score=0.0)
        assert result["is_anomaly"] is False

    def test_custom_threshold_respected(self) -> None:
        scorer = EnsembleScorer(threshold=0.9)
        result = scorer.score(lstm_score=0.8, c3p_score=0.8)
        # ensemble = 0.6*0.8 + 0.4*0.8 = 0.8 < 0.9
        assert result["is_anomaly"] is False


# ── Return dict structure ─────────────────────────────────────────────────────

class TestEnsembleScorerReturnDict:
    """Tests for the score() return value structure."""

    def test_score_returns_dict(self) -> None:
        result = EnsembleScorer().score(0.5, 0.5)
        assert isinstance(result, dict)

    def test_score_dict_has_ensemble_score_key(self) -> None:
        result = EnsembleScorer().score(0.5, 0.5)
        assert "ensemble_score" in result

    def test_score_dict_has_is_anomaly_key(self) -> None:
        result = EnsembleScorer().score(0.5, 0.5)
        assert "is_anomaly" in result

    def test_score_dict_has_threshold_key(self) -> None:
        result = EnsembleScorer().score(0.5, 0.5)
        assert "threshold" in result

    def test_threshold_in_result_matches_configured_threshold(self) -> None:
        scorer = EnsembleScorer(threshold=0.75)
        result = scorer.score(0.5, 0.5)
        assert result["threshold"] == pytest.approx(0.75)

    def test_is_anomaly_is_bool(self) -> None:
        result = EnsembleScorer().score(0.5, 0.5)
        assert isinstance(result["is_anomaly"], bool)

    def test_ensemble_score_is_float(self) -> None:
        result = EnsembleScorer().score(0.5, 0.5)
        assert isinstance(result["ensemble_score"], float)


# ── LSTM standby mode ─────────────────────────────────────────────────────────

class TestLSTMStandbyMode:
    """Tests for LSTM_INFERENCE_ENABLED=false behaviour (Task 1)."""

    def test_lstm_disabled_score_is_zero(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LSTM_INFERENCE_ENABLED", "false")
        scorer = EnsembleScorer()
        result = scorer.score(lstm_score=0.9, c3p_score=0.3)
        assert result["lstm_score"] == pytest.approx(0.0)
        assert result["lstm_anomaly"] is False

    def test_lstm_disabled_c3p_still_works(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("LSTM_INFERENCE_ENABLED", "false")
        scorer = EnsembleScorer(
            threshold_c3p=0.65,
            scoring_mode="dual",
        )
        result = scorer.score(lstm_score=0.9, c3p_score=0.8)
        assert result["is_anomaly"] is True
        assert result["trigger_source"] == "c3p"

    def test_lstm_enabled_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("LSTM_INFERENCE_ENABLED", raising=False)
        scorer = EnsembleScorer()
        result = scorer.score(lstm_score=0.5, c3p_score=0.0)
        assert result["lstm_score"] == pytest.approx(0.5)
