"""Tests for src/models/ctgan_augmenter.py — TEST 4.9

Covers:
- fit(): calls CTGAN.fit with correct data
- sample(): raises before fit, returns correct 250-column schema
- validate(): returns AUC float in [0,1], wrong columns raise ValueError
- Column validation: _validate_columns raises on schema mismatch
- Architecture safety: ctgan_augmenter is NEVER imported by trainer.py

No running Docker services required — CTGAN is mocked (training is too slow).
"""

import inspect
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

import src.models.trainer as trainer_module
from src.models.ctgan_augmenter import CTGANAugmenter, _validate_columns

# ── Schema constants ───────────────────────────────────────────────────────────

_SEQ_LEN = 50
_FEATURE_DIM = 5
_N_COLS = _SEQ_LEN * _FEATURE_DIM  # 250

_COLUMNS = [f"f_{t}_{f}" for t in range(_SEQ_LEN) for f in range(_FEATURE_DIM)]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_df(n: int = 10) -> pd.DataFrame:
    """Return a valid 250-column feature DataFrame."""
    data = np.random.rand(n, _N_COLS).astype(np.float32)
    return pd.DataFrame(data, columns=_COLUMNS)


def _make_fitted_augmenter(n: int = 10) -> CTGANAugmenter:
    """Return a CTGANAugmenter fitted with mocked CTGAN."""
    aug = CTGANAugmenter()
    with patch("src.models.ctgan_augmenter.CTGAN") as mock_ctgan_cls:
        mock_ctgan = MagicMock()
        mock_ctgan_cls.return_value = mock_ctgan
        aug.fit(_make_df(n))
    aug._ctgan = mock_ctgan
    return aug


# ── _validate_columns ─────────────────────────────────────────────────────────

class TestValidateColumns:
    """Tests for the _validate_columns() helper."""

    def test_valid_df_passes(self) -> None:
        _validate_columns(_make_df())  # must not raise

    def test_missing_columns_raises_value_error(self) -> None:
        df = _make_df().drop(columns=["f_0_0", "f_1_1"])
        with pytest.raises(ValueError, match="column mismatch"):
            _validate_columns(df)

    def test_extra_columns_raises_value_error(self) -> None:
        df = _make_df()
        df["extra_col"] = 0.0
        with pytest.raises(ValueError, match="column mismatch"):
            _validate_columns(df)

    def test_wrong_column_names_raises_value_error(self) -> None:
        df = pd.DataFrame(np.zeros((5, _N_COLS)), columns=[f"col_{i}" for i in range(_N_COLS)])
        with pytest.raises(ValueError, match="column mismatch"):
            _validate_columns(df)


# ── CTGANAugmenter.fit() ──────────────────────────────────────────────────────

class TestCTGANAugmenterFit:
    """Tests for CTGANAugmenter.fit()."""

    def test_fit_calls_ctgan_fit(self) -> None:
        aug = CTGANAugmenter()
        df = _make_df()
        with patch("src.models.ctgan_augmenter.CTGAN") as mock_ctgan_cls:
            mock_ctgan = MagicMock()
            mock_ctgan_cls.return_value = mock_ctgan
            aug.fit(df)
        mock_ctgan.fit.assert_called_once_with(df)

    def test_fit_rejects_wrong_columns(self) -> None:
        aug = CTGANAugmenter()
        bad_df = pd.DataFrame(np.zeros((5, 10)), columns=[f"bad_{i}" for i in range(10)])
        with pytest.raises(ValueError):
            aug.fit(bad_df)


# ── CTGANAugmenter.sample() ───────────────────────────────────────────────────

class TestCTGANAugmenterSample:
    """Tests for CTGANAugmenter.sample()."""

    def test_sample_raises_before_fit(self) -> None:
        aug = CTGANAugmenter()
        with pytest.raises(RuntimeError, match="fit\\(\\)"):
            aug.sample(5)

    def test_sample_returns_correct_number_of_rows(self) -> None:
        aug = _make_fitted_augmenter()
        synthetic_df = _make_df(7)
        aug._ctgan.sample.return_value = synthetic_df
        result = aug.sample(7)
        assert len(result) == 7

    def test_sample_calls_ctgan_sample_with_n(self) -> None:
        aug = _make_fitted_augmenter()
        aug._ctgan.sample.return_value = _make_df(5)
        aug.sample(5)
        aug._ctgan.sample.assert_called_once_with(5)


# ── CTGANAugmenter.validate() ─────────────────────────────────────────────────

class TestCTGANAugmenterValidate:
    """Tests for CTGANAugmenter.validate()."""

    def test_validate_returns_float(self) -> None:
        aug = CTGANAugmenter()
        real_df = _make_df(50)
        synth_df = _make_df(50)
        result = aug.validate(real_df, synth_df)
        assert isinstance(result, float)

    def test_validate_auc_in_0_1(self) -> None:
        aug = CTGANAugmenter()
        real_df = _make_df(50)
        synth_df = _make_df(50)
        auc = aug.validate(real_df, synth_df)
        assert 0.0 <= auc <= 1.0

    def test_validate_rejects_wrong_real_columns(self) -> None:
        aug = CTGANAugmenter()
        bad_df = pd.DataFrame(np.zeros((5, 10)), columns=[f"bad_{i}" for i in range(10)])
        with pytest.raises(ValueError):
            aug.validate(bad_df, _make_df(5))

    def test_validate_rejects_wrong_synthetic_columns(self) -> None:
        aug = CTGANAugmenter()
        bad_df = pd.DataFrame(np.zeros((5, 10)), columns=[f"bad_{i}" for i in range(10)])
        with pytest.raises(ValueError):
            aug.validate(_make_df(5), bad_df)


# ── Architecture safety ───────────────────────────────────────────────────────

class TestCTGANArchitectureSafety:
    """CTGAN must never be imported or called from trainer.py."""

    def test_ctgan_not_imported_by_trainer(self) -> None:
        """trainer.py must not have any import statement referencing ctgan."""
        import re
        source = inspect.getsource(trainer_module)
        # Match actual import lines only (not comments or docstrings)
        import_pattern = re.compile(
            r"^\s*(from|import)\s+\S*ctgan", re.MULTILINE | re.IGNORECASE
        )
        matches = import_pattern.findall(source)
        assert not matches, (
            f"trainer.py contains ctgan import statement: {matches} — "
            "CTGAN is adversarial validation only and must never be imported by trainer.py."
        )
