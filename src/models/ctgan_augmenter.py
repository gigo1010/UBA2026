"""CTGAN augmenter — adversarial validation ONLY.

Role: Verifies that the normal training data has good distributional
coverage by checking whether a classifier can distinguish real sessions
from CTGAN-generated synthetic ones.  AUC ≈ 0.5 = good (indistinguishable).
AUC > CTGAN_VALIDATION_AUC_WARN (0.6) → log a warning.

CRITICAL (see CLAUDE.md):
    - NEVER used for training augmentation.
    - NEVER called from trainer.py.
    - NEVER feeds data into any training, scoring, or inference path.
    - Called from evaluation scripts ONLY.

Input/output format:
    Flattened feature vectors — each session flattened from [seq_len, 5]
    to [250] columns (50 timesteps × 5 features).
    Column naming: f_{timestep}_{feature_index}  e.g. f_0_0 … f_49_4.
"""

import logging
import os
from typing import Optional

import numpy as np
import pandas as pd
from ctgan import CTGAN
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict

logger = logging.getLogger(__name__)

_AUC_WARN: float = float(os.getenv("CTGAN_VALIDATION_AUC_WARN", "0.6"))
_CTGAN_EPOCHS: int = int(os.getenv("CTGAN_EPOCHS", "300"))

# Column name template: f_{timestep}_{feature_index}
_SEQ_LEN: int = int(os.getenv("LSTM_SEQUENCE_LENGTH", "50"))
_FEATURE_DIM: int = int(os.getenv("LSTM_FEATURE_DIM", "5"))
_COLUMNS: list[str] = [
    f"f_{t}_{f}" for t in range(_SEQ_LEN) for f in range(_FEATURE_DIM)
]


class CTGANAugmenter:
    """CTGAN-based adversarial validation tool.

    Fits a CTGAN model on flattened normal session feature vectors and
    provides a validate() method that measures how distinguishable the
    synthetic data is from real data (AUC ≈ 0.5 = ideal).

    Never used for data augmentation in the training pipeline.
    """

    def __init__(self) -> None:
        self._ctgan: Optional[CTGAN] = None

    def fit(self, feature_df: pd.DataFrame) -> None:
        """Fit CTGAN on normal training feature vectors.

        Args:
            feature_df: DataFrame with 250 columns named f_{t}_{f},
                each row being one flattened session ([seq_len × feature_dim]).
                Must contain ONLY normal sessions — never anomalous data.
        """
        _validate_columns(feature_df)

        self._ctgan = CTGAN(epochs=_CTGAN_EPOCHS, verbose=False)
        self._ctgan.fit(feature_df)
        logger.info(
            "CTGANAugmenter.fit() — trained on %d normal sessions (%d features)",
            len(feature_df), len(feature_df.columns),
        )

    def sample(self, n_samples: int) -> pd.DataFrame:
        """Generate synthetic session feature vectors.

        Args:
            n_samples: Number of synthetic rows to generate.

        Returns:
            DataFrame with the same 250-column schema as the training data.

        Raises:
            RuntimeError: If fit() has not been called.
        """
        if self._ctgan is None:
            raise RuntimeError("CTGANAugmenter.fit() must be called before sample().")

        synthetic = self._ctgan.sample(n_samples)
        logger.info("CTGANAugmenter.sample() — generated %d synthetic sessions", n_samples)
        return synthetic

    def validate(self, real_df: pd.DataFrame, synthetic_df: pd.DataFrame) -> float:
        """Measure distributional similarity via adversarial AUC.

        Trains a binary classifier (real=1 vs synthetic=0) using 5-fold
        cross-validation and returns the ROC-AUC score.

        AUC ≈ 0.5 → classifier cannot distinguish real from synthetic (ideal).
        AUC > CTGAN_VALIDATION_AUC_WARN → distributional gap detected (warning).

        Args:
            real_df: DataFrame of real normal session feature vectors.
            synthetic_df: DataFrame of CTGAN-generated feature vectors.

        Returns:
            ROC-AUC float in [0.0, 1.0].
        """
        _validate_columns(real_df)
        _validate_columns(synthetic_df)

        real_labels = np.ones(len(real_df), dtype=int)
        synth_labels = np.zeros(len(synthetic_df), dtype=int)

        X = pd.concat([real_df, synthetic_df], ignore_index=True)
        y = np.concatenate([real_labels, synth_labels])

        clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        y_proba = cross_val_predict(clf, X, y, cv=5, method="predict_proba")[:, 1]
        auc = float(roc_auc_score(y, y_proba))

        if auc > _AUC_WARN:
            logger.warning(
                "CTGANAugmenter.validate() — AUC=%.4f exceeds warn threshold %.2f. "
                "Distributional gap detected between real and synthetic data.",
                auc, _AUC_WARN,
            )
        else:
            logger.info(
                "CTGANAugmenter.validate() — AUC=%.4f (target ≈ 0.5, warn > %.2f). "
                "Synthetic data is representative.",
                auc, _AUC_WARN,
            )

        return auc


def _validate_columns(df: pd.DataFrame) -> None:
    """Raise ValueError if df does not have the expected 250 columns."""
    expected = set(_COLUMNS)
    actual = set(df.columns)
    if actual != expected:
        missing = expected - actual
        extra = actual - expected
        raise ValueError(
            f"DataFrame column mismatch. "
            f"Missing: {sorted(missing)[:5]}{'...' if len(missing) > 5 else ''}. "
            f"Extra: {sorted(extra)[:5]}{'...' if len(extra) > 5 else ''}."
        )
