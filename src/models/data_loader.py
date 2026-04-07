"""Data loader for LSTM-Autoencoder training.

Reads feature-vector Parquet files produced by features.py, pads or
truncates each session sequence to a fixed length, and returns PyTorch
DataLoaders for training and validation.

Training data: normal sessions ONLY (data/raw/normal/).
Split: 80% train / 20% validation (both normal-only).
Padding value: 0.0 (zero-pad shorter sequences).
Truncation: drop events from the END for sequences longer than seq_len.
"""

import logging
import os
from typing import Optional

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader, Dataset, random_split

logger = logging.getLogger(__name__)

# ── Environment-driven parameters ─────────────────────────────────────────────
_SEQ_LEN: int = int(os.getenv("LSTM_SEQUENCE_LENGTH", "50"))
_FEATURE_DIM: int = int(os.getenv("LSTM_FEATURE_DIM", "5"))
_PADDING_VALUE: float = float(os.getenv("TRAIN_PADDING_VALUE", "0.0"))
_VAL_SPLIT: float = float(os.getenv("TRAIN_VAL_SPLIT", "0.8"))
_BATCH_SIZE: int = int(os.getenv("TRAIN_BATCH_SIZE", "64"))
_DATA_RAW_NORMAL: str = os.getenv("DATA_RAW_NORMAL_PATH", "/app/data/raw/normal")


class SessionDataset(Dataset):
    """PyTorch Dataset over padded session feature tensors.

    Args:
        tensors: List of float32 tensors each of shape [seq_len, feature_dim].
    """

    def __init__(self, tensors: list[torch.Tensor]) -> None:
        self._tensors = tensors

    def __len__(self) -> int:
        return len(self._tensors)

    def __getitem__(self, idx: int) -> torch.Tensor:
        return self._tensors[idx]


def _pad_or_truncate(
    sequence: list[list[float]],
    seq_len: int,
    feature_dim: int,
    padding_value: float,
) -> torch.Tensor:
    """Pad or truncate a variable-length sequence to a fixed length.

    Shorter sequences are zero-padded at the END.
    Longer sequences are truncated from the END (keep first seq_len events).

    Args:
        sequence: Raw sequence as list of timestep feature lists.
        seq_len: Target fixed length.
        feature_dim: Expected number of features per timestep.
        padding_value: Fill value for padding.

    Returns:
        Float32 tensor of shape [seq_len, feature_dim].
    """
    tensor = torch.full((seq_len, feature_dim), padding_value, dtype=torch.float32)
    actual_len = min(len(sequence), seq_len)
    if actual_len > 0:
        src = torch.tensor(sequence[:actual_len], dtype=torch.float32)
        tensor[:actual_len] = src
    return tensor


def load_parquet_sessions(
    parquet_path: str,
    seq_len: int = _SEQ_LEN,
    feature_dim: int = _FEATURE_DIM,
    padding_value: float = _PADDING_VALUE,
) -> list[torch.Tensor]:
    """Read all Parquet files under parquet_path and return padded tensors.

    Handles both flat Parquet files (*.parquet) and Hive-partitioned
    directories (date=.../user_id=.../*.parquet).

    Args:
        parquet_path: Root directory containing feature Parquet files.
        seq_len: Target sequence length.
        feature_dim: Expected feature dimension.
        padding_value: Value used for padding.

    Returns:
        List of float32 tensors of shape [seq_len, feature_dim].
    """
    dataset = pq.read_table(parquet_path)
    rows = dataset.to_pylist()
    logger.info("Loaded %d rows from %s", len(rows), parquet_path)

    tensors: list[torch.Tensor] = []
    skipped = 0
    for row in rows:
        sequence = row.get("sequence") or []
        if not sequence:
            skipped += 1
            continue
        t = _pad_or_truncate(sequence, seq_len, feature_dim, padding_value)
        tensors.append(t)

    if skipped:
        logger.warning("Skipped %d rows with empty sequences", skipped)

    logger.info("Produced %d tensors of shape [%d, %d]", len(tensors), seq_len, feature_dim)
    return tensors


def build_dataloaders(
    parquet_path: Optional[str] = None,
    batch_size: int = _BATCH_SIZE,
    val_split: float = _VAL_SPLIT,
    seq_len: int = _SEQ_LEN,
    feature_dim: int = _FEATURE_DIM,
    padding_value: float = _PADDING_VALUE,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader]:
    """Build train and validation DataLoaders from normal-session Parquet.

    Training data is NORMAL sessions only.  Both train and val splits come
    from the same normal-session directory — anomalous data is never used here.

    Args:
        parquet_path: Root path to feature Parquet directory. Defaults to
            DATA_RAW_NORMAL_PATH env var (/app/data/raw/normal).
        batch_size: Mini-batch size.
        val_split: Fraction of data used for training (remainder = validation).
        seq_len: Fixed sequence length after padding/truncation.
        feature_dim: Feature dimension per timestep.
        padding_value: Padding fill value.
        seed: Random seed for reproducible train/val split.

    Returns:
        Tuple of (train_loader, val_loader).

    Raises:
        ValueError: If the Parquet path contains no usable sequences.
    """
    path = parquet_path or _DATA_RAW_NORMAL
    tensors = load_parquet_sessions(path, seq_len, feature_dim, padding_value)

    if not tensors:
        raise ValueError(
            f"No usable sessions found in {path}. "
            "Run log_generator.py to populate data/raw/normal/ first."
        )

    dataset = SessionDataset(tensors)
    n_total = len(dataset)
    n_train = int(n_total * val_split)
    n_val = n_total - n_train

    generator = torch.Generator().manual_seed(seed)
    train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=generator)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    logger.info(
        "DataLoaders ready — total=%d train=%d val=%d batch_size=%d",
        n_total, n_train, n_val, batch_size,
    )
    return train_loader, val_loader
