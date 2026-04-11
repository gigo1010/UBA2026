"""Tests for src/models/data_loader.py — TEST 4.1

Covers:
- _pad_or_truncate: padding, truncation, dtype, padding value
- SessionDataset: __len__, __getitem__
- load_parquet_sessions: tensor shapes, empty-sequence skipping
- build_dataloaders: 80/20 split ratio, raises on empty dataset,
  batch size, reproducibility with fixed seed

No running Docker services required — Parquet I/O is mocked.
"""

from unittest.mock import MagicMock, patch

import pytest
import torch
from torch.utils.data import DataLoader

from src.models.data_loader import (
    SessionDataset,
    _pad_or_truncate,
    build_dataloaders,
    load_parquet_sessions,
)

_SEQ_LEN = 6
_FEATURE_DIM = 3


# ── Helpers ───────────────────────────────────────────────────────────────────

def _mock_table(rows: list[dict]) -> MagicMock:
    """Return a mock pyarrow Table whose to_pylist() returns rows."""
    table = MagicMock()
    table.to_pylist.return_value = rows
    return table


def _make_sequence(length: int, feature_dim: int = _FEATURE_DIM) -> list[list[float]]:
    return [[float(i)] * feature_dim for i in range(length)]


# ── _pad_or_truncate ──────────────────────────────────────────────────────────

class TestPadOrTruncate:
    """Tests for _pad_or_truncate()."""

    def test_short_sequence_padded_to_seq_len(self) -> None:
        result = _pad_or_truncate([[1.0, 2.0, 3.0]], seq_len=_SEQ_LEN, feature_dim=_FEATURE_DIM, padding_value=0.0)
        assert result.shape == (_SEQ_LEN, _FEATURE_DIM)

    def test_long_sequence_truncated_to_seq_len(self) -> None:
        seq = _make_sequence(20)
        result = _pad_or_truncate(seq, seq_len=_SEQ_LEN, feature_dim=_FEATURE_DIM, padding_value=0.0)
        assert result.shape == (_SEQ_LEN, _FEATURE_DIM)

    def test_long_sequence_keeps_first_events(self) -> None:
        """Truncation must drop events from the END, keeping the first seq_len."""
        seq = _make_sequence(20)
        result = _pad_or_truncate(seq, seq_len=_SEQ_LEN, feature_dim=_FEATURE_DIM, padding_value=0.0)
        assert result[0, 0].item() == pytest.approx(0.0)
        assert result[_SEQ_LEN - 1, 0].item() == pytest.approx(float(_SEQ_LEN - 1))

    def test_exact_length_sequence_unchanged(self) -> None:
        seq = _make_sequence(_SEQ_LEN)
        result = _pad_or_truncate(seq, seq_len=_SEQ_LEN, feature_dim=_FEATURE_DIM, padding_value=0.0)
        assert result.shape == (_SEQ_LEN, _FEATURE_DIM)

    def test_padding_value_fills_empty_positions(self) -> None:
        seq = [[1.0, 1.0, 1.0]]  # 1 real event, rest padded
        result = _pad_or_truncate(seq, seq_len=_SEQ_LEN, feature_dim=_FEATURE_DIM, padding_value=-9.0)
        assert result[1:].eq(-9.0).all()

    def test_output_dtype_is_float32(self) -> None:
        seq = [[1.0, 2.0, 3.0]]
        result = _pad_or_truncate(seq, seq_len=_SEQ_LEN, feature_dim=_FEATURE_DIM, padding_value=0.0)
        assert result.dtype == torch.float32

    def test_empty_sequence_returns_all_padding(self) -> None:
        result = _pad_or_truncate([], seq_len=_SEQ_LEN, feature_dim=_FEATURE_DIM, padding_value=0.0)
        assert result.shape == (_SEQ_LEN, _FEATURE_DIM)
        assert result.eq(0.0).all()


# ── SessionDataset ────────────────────────────────────────────────────────────

class TestSessionDataset:
    """Tests for SessionDataset."""

    def _make_dataset(self, n: int) -> SessionDataset:
        tensors = [torch.zeros(_SEQ_LEN, _FEATURE_DIM) for _ in range(n)]
        return SessionDataset(tensors)

    def test_len_matches_input(self) -> None:
        ds = self._make_dataset(7)
        assert len(ds) == 7

    def test_getitem_returns_correct_tensor(self) -> None:
        t = torch.ones(_SEQ_LEN, _FEATURE_DIM) * 42.0
        ds = SessionDataset([t])
        assert ds[0].equal(t)

    def test_empty_dataset_has_zero_len(self) -> None:
        ds = SessionDataset([])
        assert len(ds) == 0


# ── load_parquet_sessions ─────────────────────────────────────────────────────

class TestLoadParquetSessions:
    """Tests for load_parquet_sessions()."""

    def test_returns_list_of_tensors(self) -> None:
        rows = [{"sequence": _make_sequence(4)} for _ in range(5)]
        with patch("src.models.data_loader.pq.read_table", return_value=_mock_table(rows)):
            result = load_parquet_sessions("/fake/path", seq_len=_SEQ_LEN, feature_dim=_FEATURE_DIM)
        assert len(result) == 5
        assert all(isinstance(t, torch.Tensor) for t in result)

    def test_tensor_shape_is_seq_len_by_feature_dim(self) -> None:
        rows = [{"sequence": _make_sequence(3)}]
        with patch("src.models.data_loader.pq.read_table", return_value=_mock_table(rows)):
            result = load_parquet_sessions("/fake/path", seq_len=_SEQ_LEN, feature_dim=_FEATURE_DIM)
        assert result[0].shape == (_SEQ_LEN, _FEATURE_DIM)

    def test_skips_rows_with_empty_sequence(self) -> None:
        rows = [
            {"sequence": _make_sequence(3)},
            {"sequence": []},
            {"sequence": None},
            {"sequence": _make_sequence(3)},
        ]
        with patch("src.models.data_loader.pq.read_table", return_value=_mock_table(rows)):
            result = load_parquet_sessions("/fake/path", seq_len=_SEQ_LEN, feature_dim=_FEATURE_DIM)
        assert len(result) == 2

    def test_all_empty_sequences_returns_empty_list(self) -> None:
        rows = [{"sequence": []}, {"sequence": None}]
        with patch("src.models.data_loader.pq.read_table", return_value=_mock_table(rows)):
            result = load_parquet_sessions("/fake/path", seq_len=_SEQ_LEN, feature_dim=_FEATURE_DIM)
        assert result == []


# ── build_dataloaders ─────────────────────────────────────────────────────────

class TestBuildDataloaders:
    """Tests for build_dataloaders()."""

    def _patched_loaders(
        self,
        n_sessions: int = 20,
        seq_len: int = _SEQ_LEN,
        feature_dim: int = _FEATURE_DIM,
        val_split: float = 0.8,
        batch_size: int = 4,
        seed: int = 42,
    ) -> tuple[DataLoader, DataLoader]:
        rows = [{"sequence": _make_sequence(seq_len, feature_dim)} for _ in range(n_sessions)]
        with patch("src.models.data_loader.pq.read_table", return_value=_mock_table(rows)):
            return build_dataloaders(
                parquet_path="/fake/path",
                batch_size=batch_size,
                val_split=val_split,
                seq_len=seq_len,
                feature_dim=feature_dim,
                seed=seed,
            )

    def test_returns_two_dataloaders(self) -> None:
        train_dl, val_dl = self._patched_loaders()
        assert isinstance(train_dl, DataLoader)
        assert isinstance(val_dl, DataLoader)

    def test_train_val_split_80_20(self) -> None:
        n = 100
        train_dl, val_dl = self._patched_loaders(n_sessions=n, val_split=0.8)
        assert len(train_dl.dataset) == 80
        assert len(val_dl.dataset) == 20

    def test_raises_on_empty_dataset(self) -> None:
        rows: list = []
        with patch("src.models.data_loader.pq.read_table", return_value=_mock_table(rows)):
            with pytest.raises(ValueError, match="No usable sessions"):
                build_dataloaders(parquet_path="/fake/path")

    def test_batch_size_respected(self) -> None:
        train_dl, _ = self._patched_loaders(n_sessions=20, batch_size=5)
        batch = next(iter(train_dl))
        assert batch.shape[0] <= 5

    def test_split_is_reproducible_with_same_seed(self) -> None:
        rows = [{"sequence": _make_sequence(_SEQ_LEN)} for _ in range(20)]
        with patch("src.models.data_loader.pq.read_table", return_value=_mock_table(rows)):
            train_a, _ = build_dataloaders(
                parquet_path="/fake", batch_size=20, val_split=0.8, seq_len=_SEQ_LEN,
                feature_dim=_FEATURE_DIM, seed=7,
            )
        with patch("src.models.data_loader.pq.read_table", return_value=_mock_table(rows)):
            train_b, _ = build_dataloaders(
                parquet_path="/fake", batch_size=20, val_split=0.8, seq_len=_SEQ_LEN,
                feature_dim=_FEATURE_DIM, seed=7,
            )
        batch_a = next(iter(train_a))
        batch_b = next(iter(train_b))
        assert batch_a.equal(batch_b)

    def test_different_seeds_produce_different_splits(self) -> None:
        # Each session has a unique value so different splits yield different batches
        rows = [{"sequence": [[float(i)] * _FEATURE_DIM for _ in range(_SEQ_LEN)]} for i in range(100)]
        with patch("src.models.data_loader.pq.read_table", return_value=_mock_table(rows)):
            train_a, _ = build_dataloaders(
                parquet_path="/fake", batch_size=100, val_split=0.8,
                seq_len=_SEQ_LEN, feature_dim=_FEATURE_DIM, seed=1,
            )
        with patch("src.models.data_loader.pq.read_table", return_value=_mock_table(rows)):
            train_b, _ = build_dataloaders(
                parquet_path="/fake", batch_size=100, val_split=0.8,
                seq_len=_SEQ_LEN, feature_dim=_FEATURE_DIM, seed=2,
            )
        batch_a = next(iter(train_a))
        batch_b = next(iter(train_b))
        assert not batch_a.equal(batch_b)
