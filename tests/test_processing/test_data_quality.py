"""Tests for scripts/processing/data_quality.py — DataQualityChecker.

All tests are deterministic and require no running Docker services.
Parquet files are written to pytest's tmp_path fixture for isolation.
"""

import json
import math

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts.processing.data_quality import (
    DataQualityChecker,
    _is_valid_date,
)
from src.processing.spark_pipeline import FEATURE_PA_SCHEMA, SESSION_PA_SCHEMA


# ── Helpers ───────────────────────────────────────────────────────────────────

def _write_sessions(path: str, rows: list[dict]) -> None:
    """Write session rows to Parquet using the canonical SESSION_PA_SCHEMA."""
    table = pa.Table.from_pylist(rows, schema=SESSION_PA_SCHEMA)
    pq.write_table(table, path)


def _write_features(path: str, rows: list[dict]) -> None:
    """Write feature rows to Parquet using the canonical FEATURE_PA_SCHEMA."""
    table = pa.Table.from_pylist(rows, schema=FEATURE_PA_SCHEMA)
    pq.write_table(table, path)


def _valid_session_row(**overrides) -> dict:
    """Return a fully valid session row, with optional field overrides."""
    events = [{"event_type": "login_success", "resource": "WS-001"}]
    row = {
        "session_id": "sess-001",
        "user_id": "u_aaa111",
        "session_start": 1_700_000_000_000,
        "session_end": 1_700_000_060_000,
        "session_duration_s": 60.0,
        "total_events": 1,
        "unique_event_types": 1,
        "date": "2023-11-14",
        "events_json": json.dumps(events),
    }
    row.update(overrides)
    return row


def _valid_feature_row(**overrides) -> dict:
    """Return a fully valid feature row (3 timesteps × 5 features)."""
    sequence = [
        [0.0, 0.0, 22.0, 0.1, 0.0],
        [2.0, 5.0, 22.0, 0.4, 0.1],
        [6.0, 3.0, 22.0, 0.8, 0.3],
    ]
    row = {
        "session_id": "sess-001",
        "user_id": "u_aaa111",
        "sequence": sequence,
        "seq_len": 3,
        "label": None,
    }
    row.update(overrides)
    return row


# ── _is_valid_date ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("value", [
    "2023-11-14",
    "2000-01-01",
    "2099-12-31",
    "1900-06-15",
])
def test_is_valid_date_accepts_valid_dates(value: str) -> None:
    assert _is_valid_date(value) is True


@pytest.mark.parametrize("value", [
    "",
    "not-a-date",
    "2023/11/14",
    "14-11-2023",
    "2023-1-1",        # not zero-padded
    "2023-13-01",      # month 13
    "2023-00-01",      # month 0
    "2023-01-00",      # day 0
    "2023-01-32",      # day 32
    None,
    "20231114",        # no separators
])
def test_is_valid_date_rejects_invalid_dates(value) -> None:
    assert _is_valid_date(value) is False


# ── check_sessions — happy path ───────────────────────────────────────────────

def test_check_sessions_valid_row_no_errors(tmp_path) -> None:
    path = str(tmp_path / "sessions.parquet")
    _write_sessions(path, [_valid_session_row()])
    result = DataQualityChecker().check_sessions(path)
    assert result["errors"] == []
    assert result["total"] == 1


def test_check_sessions_valid_multiple_rows(tmp_path) -> None:
    path = str(tmp_path / "sessions.parquet")
    rows = [_valid_session_row(session_id=f"sess-{i:03d}", user_id=f"u_x{i:04d}")
            for i in range(5)]
    _write_sessions(path, rows)
    result = DataQualityChecker().check_sessions(path)
    assert result["errors"] == []
    assert result["total"] == 5


# ── check_sessions — bad path ─────────────────────────────────────────────────

def test_check_sessions_nonexistent_path_returns_error(tmp_path) -> None:
    result = DataQualityChecker().check_sessions(str(tmp_path / "no_such.parquet"))
    assert len(result["errors"]) >= 1
    assert result["total"] == 0


# ── check_sessions — field errors ────────────────────────────────────────────

def test_check_sessions_missing_session_id_is_error(tmp_path) -> None:
    path = str(tmp_path / "sessions.parquet")
    _write_sessions(path, [_valid_session_row(session_id="")])
    result = DataQualityChecker().check_sessions(path)
    assert any("session_id" in e for e in result["errors"])


def test_check_sessions_missing_user_id_is_error(tmp_path) -> None:
    path = str(tmp_path / "sessions.parquet")
    _write_sessions(path, [_valid_session_row(user_id="")])
    result = DataQualityChecker().check_sessions(path)
    assert any("user_id" in e for e in result["errors"])


def test_check_sessions_start_after_end_is_error(tmp_path) -> None:
    path = str(tmp_path / "sessions.parquet")
    row = _valid_session_row(
        session_start=1_700_000_060_000,
        session_end=1_700_000_000_000,
    )
    _write_sessions(path, [row])
    result = DataQualityChecker().check_sessions(path)
    assert any("session_start" in e and "session_end" in e for e in result["errors"])


def test_check_sessions_negative_duration_is_error(tmp_path) -> None:
    path = str(tmp_path / "sessions.parquet")
    _write_sessions(path, [_valid_session_row(session_duration_s=-1.0)])
    result = DataQualityChecker().check_sessions(path)
    assert any("session_duration_s" in e for e in result["errors"])


def test_check_sessions_zero_total_events_is_error(tmp_path) -> None:
    path = str(tmp_path / "sessions.parquet")
    _write_sessions(path, [_valid_session_row(total_events=0, events_json="[]")])
    result = DataQualityChecker().check_sessions(path)
    assert any("total_events" in e for e in result["errors"])


def test_check_sessions_invalid_date_format_is_error(tmp_path) -> None:
    path = str(tmp_path / "sessions.parquet")
    _write_sessions(path, [_valid_session_row(date="14/11/2023")])
    result = DataQualityChecker().check_sessions(path)
    assert any("date" in e for e in result["errors"])


def test_check_sessions_bad_events_json_is_error(tmp_path) -> None:
    path = str(tmp_path / "sessions.parquet")
    _write_sessions(path, [_valid_session_row(events_json="not json")])
    result = DataQualityChecker().check_sessions(path)
    assert any("events_json" in e for e in result["errors"])


# ── check_sessions — warnings ─────────────────────────────────────────────────

def test_check_sessions_events_count_mismatch_is_warning(tmp_path) -> None:
    """events_json length != total_events triggers a warning, not an error."""
    path = str(tmp_path / "sessions.parquet")
    events = [{"event_type": "login_success"}, {"event_type": "file_read"}]
    row = _valid_session_row(total_events=5, events_json=json.dumps(events))
    _write_sessions(path, [row])
    result = DataQualityChecker().check_sessions(path)
    assert any("total_events" in w for w in result["warnings"])


def test_check_sessions_unknown_event_type_is_warning(tmp_path) -> None:
    path = str(tmp_path / "sessions.parquet")
    events = [{"event_type": "unknown_type"}]
    row = _valid_session_row(total_events=1, events_json=json.dumps(events))
    _write_sessions(path, [row])
    result = DataQualityChecker().check_sessions(path)
    assert any("event_type" in w or "unknown" in w for w in result["warnings"])


# ── check_features — happy path ───────────────────────────────────────────────

def test_check_features_valid_row_no_errors(tmp_path) -> None:
    path = str(tmp_path / "features.parquet")
    _write_features(path, [_valid_feature_row()])
    result = DataQualityChecker().check_features(path)
    assert result["errors"] == []
    assert result["total"] == 1


def test_check_features_valid_multiple_rows(tmp_path) -> None:
    path = str(tmp_path / "features.parquet")
    rows = [_valid_feature_row(session_id=f"s{i}", user_id=f"u_x{i:04d}")
            for i in range(4)]
    _write_features(path, rows)
    result = DataQualityChecker().check_features(path)
    assert result["errors"] == []
    assert result["total"] == 4


# ── check_features — bad path ─────────────────────────────────────────────────

def test_check_features_nonexistent_path_returns_error(tmp_path) -> None:
    result = DataQualityChecker().check_features(str(tmp_path / "no_such.parquet"))
    assert len(result["errors"]) >= 1
    assert result["total"] == 0


# ── check_features — seq_len errors ──────────────────────────────────────────

def test_check_features_seq_len_mismatch_is_error(tmp_path) -> None:
    """seq_len field doesn't match actual sequence length."""
    path = str(tmp_path / "features.parquet")
    row = _valid_feature_row(seq_len=99)  # actual sequence has 3 timesteps
    _write_features(path, [row])
    result = DataQualityChecker().check_features(path)
    assert any("seq_len" in e for e in result["errors"])


def test_check_features_zero_seq_len_is_warning(tmp_path) -> None:
    path = str(tmp_path / "features.parquet")
    row = _valid_feature_row(sequence=[], seq_len=0)
    _write_features(path, [row])
    result = DataQualityChecker().check_features(path)
    assert any("seq_len" in w for w in result["warnings"])
    assert result["errors"] == []


# ── check_features — feature dimension errors ─────────────────────────────────

def test_check_features_wrong_feature_dim_is_error(tmp_path) -> None:
    """A timestep with 4 features (not 5) is an error."""
    path = str(tmp_path / "features.parquet")
    bad_sequence = [
        [0.0, 0.0, 22.0, 0.1],   # only 4 features
        [2.0, 5.0, 22.0, 0.4],
    ]
    row = _valid_feature_row(sequence=bad_sequence, seq_len=2)
    _write_features(path, [row])
    result = DataQualityChecker().check_features(path)
    assert len(result["errors"]) >= 1


# ── check_features — NaN errors ──────────────────────────────────────────────

def test_check_features_nan_value_is_error(tmp_path) -> None:
    path = str(tmp_path / "features.parquet")
    bad_sequence = [[0.0, float("nan"), 22.0, 0.1, 0.0]]
    row = _valid_feature_row(sequence=bad_sequence, seq_len=1)
    _write_features(path, [row])
    result = DataQualityChecker().check_features(path)
    assert any("NaN" in e or "nan" in e.lower() for e in result["errors"])


# ── check_features — feature range errors ─────────────────────────────────────

def test_check_features_event_type_out_of_range_is_error(tmp_path) -> None:
    """event_type_encoded must be in [0, 7]."""
    path = str(tmp_path / "features.parquet")
    bad_sequence = [[8.0, 0.0, 22.0, 0.1, 0.0]]   # 8 is out of [0,7]
    row = _valid_feature_row(sequence=bad_sequence, seq_len=1)
    _write_features(path, [row])
    result = DataQualityChecker().check_features(path)
    assert any("event_type_encoded" in e for e in result["errors"])


def test_check_features_negative_time_delta_is_error(tmp_path) -> None:
    path = str(tmp_path / "features.parquet")
    bad_sequence = [[0.0, -1.0, 22.0, 0.1, 0.0]]   # time_delta_s = -1
    row = _valid_feature_row(sequence=bad_sequence, seq_len=1)
    _write_features(path, [row])
    result = DataQualityChecker().check_features(path)
    assert any("time_delta_s" in e for e in result["errors"])


def test_check_features_hour_out_of_range_is_error(tmp_path) -> None:
    """hour_of_day must be in [0, 23]."""
    path = str(tmp_path / "features.parquet")
    bad_sequence = [[0.0, 0.0, 24.0, 0.1, 0.0]]   # hour 24 is invalid
    row = _valid_feature_row(sequence=bad_sequence, seq_len=1)
    _write_features(path, [row])
    result = DataQualityChecker().check_features(path)
    assert any("hour_of_day" in e for e in result["errors"])


def test_check_features_sensitivity_out_of_range_is_error(tmp_path) -> None:
    """resource_sensitivity (feature index 3) must be in [0.0, 1.0]."""
    path = str(tmp_path / "features.parquet")
    bad_sequence = [[0.0, 0.0, 22.0, 1.5, 0.0]]   # sensitivity = 1.5
    row = _valid_feature_row(sequence=bad_sequence, seq_len=1)
    _write_features(path, [row])
    result = DataQualityChecker().check_features(path)
    assert any("resource_sensitivity" in e for e in result["errors"])


def test_check_features_bytes_out_of_range_is_error(tmp_path) -> None:
    """bytes_normalized (feature index 4) must be in [0.0, 1.0]."""
    path = str(tmp_path / "features.parquet")
    bad_sequence = [[0.0, 0.0, 22.0, 0.1, -0.1]]   # bytes_normalized = -0.1
    row = _valid_feature_row(sequence=bad_sequence, seq_len=1)
    _write_features(path, [row])
    result = DataQualityChecker().check_features(path)
    assert any("bytes_normalized" in e for e in result["errors"])


# ── check_features — boundary values (no errors) ──────────────────────────────

@pytest.mark.parametrize("event_type_enc", [0.0, 3.0, 7.0])
def test_check_features_valid_event_type_boundaries(
    tmp_path, event_type_enc: float
) -> None:
    path = str(tmp_path / "features.parquet")
    sequence = [[event_type_enc, 0.0, 12.0, 0.5, 0.5]]
    row = _valid_feature_row(sequence=sequence, seq_len=1)
    _write_features(path, [row])
    result = DataQualityChecker().check_features(path)
    assert result["errors"] == []


@pytest.mark.parametrize("hour", [0.0, 12.0, 23.0])
def test_check_features_valid_hour_boundaries(tmp_path, hour: float) -> None:
    path = str(tmp_path / "features.parquet")
    sequence = [[0.0, 0.0, hour, 0.5, 0.5]]
    row = _valid_feature_row(sequence=sequence, seq_len=1)
    _write_features(path, [row])
    result = DataQualityChecker().check_features(path)
    assert result["errors"] == []


@pytest.mark.parametrize("val", [0.0, 0.5, 1.0])
def test_check_features_valid_sensitivity_boundaries(tmp_path, val: float) -> None:
    path = str(tmp_path / "features.parquet")
    sequence = [[0.0, 0.0, 12.0, val, val]]
    row = _valid_feature_row(sequence=sequence, seq_len=1)
    _write_features(path, [row])
    result = DataQualityChecker().check_features(path)
    assert result["errors"] == []


# ── Multiple errors in one file ───────────────────────────────────────────────

def test_check_sessions_multiple_errors_all_reported(tmp_path) -> None:
    """All errors in a file are collected, not just the first one."""
    path = str(tmp_path / "sessions.parquet")
    rows = [
        _valid_session_row(session_id="", user_id="u_x0001"),  # missing session_id
        _valid_session_row(session_id="s2", user_id=""),       # missing user_id
        _valid_session_row(session_id="s3", date="bad-date"),   # bad date
    ]
    _write_sessions(path, rows)
    result = DataQualityChecker().check_sessions(path)
    assert len(result["errors"]) >= 3


def test_check_features_multiple_errors_all_reported(tmp_path) -> None:
    path = str(tmp_path / "features.parquet")
    bad1 = _valid_feature_row(session_id="s1", sequence=[[8.0, 0.0, 24.0, 0.1, 0.0]], seq_len=1)
    bad2 = _valid_feature_row(session_id="s2", sequence=[[0.0, -5.0, 12.0, 0.1, 0.0]], seq_len=1)
    _write_features(path, [bad1, bad2])
    result = DataQualityChecker().check_features(path)
    assert len(result["errors"]) >= 2
