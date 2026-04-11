"""Tests for src/processing/features.py — FeatureEngineer.

All tests are deterministic and require no running Docker services.
"""

import math

import pytest

from src.processing.features import (
    EVENT_TYPE_ENCODING,
    FeatureEngineer,
    _MAX_BYTES,
)

FEATURE_DIM = 5  # fixed by architecture


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_session(
    events: list[dict],
    session_id: str = "sess-001",
    user_id: str = "u_aaa111",
) -> dict:
    return {
        "session_id": session_id,
        "user_id": user_id,
        "events": events,
    }


def make_event(
    ts_ms: int,
    event_type: str = "login_success",
    resource: str = "server01",
    source_ip: str = "10.0.0.1",
    bytes_: int = 0,
) -> dict:
    return {
        "timestamp": ts_ms,
        "user_id": "u_aaa111",
        "event_type": event_type,
        "resource": resource,
        "source_ip": source_ip,
        "metadata": {"bytes": bytes_},
    }


# ── Event type encoding ───────────────────────────────────────────────────────

def test_all_eight_event_types_have_encodings():
    expected = {
        "login_success", "login_fail", "file_read", "file_write",
        "file_delete", "net_connect", "net_upload", "process_exec",
    }
    assert set(EVENT_TYPE_ENCODING.keys()) == expected


def test_event_type_encodings_are_unique():
    values = list(EVENT_TYPE_ENCODING.values())
    assert len(values) == len(set(values))


def test_event_type_encodings_range_0_to_7():
    values = sorted(EVENT_TYPE_ENCODING.values())
    assert values == list(range(8))


def test_event_type_encoded_in_feature_vector():
    fe = FeatureEngineer()
    for et, expected_code in EVENT_TYPE_ENCODING.items():
        session = make_session([make_event(ts_ms=1_700_000_000_000, event_type=et)])
        record = fe.extract_features([session])[0]
        assert record["sequence"][0][0] == float(expected_code), (
            f"event_type={et} expected code {expected_code}"
        )


# ── time_delta_s ──────────────────────────────────────────────────────────────

def test_first_event_time_delta_is_zero():
    fe = FeatureEngineer()
    session = make_session([make_event(ts_ms=1_700_000_000_000)])
    record = fe.extract_features([session])[0]
    assert record["sequence"][0][1] == 0.0


def test_time_delta_correct_for_subsequent_events():
    base = 1_700_000_000_000
    fe = FeatureEngineer()
    session = make_session([
        make_event(base),
        make_event(base + 5_000),    # +5 seconds
        make_event(base + 8_000),    # +3 seconds
    ])
    seq = fe.extract_features([session])[0]["sequence"]
    assert seq[0][1] == pytest.approx(0.0)
    assert seq[1][1] == pytest.approx(5.0)
    assert seq[2][1] == pytest.approx(3.0)


def test_time_delta_is_never_negative():
    base = 1_700_000_000_000
    fe = FeatureEngineer()
    # Timestamps not strictly increasing (edge case)
    session = make_session([
        make_event(base + 1000),
        make_event(base),            # earlier timestamp
    ])
    seq = fe.extract_features([session])[0]["sequence"]
    for step in seq:
        assert step[1] >= 0.0


# ── hour_of_day ───────────────────────────────────────────────────────────────

def test_hour_of_day_is_in_range_0_to_23():
    fe = FeatureEngineer()
    # Cover several hours by stepping through a day
    base = 1_700_000_000_000
    for hour_offset in range(0, 24, 4):
        ts = base + hour_offset * 3_600_000
        session = make_session([make_event(ts)])
        seq = fe.extract_features([session])[0]["sequence"]
        assert 0.0 <= seq[0][2] <= 23.0


def test_hour_of_day_correct_value():
    """1_700_000_000_000 ms = 2023-11-14T22:13:20Z → hour 22."""
    fe = FeatureEngineer()
    session = make_session([make_event(ts_ms=1_700_000_000_000)])
    hour = fe.extract_features([session])[0]["sequence"][0][2]
    assert hour == pytest.approx(22.0)


# ── resource_sensitivity ──────────────────────────────────────────────────────

def test_resource_sensitivity_in_range_0_to_1():
    fe = FeatureEngineer()
    base = 1_700_000_000_000
    for et in EVENT_TYPE_ENCODING:
        session = make_session([make_event(base, event_type=et)])
        val = fe.extract_features([session])[0]["sequence"][0][3]
        assert 0.0 <= val <= 1.0, f"Out of range for event_type={et}: {val}"


def test_file_delete_has_higher_sensitivity_than_login_success():
    fe = FeatureEngineer()
    base = 1_700_000_000_000

    s_delete = make_session([make_event(base, event_type="file_delete")])
    s_login = make_session([make_event(base, event_type="login_success")])

    sens_delete = fe.extract_features([s_delete])[0]["sequence"][0][3]
    sens_login = fe.extract_features([s_login])[0]["sequence"][0][3]
    assert sens_delete > sens_login


def test_high_sensitivity_keyword_increases_score():
    """Resource containing 'password' should score higher than a plain resource."""
    fe = FeatureEngineer()
    base = 1_700_000_000_000

    normal = make_session([make_event(base, event_type="file_read", resource="reports/q1.pdf")])
    sensitive = make_session([make_event(base, event_type="file_read", resource="/etc/password")])

    score_normal = fe.extract_features([normal])[0]["sequence"][0][3]
    score_sensitive = fe.extract_features([sensitive])[0]["sequence"][0][3]
    assert score_sensitive > score_normal


# ── bytes_normalized ──────────────────────────────────────────────────────────

def test_zero_bytes_normalized_to_zero():
    fe = FeatureEngineer()
    session = make_session([make_event(ts_ms=1_700_000_000_000, bytes_=0)])
    val = fe.extract_features([session])[0]["sequence"][0][4]
    assert val == 0.0


def test_max_bytes_normalized_to_one():
    fe = FeatureEngineer()
    session = make_session([make_event(ts_ms=1_700_000_000_000, bytes_=int(_MAX_BYTES))])
    val = fe.extract_features([session])[0]["sequence"][0][4]
    assert val == pytest.approx(1.0)


def test_bytes_above_max_clipped_to_one():
    fe = FeatureEngineer()
    session = make_session([make_event(ts_ms=1_700_000_000_000, bytes_=int(_MAX_BYTES) * 10)])
    val = fe.extract_features([session])[0]["sequence"][0][4]
    assert val == pytest.approx(1.0)


def test_bytes_normalized_in_range_0_to_1():
    fe = FeatureEngineer()
    for raw in [0, 1024, 1_000_000, 50_000_000, 100_000_000, 200_000_000]:
        session = make_session([make_event(ts_ms=1_700_000_000_000, bytes_=raw)])
        val = fe.extract_features([session])[0]["sequence"][0][4]
        assert 0.0 <= val <= 1.0, f"Out of range for bytes={raw}: {val}"


def test_bytes_non_numeric_treated_as_zero():
    fe = FeatureEngineer()
    event = make_event(ts_ms=1_700_000_000_000)
    event["metadata"]["bytes"] = "not_a_number"
    session = make_session([event])
    val = fe.extract_features([session])[0]["sequence"][0][4]
    assert val == 0.0


# ── Output schema ─────────────────────────────────────────────────────────────

def test_output_has_all_required_fields():
    fe = FeatureEngineer()
    session = make_session([make_event(ts_ms=1_700_000_000_000)])
    record = fe.extract_features([session])[0]
    assert {"session_id", "user_id", "sequence", "seq_len", "label"}.issubset(
        record.keys()
    )


def test_label_is_none():
    """label must always be None during training/inference."""
    fe = FeatureEngineer()
    session = make_session([make_event(ts_ms=1_700_000_000_000)])
    assert fe.extract_features([session])[0]["label"] is None


def test_seq_len_matches_actual_sequence_length():
    base = 1_700_000_000_000
    fe = FeatureEngineer()
    session = make_session([make_event(base + i * 1000) for i in range(7)])
    record = fe.extract_features([session])[0]
    assert record["seq_len"] == 7
    assert len(record["sequence"]) == 7


def test_each_timestep_has_five_features():
    base = 1_700_000_000_000
    fe = FeatureEngineer()
    session = make_session([make_event(base + i * 1000) for i in range(4)])
    record = fe.extract_features([session])[0]
    for t, step in enumerate(record["sequence"]):
        assert len(step) == FEATURE_DIM, f"Timestep {t} has {len(step)} features, expected {FEATURE_DIM}"


def test_no_nan_in_feature_vectors():
    base = 1_700_000_000_000
    fe = FeatureEngineer()
    session = make_session([
        make_event(base + i * 3600_000, event_type=et, bytes_=i * 1024)
        for i, et in enumerate(EVENT_TYPE_ENCODING)
    ])
    record = fe.extract_features([session])[0]
    for t, step in enumerate(record["sequence"]):
        for f_idx, val in enumerate(step):
            assert not math.isnan(val), f"NaN at timestep {t} feature {f_idx}"


# ── Edge cases ────────────────────────────────────────────────────────────────

def test_empty_session_events_returns_no_record():
    fe = FeatureEngineer()
    session = make_session([])
    result = fe.extract_features([session])
    assert result == []


def test_multiple_sessions_extracted_independently():
    base = 1_700_000_000_000
    fe = FeatureEngineer()
    sessions = [
        make_session([make_event(base + i * 1000) for i in range(3)], session_id=f"s{n}")
        for n in range(5)
    ]
    records = fe.extract_features(sessions)
    assert len(records) == 5
    ids = [r["session_id"] for r in records]
    assert ids == [f"s{n}" for n in range(5)]


def test_encoding_consistent_across_calls():
    """Same input must always produce the same output (deterministic)."""
    fe = FeatureEngineer()
    session = make_session([make_event(ts_ms=1_700_000_000_000, event_type="net_upload")])
    r1 = fe.extract_features([session])[0]["sequence"]
    r2 = fe.extract_features([session])[0]["sequence"]
    assert r1 == r2
