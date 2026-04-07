"""Tests for src/processing/sessionizer.py — UserSessionizer.

All tests are deterministic and require no running Docker services.
"""

import uuid
from unittest.mock import patch

import pytest

from src.processing.sessionizer import UserSessionizer


# ── Fixtures ──────────────────────────────────────────────────────────────────

def make_event(
    user_id: str,
    ts_ms: int,
    event_type: str = "login_success",
    resource: str = "server01",
) -> dict:
    return {
        "timestamp": ts_ms,
        "user_id": user_id,
        "event_type": event_type,
        "resource": resource,
        "source_ip": "10.0.0.1",
        "metadata": {},
    }


# ── Initialization ────────────────────────────────────────────────────────────

def test_default_timeout_from_env():
    """Reads SESSION_IDLE_TIMEOUT_MINUTES from env when no arg given."""
    with patch.dict("os.environ", {"SESSION_IDLE_TIMEOUT_MINUTES": "45"}):
        s = UserSessionizer()
    assert s.timeout.seconds == 45 * 60


def test_explicit_timeout_overrides_env():
    """Explicit idle_timeout_minutes overrides env var."""
    s = UserSessionizer(idle_timeout_minutes=10)
    assert s.timeout.seconds == 10 * 60


def test_default_timeout_is_30_when_env_missing():
    """Falls back to 30 minutes when env var is absent."""
    with patch.dict("os.environ", {}, clear=True):
        s = UserSessionizer()
    assert s.timeout.seconds == 30 * 60


# ── Empty / single-event inputs ───────────────────────────────────────────────

def test_empty_events_returns_empty_list():
    sessions = UserSessionizer().create_sessions([])
    assert sessions == []


def test_single_event_produces_one_session():
    event = make_event("u_aaa111", ts_ms=1_700_000_000_000)
    sessions = UserSessionizer().create_sessions([event])
    assert len(sessions) == 1


def test_single_event_session_has_zero_duration():
    event = make_event("u_aaa111", ts_ms=1_700_000_000_000)
    session = UserSessionizer().create_sessions([event])[0]
    assert session["session_duration_s"] == 0.0


def test_single_event_session_total_events_is_one():
    event = make_event("u_aaa111", ts_ms=1_700_000_000_000)
    session = UserSessionizer().create_sessions([event])[0]
    assert session["total_events"] == 1


# ── Session ID ────────────────────────────────────────────────────────────────

def test_session_id_is_valid_uuid4():
    event = make_event("u_aaa111", ts_ms=1_700_000_000_000)
    session = UserSessionizer().create_sessions([event])[0]
    parsed = uuid.UUID(session["session_id"], version=4)
    assert str(parsed) == session["session_id"]


def test_each_session_has_unique_id():
    base = 1_700_000_000_000
    gap = 31 * 60 * 1000  # 31 minutes → new session
    events = [
        make_event("u_aaa111", base),
        make_event("u_aaa111", base + gap),
    ]
    sessions = UserSessionizer().create_sessions(events)
    ids = [s["session_id"] for s in sessions]
    assert len(set(ids)) == len(ids)


# ── Idle timeout split ────────────────────────────────────────────────────────

def test_new_session_starts_after_idle_timeout():
    """Gap > 30 minutes triggers a new session for the same user."""
    base = 1_700_000_000_000
    gap = 31 * 60 * 1000  # 31 minutes in ms
    events = [
        make_event("u_aaa111", base),
        make_event("u_aaa111", base + gap),
    ]
    sessions = UserSessionizer().create_sessions(events)
    assert len(sessions) == 2


def test_no_split_within_timeout():
    """Gap < 30 minutes keeps events in the same session."""
    base = 1_700_000_000_000
    gap = 29 * 60 * 1000  # 29 minutes
    events = [
        make_event("u_aaa111", base),
        make_event("u_aaa111", base + gap),
    ]
    sessions = UserSessionizer().create_sessions(events)
    assert len(sessions) == 1


def test_exact_timeout_boundary_does_not_split():
    """Gap exactly equal to timeout does NOT start a new session."""
    base = 1_700_000_000_000
    gap = 30 * 60 * 1000  # exactly 30 minutes
    events = [
        make_event("u_aaa111", base),
        make_event("u_aaa111", base + gap),
    ]
    sessions = UserSessionizer().create_sessions(events)
    assert len(sessions) == 1


# ── Multi-user isolation ──────────────────────────────────────────────────────

def test_different_users_get_separate_sessions():
    """Events from two users always produce at least two sessions."""
    ts = 1_700_000_000_000
    events = [
        make_event("u_aaa111", ts),
        make_event("u_bbb222", ts + 1000),
    ]
    sessions = UserSessionizer().create_sessions(events)
    assert len(sessions) == 2


def test_each_session_contains_only_its_user_events():
    """No session contains events from a different user."""
    ts = 1_700_000_000_000
    events = [
        make_event("u_aaa111", ts, event_type="login_success"),
        make_event("u_bbb222", ts + 500, event_type="file_read"),
        make_event("u_aaa111", ts + 1000, event_type="file_write"),
    ]
    sessions = UserSessionizer().create_sessions(events)
    for session in sessions:
        uid = session["user_id"]
        for event in session["events"]:
            assert event["user_id"] == uid


# ── Output schema compliance ──────────────────────────────────────────────────

def test_session_output_has_all_required_fields():
    event = make_event("u_aaa111", ts_ms=1_700_000_000_000)
    session = UserSessionizer().create_sessions([event])[0]
    required = {
        "session_id", "user_id", "session_start", "session_end",
        "session_duration_s", "total_events", "unique_event_types", "date",
        "events",
    }
    assert required.issubset(session.keys())


def test_session_start_end_are_epoch_ms_integers():
    event = make_event("u_aaa111", ts_ms=1_700_000_000_000)
    session = UserSessionizer().create_sessions([event])[0]
    assert isinstance(session["session_start"], int)
    assert isinstance(session["session_end"], int)


def test_session_start_lte_session_end():
    base = 1_700_000_000_000
    events = [
        make_event("u_aaa111", base),
        make_event("u_aaa111", base + 5000),
    ]
    session = UserSessionizer().create_sessions(events)[0]
    assert session["session_start"] <= session["session_end"]


def test_session_duration_matches_timestamps():
    base = 1_700_000_000_000
    events = [
        make_event("u_aaa111", base),
        make_event("u_aaa111", base + 60_000),   # +60 seconds
    ]
    session = UserSessionizer().create_sessions(events)[0]
    assert session["session_duration_s"] == pytest.approx(60.0)


def test_total_events_matches_event_list_length():
    base = 1_700_000_000_000
    events = [make_event("u_aaa111", base + i * 1000) for i in range(5)]
    session = UserSessionizer().create_sessions(events)[0]
    assert session["total_events"] == 5
    assert len(session["events"]) == 5


def test_unique_event_types_counts_correctly():
    base = 1_700_000_000_000
    events = [
        make_event("u_aaa111", base,          event_type="login_success"),
        make_event("u_aaa111", base + 1000,   event_type="file_read"),
        make_event("u_aaa111", base + 2000,   event_type="file_read"),   # duplicate
        make_event("u_aaa111", base + 3000,   event_type="net_upload"),
    ]
    session = UserSessionizer().create_sessions(events)[0]
    assert session["unique_event_types"] == 3


def test_date_field_format_is_yyyy_mm_dd():
    """date partition key must be YYYY-MM-DD string."""
    # 1_700_000_000_000 ms = 2023-11-14 (UTC)
    event = make_event("u_aaa111", ts_ms=1_700_000_000_000)
    session = UserSessionizer().create_sessions([event])[0]
    parts = session["date"].split("-")
    assert len(parts) == 3
    assert len(parts[0]) == 4  # year
    assert len(parts[1]) == 2  # month
    assert len(parts[2]) == 2  # day


# ── Event ordering ────────────────────────────────────────────────────────────

def test_events_within_session_are_ordered_by_timestamp():
    """Events must be stored in ascending timestamp order."""
    base = 1_700_000_000_000
    # Provide events out of order
    events = [
        make_event("u_aaa111", base + 2000),
        make_event("u_aaa111", base),
        make_event("u_aaa111", base + 1000),
    ]
    session = UserSessionizer().create_sessions(events)[0]
    timestamps = [e["timestamp"] for e in session["events"]]
    assert timestamps == sorted(timestamps)
