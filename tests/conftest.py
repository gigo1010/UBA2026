"""Shared pytest fixtures for the UBA test suite.

All fixtures here are available to every test module without import.
Fixtures that are specific to one layer live in that layer's conftest.py.
"""

import pytest


# ── Kafka event fixtures ──────────────────────────────────────────────────────

@pytest.fixture
def sample_login_event() -> dict:
    """A minimal valid login_success Kafka event."""
    return {
        "timestamp": 1_700_000_000_000,
        "user_id": "u_a3f9b2",
        "event_type": "login_success",
        "resource": "WS-001",
        "source_ip": "10.0.0.5",
        "metadata": {"pc": "WS-001", "auth_method": "password"},
    }


@pytest.fixture
def sample_file_event() -> dict:
    """A minimal valid file_read Kafka event."""
    return {
        "timestamp": 1_700_000_060_000,
        "user_id": "u_a3f9b2",
        "event_type": "file_read",
        "resource": "/shared/docs/report.docx",
        "source_ip": "10.0.0.5",
        "metadata": {"bytes": 4096, "file_type": ".docx"},
    }


@pytest.fixture
def sample_network_event() -> dict:
    """A minimal valid net_upload Kafka event."""
    return {
        "timestamp": 1_700_000_120_000,
        "user_id": "u_a3f9b2",
        "event_type": "net_upload",
        "resource": "dropbox.com",
        "source_ip": "10.0.0.5",
        "metadata": {"bytes": 50_000_000, "protocol": "FTP", "port": 21},
    }


@pytest.fixture
def all_event_types() -> list[str]:
    """All 8 valid UBA event type strings."""
    return [
        "login_success",
        "login_fail",
        "file_read",
        "file_write",
        "file_delete",
        "net_connect",
        "net_upload",
        "process_exec",
    ]
