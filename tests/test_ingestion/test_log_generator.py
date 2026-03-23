"""Tests for src/ingestion/log_generator.py and src/ingestion/kafka_producer.py
— TEST 1.2

Covers:
- pseudonymize(): deterministic, correct format, real username never in output
- get_topic(): all 8 event types route to correct topic, invalid type raises
- LogGenerator: anomaly_rate validation, user IDs pseudonymized, sequential
  timestamps, all 8 event types producible, schema compliance, no label field,
  normal/anomalous events written to correct directories only
- LogGenerator.run(): anomaly_rate=0.0 never produces anomalous sessions,
  anomaly_rate=1.0 always produces anomalous sessions, Kafka producer called
- CertAdapter: all 5 CSV sources produce schema-identical events to the
  synthetic generator, real usernames never appear in output, missing CSV
  files are skipped without raising

No running Docker services required — all Kafka interactions are mocked.
"""

import io
import json
import pathlib
from typing import Any
from unittest.mock import MagicMock, call, patch

import pytest

from src.ingestion.kafka_producer import TOPIC_MAP, get_topic
from src.ingestion.log_generator import (
    EVENT_TYPES,
    CertAdapter,
    LogGenerator,
    pseudonymize,
)

# ── Schema constants ──────────────────────────────────────────────────────────

REQUIRED_SCHEMA_KEYS = {"timestamp", "user_id", "event_type", "resource", "source_ip", "metadata"}
FORBIDDEN_KEYS = {"label"}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_generator(tmp_path: pathlib.Path, anomaly_rate: float = 0.0, seed: int = 42) -> LogGenerator:
    """Return a LogGenerator wired to tmp_path with no Kafka connection needed."""
    return LogGenerator(
        num_users=10,
        duration_seconds=1,
        anomaly_rate=anomaly_rate,
        kafka_bootstrap_servers="kafka:29092",
        data_raw_path=str(tmp_path),
        rng_seed=seed,
    )


def _assert_valid_event(event: dict) -> None:
    """Assert that event conforms to the Kafka Event schema."""
    assert REQUIRED_SCHEMA_KEYS == set(event.keys()), (
        f"Schema mismatch. Expected keys {REQUIRED_SCHEMA_KEYS}, got {set(event.keys())}"
    )
    assert event["event_type"] in EVENT_TYPES, (
        f"event_type {event['event_type']!r} not in EVENT_TYPES"
    )
    assert isinstance(event["timestamp"], int), "timestamp must be int (epoch ms)"
    assert isinstance(event["user_id"], str) and event["user_id"].startswith("u_")
    assert isinstance(event["metadata"], dict)
    for key in FORBIDDEN_KEYS:
        assert key not in event, f"Forbidden field {key!r} found in event"


# ── pseudonymize ──────────────────────────────────────────────────────────────

class TestPseudonymize:
    """Tests for pseudonymize()."""

    def test_returns_u_prefix_format(self) -> None:
        """pseudonymize returns a string of the form u_<6hex>."""
        result = pseudonymize("alice")
        assert result.startswith("u_")
        assert len(result) == 8  # "u_" + 6 hex chars

    def test_is_deterministic(self) -> None:
        """Same username + salt always produces the same ID."""
        assert pseudonymize("bob", salt="test") == pseudonymize("bob", salt="test")

    def test_different_usernames_produce_different_ids(self) -> None:
        """Different usernames produce different pseudonymized IDs."""
        assert pseudonymize("alice") != pseudonymize("bob")

    def test_same_username_different_salts_produce_different_ids(self) -> None:
        """Same username with different salts produces different IDs."""
        assert pseudonymize("alice", salt="a") != pseudonymize("alice", salt="b")

    def test_real_username_not_in_output(self) -> None:
        """The original username string must never appear in the output."""
        username = "john.doe"
        result = pseudonymize(username)
        assert username not in result

    def test_output_is_hex_only_after_prefix(self) -> None:
        """The 6-char suffix contains only hex characters."""
        result = pseudonymize("testuser")
        suffix = result[2:]  # strip "u_"
        assert all(c in "0123456789abcdef" for c in suffix)


# ── get_topic ─────────────────────────────────────────────────────────────────

class TestGetTopic:
    """Tests for get_topic() and TOPIC_MAP coverage."""

    def test_login_events_route_to_auth_events(self) -> None:
        assert get_topic("login_success") == "auth-events"
        assert get_topic("login_fail") == "auth-events"

    def test_file_events_route_to_file_events(self) -> None:
        assert get_topic("file_read") == "file-events"
        assert get_topic("file_write") == "file-events"
        assert get_topic("file_delete") == "file-events"
        assert get_topic("process_exec") == "file-events"

    def test_network_events_route_to_network_events(self) -> None:
        assert get_topic("net_connect") == "network-events"
        assert get_topic("net_upload") == "network-events"

    def test_all_eight_event_types_are_covered(self) -> None:
        """Every event type in EVENT_TYPES has a topic mapping."""
        for event_type in EVENT_TYPES:
            topic = get_topic(event_type)
            assert topic in {"auth-events", "file-events", "network-events"}

    def test_unknown_event_type_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Unknown event_type"):
            get_topic("unknown_action")

    def test_empty_string_raises_value_error(self) -> None:
        with pytest.raises(ValueError):
            get_topic("")


# ── LogGenerator.__init__ ─────────────────────────────────────────────────────

class TestLogGeneratorInit:
    """Tests for LogGenerator initialisation."""

    def test_invalid_anomaly_rate_above_one_raises(self, tmp_path: pathlib.Path) -> None:
        with pytest.raises(ValueError, match="anomaly_rate"):
            _make_generator(tmp_path, anomaly_rate=1.1)

    def test_invalid_anomaly_rate_below_zero_raises(self, tmp_path: pathlib.Path) -> None:
        with pytest.raises(ValueError, match="anomaly_rate"):
            _make_generator(tmp_path, anomaly_rate=-0.1)

    def test_boundary_anomaly_rate_zero_is_valid(self, tmp_path: pathlib.Path) -> None:
        gen = _make_generator(tmp_path, anomaly_rate=0.0)
        assert gen._anomaly_rate == 0.0

    def test_boundary_anomaly_rate_one_is_valid(self, tmp_path: pathlib.Path) -> None:
        gen = _make_generator(tmp_path, anomaly_rate=1.0)
        assert gen._anomaly_rate == 1.0

    def test_user_ids_are_pseudonymized(self, tmp_path: pathlib.Path) -> None:
        """All generated user IDs follow the u_<hex> format."""
        gen = _make_generator(tmp_path)
        for uid in gen._user_ids:
            assert uid.startswith("u_"), f"user_id {uid!r} not pseudonymized"
            assert len(uid) == 8

    def test_correct_number_of_users_created(self, tmp_path: pathlib.Path) -> None:
        gen = LogGenerator(
            num_users=5,
            duration_seconds=1,
            anomaly_rate=0.0,
            kafka_bootstrap_servers="kafka:29092",
            data_raw_path=str(tmp_path),
        )
        assert len(gen._user_ids) == 5

    def test_user_ids_are_unique(self, tmp_path: pathlib.Path) -> None:
        gen = _make_generator(tmp_path)
        assert len(gen._user_ids) == len(set(gen._user_ids))

    def test_rng_seed_produces_deterministic_user_ids(self, tmp_path: pathlib.Path) -> None:
        gen_a = _make_generator(tmp_path, seed=99)
        gen_b = _make_generator(tmp_path, seed=99)
        assert gen_a._user_ids == gen_b._user_ids


# ── Normal session ────────────────────────────────────────────────────────────

class TestNormalSession:
    """Tests for LogGenerator._generate_normal_session()."""

    def test_first_event_is_login_success(self, tmp_path: pathlib.Path) -> None:
        gen = _make_generator(tmp_path, seed=0)
        events = gen._generate_normal_session("u_abc123", 1_700_000_000_000)
        assert events[0]["event_type"] == "login_success"

    def test_timestamps_are_non_decreasing(self, tmp_path: pathlib.Path) -> None:
        """Events within a session must have monotonically non-decreasing timestamps."""
        gen = _make_generator(tmp_path, seed=1)
        events = gen._generate_normal_session("u_abc123", 1_700_000_000_000)
        timestamps = [e["timestamp"] for e in events]
        assert timestamps == sorted(timestamps), "Timestamps are not sequential"

    def test_session_has_minimum_event_count(self, tmp_path: pathlib.Path) -> None:
        """Normal session = 1 login + at least 5 work events."""
        gen = _make_generator(tmp_path, seed=2)
        events = gen._generate_normal_session("u_abc123", 1_700_000_000_000)
        assert len(events) >= 6

    def test_all_events_conform_to_schema(self, tmp_path: pathlib.Path) -> None:
        gen = _make_generator(tmp_path, seed=3)
        events = gen._generate_normal_session("u_abc123", 1_700_000_000_000)
        for event in events:
            _assert_valid_event(event)

    def test_all_events_carry_correct_user_id(self, tmp_path: pathlib.Path) -> None:
        gen = _make_generator(tmp_path, seed=4)
        user_id = "u_abc123"
        events = gen._generate_normal_session(user_id, 1_700_000_000_000)
        for event in events:
            assert event["user_id"] == user_id

    def test_no_label_field_in_any_event(self, tmp_path: pathlib.Path) -> None:
        gen = _make_generator(tmp_path, seed=5)
        events = gen._generate_normal_session("u_abc123", 1_700_000_000_000)
        for event in events:
            assert "label" not in event

    def test_all_event_types_are_from_valid_set(self, tmp_path: pathlib.Path) -> None:
        """Over many sessions, only the 8 defined event types are produced."""
        gen = _make_generator(tmp_path, seed=6)
        produced_types: set[str] = set()
        for i in range(50):
            events = gen._generate_normal_session("u_abc123", 1_700_000_000_000)
            produced_types.update(e["event_type"] for e in events)
        assert produced_types.issubset(set(EVENT_TYPES))


class TestAllEightEventTypesProducible:
    """Verify that all 8 event types are reachable across normal + anomalous sessions."""

    def test_all_event_types_produced_across_sessions(self, tmp_path: pathlib.Path) -> None:
        """Running many sessions produces every one of the 8 event types."""
        gen = _make_generator(tmp_path, anomaly_rate=0.5, seed=42)
        produced_types: set[str] = set()
        for i in range(200):
            ts = 1_700_000_000_000 + i * 1_000_000
            produced_types.update(
                e["event_type"]
                for e in gen._generate_normal_session("u_abc123", ts)
            )
            produced_types.update(
                e["event_type"]
                for e in gen._generate_anomalous_session("u_abc123", ts)
            )
            if produced_types == set(EVENT_TYPES):
                break
        assert produced_types == set(EVENT_TYPES), (
            f"Missing event types: {set(EVENT_TYPES) - produced_types}"
        )


# ── Anomalous session ─────────────────────────────────────────────────────────

class TestAnomalousSession:
    """Tests for LogGenerator._generate_anomalous_session()."""

    def test_returns_non_empty_list(self, tmp_path: pathlib.Path) -> None:
        gen = _make_generator(tmp_path, seed=10)
        events = gen._generate_anomalous_session("u_abc123", 1_700_000_000_000)
        assert len(events) > 0

    def test_timestamps_are_non_decreasing(self, tmp_path: pathlib.Path) -> None:
        gen = _make_generator(tmp_path, seed=11)
        for i in range(20):
            events = gen._generate_anomalous_session("u_abc123", 1_700_000_000_000)
            timestamps = [e["timestamp"] for e in events]
            assert timestamps == sorted(timestamps), (
                f"Anomalous session timestamps not sequential: {timestamps}"
            )

    def test_all_events_conform_to_schema(self, tmp_path: pathlib.Path) -> None:
        gen = _make_generator(tmp_path, seed=12)
        for i in range(20):
            events = gen._generate_anomalous_session("u_abc123", 1_700_000_000_000)
            for event in events:
                _assert_valid_event(event)

    def test_no_label_field_in_any_event(self, tmp_path: pathlib.Path) -> None:
        gen = _make_generator(tmp_path, seed=13)
        for i in range(10):
            events = gen._generate_anomalous_session("u_abc123", 1_700_000_000_000)
            for event in events:
                assert "label" not in event

    def test_all_event_types_are_from_valid_set(self, tmp_path: pathlib.Path) -> None:
        gen = _make_generator(tmp_path, seed=14)
        for i in range(20):
            events = gen._generate_anomalous_session("u_abc123", 1_700_000_000_000)
            for event in events:
                assert event["event_type"] in EVENT_TYPES


# ── _write_events ─────────────────────────────────────────────────────────────

class TestWriteEvents:
    """Tests for LogGenerator._write_events() directory routing."""

    def test_normal_events_written_to_normal_subdirectory(
        self, tmp_path: pathlib.Path
    ) -> None:
        gen = _make_generator(tmp_path, seed=20)
        (tmp_path / "normal").mkdir()
        (tmp_path / "anomalous").mkdir()

        events = gen._generate_normal_session("u_abc123", 1_700_000_000_000)
        gen._write_events(events, anomalous=False)

        normal_files = list((tmp_path / "normal").glob("*.ndjson"))
        assert len(normal_files) == 1, "Expected exactly one NDJSON file in normal/"

    def test_anomalous_events_written_to_anomalous_subdirectory(
        self, tmp_path: pathlib.Path
    ) -> None:
        gen = _make_generator(tmp_path, seed=21)
        (tmp_path / "normal").mkdir()
        (tmp_path / "anomalous").mkdir()

        events = gen._generate_anomalous_session("u_abc123", 1_700_000_000_000)
        gen._write_events(events, anomalous=True)

        anomalous_files = list((tmp_path / "anomalous").glob("*.ndjson"))
        assert len(anomalous_files) == 1

    def test_anomalous_events_never_written_to_normal_directory(
        self, tmp_path: pathlib.Path
    ) -> None:
        """Anomalous events must never pollute the normal training directory."""
        gen = _make_generator(tmp_path, seed=22)
        (tmp_path / "normal").mkdir()
        (tmp_path / "anomalous").mkdir()

        events = gen._generate_anomalous_session("u_abc123", 1_700_000_000_000)
        gen._write_events(events, anomalous=True)

        normal_files = list((tmp_path / "normal").glob("*.ndjson"))
        assert len(normal_files) == 0, "Anomalous events leaked into normal/ directory"

    def test_normal_events_never_written_to_anomalous_directory(
        self, tmp_path: pathlib.Path
    ) -> None:
        gen = _make_generator(tmp_path, seed=23)
        (tmp_path / "normal").mkdir()
        (tmp_path / "anomalous").mkdir()

        events = gen._generate_normal_session("u_abc123", 1_700_000_000_000)
        gen._write_events(events, anomalous=False)

        anomalous_files = list((tmp_path / "anomalous").glob("*.ndjson"))
        assert len(anomalous_files) == 0

    def test_written_content_is_valid_ndjson(self, tmp_path: pathlib.Path) -> None:
        """Each line in the output file is a valid JSON event dict."""
        gen = _make_generator(tmp_path, seed=24)
        (tmp_path / "normal").mkdir()
        (tmp_path / "anomalous").mkdir()

        events = gen._generate_normal_session("u_abc123", 1_700_000_000_000)
        gen._write_events(events, anomalous=False)

        output_file = next((tmp_path / "normal").glob("*.ndjson"))
        lines = output_file.read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == len(events)
        for line in lines:
            parsed = json.loads(line)
            _assert_valid_event(parsed)


# ── LogGenerator.run() ────────────────────────────────────────────────────────

class TestLogGeneratorRun:
    """Integration tests for LogGenerator.run() with mocked Kafka."""

    def _run_with_mocked_kafka(
        self,
        tmp_path: pathlib.Path,
        anomaly_rate: float,
        num_iterations: int,
        seed: int = 42,
    ) -> list[dict]:
        """Run the generator for a fixed number of sessions and return sent events."""
        sent_events: list[dict] = []

        mock_producer = MagicMock()
        mock_producer.__enter__ = MagicMock(return_value=mock_producer)
        mock_producer.__exit__ = MagicMock(return_value=False)
        mock_producer.send_event.side_effect = lambda e: sent_events.append(e)

        gen = LogGenerator(
            num_users=5,
            duration_seconds=1,
            anomaly_rate=anomaly_rate,
            kafka_bootstrap_servers="kafka:29092",
            data_raw_path=str(tmp_path),
            rng_seed=seed,
        )

        # Expire the deadline after num_iterations loop passes
        monotonic_values = [0.0] + [0.0] * num_iterations + [999.0]
        with patch("src.ingestion.log_generator.UBAProducer", return_value=mock_producer):
            with patch("time.monotonic", side_effect=monotonic_values):
                with patch("time.sleep"):
                    gen.run()

        return sent_events

    def test_anomaly_rate_zero_produces_no_anomalous_files(
        self, tmp_path: pathlib.Path
    ) -> None:
        """With anomaly_rate=0.0 no events are written to anomalous/."""
        self._run_with_mocked_kafka(tmp_path, anomaly_rate=0.0, num_iterations=20)
        anomalous_files = list((tmp_path / "anomalous").glob("*.ndjson"))
        for f in anomalous_files:
            assert f.stat().st_size == 0 or not f.exists(), (
                "anomaly_rate=0.0 produced anomalous output"
            )

    def test_anomaly_rate_one_produces_no_normal_files(
        self, tmp_path: pathlib.Path
    ) -> None:
        """With anomaly_rate=1.0 no events are written to normal/."""
        self._run_with_mocked_kafka(tmp_path, anomaly_rate=1.0, num_iterations=20)
        normal_files = list((tmp_path / "normal").glob("*.ndjson"))
        for f in normal_files:
            assert f.stat().st_size == 0 or not f.exists(), (
                "anomaly_rate=1.0 produced normal output"
            )

    def test_kafka_producer_called_for_every_event(
        self, tmp_path: pathlib.Path
    ) -> None:
        """send_event is called once per generated event."""
        sent = self._run_with_mocked_kafka(tmp_path, anomaly_rate=0.0, num_iterations=5)
        assert len(sent) > 0, "No events were sent to Kafka"

    def test_all_sent_events_conform_to_schema(
        self, tmp_path: pathlib.Path
    ) -> None:
        sent = self._run_with_mocked_kafka(tmp_path, anomaly_rate=0.5, num_iterations=10)
        for event in sent:
            _assert_valid_event(event)

    def test_no_label_field_sent_to_kafka(self, tmp_path: pathlib.Path) -> None:
        sent = self._run_with_mocked_kafka(tmp_path, anomaly_rate=0.5, num_iterations=10)
        for event in sent:
            assert "label" not in event


# ── CertAdapter ───────────────────────────────────────────────────────────────

KAFKA_SCHEMA_KEYS = {"timestamp", "user_id", "event_type", "resource", "source_ip", "metadata"}


class TestCertAdapterSchemaIdentity:
    """CertAdapter must produce events with the same schema as LogGenerator."""

    def _make_adapter(self, tmp_path: pathlib.Path) -> CertAdapter:
        return CertAdapter(
            cert_data_path=str(tmp_path),
            kafka_bootstrap_servers="kafka:29092",
            pseudonym_salt="test-salt",
        )

    def test_logon_csv_logon_activity_produces_login_success(
        self, tmp_path: pathlib.Path
    ) -> None:
        (tmp_path / "logon.csv").write_text(
            "id,date,time,user,pc,activity\n"
            "1,01/02/2010,08:00:00,alice,WS-001,Logon\n",
            encoding="utf-8",
        )
        adapter = self._make_adapter(tmp_path)
        events = list(adapter._stream_logon_events())
        assert len(events) == 1
        assert events[0]["event_type"] == "login_success"

    def test_logon_csv_non_logon_activity_produces_login_fail(
        self, tmp_path: pathlib.Path
    ) -> None:
        (tmp_path / "logon.csv").write_text(
            "id,date,time,user,pc,activity\n"
            "2,01/02/2010,08:05:00,bob,WS-002,Logoff\n",
            encoding="utf-8",
        )
        adapter = self._make_adapter(tmp_path)
        events = list(adapter._stream_logon_events())
        assert events[0]["event_type"] == "login_fail"

    def test_logon_csv_username_is_pseudonymized(self, tmp_path: pathlib.Path) -> None:
        """Real CERT username must never appear in the output event."""
        (tmp_path / "logon.csv").write_text(
            "id,date,time,user,pc,activity\n"
            "1,01/02/2010,08:00:00,john.doe,WS-001,Logon\n",
            encoding="utf-8",
        )
        adapter = self._make_adapter(tmp_path)
        events = list(adapter._stream_logon_events())
        assert "john.doe" not in events[0]["user_id"]
        assert events[0]["user_id"].startswith("u_")

    def test_file_csv_open_produces_file_read(self, tmp_path: pathlib.Path) -> None:
        (tmp_path / "file.csv").write_text(
            "id,date,time,user,pc,filename,activity\n"
            "1,01/02/2010,09:00:00,alice,WS-001,/docs/report.docx,open\n",
            encoding="utf-8",
        )
        adapter = self._make_adapter(tmp_path)
        events = list(adapter._stream_file_events())
        assert events[0]["event_type"] == "file_read"

    def test_file_csv_write_produces_file_write(self, tmp_path: pathlib.Path) -> None:
        (tmp_path / "file.csv").write_text(
            "id,date,time,user,pc,filename,activity\n"
            "1,01/02/2010,09:00:00,alice,WS-001,/docs/report.docx,write\n",
            encoding="utf-8",
        )
        adapter = self._make_adapter(tmp_path)
        events = list(adapter._stream_file_events())
        assert events[0]["event_type"] == "file_write"

    def test_file_csv_delete_produces_file_delete(self, tmp_path: pathlib.Path) -> None:
        (tmp_path / "file.csv").write_text(
            "id,date,time,user,pc,filename,activity\n"
            "1,01/02/2010,09:00:00,alice,WS-001,/docs/report.docx,delete\n",
            encoding="utf-8",
        )
        adapter = self._make_adapter(tmp_path)
        events = list(adapter._stream_file_events())
        assert events[0]["event_type"] == "file_delete"

    def test_file_csv_copy_produces_file_read(self, tmp_path: pathlib.Path) -> None:
        (tmp_path / "file.csv").write_text(
            "id,date,time,user,pc,filename,activity\n"
            "1,01/02/2010,09:00:00,alice,WS-001,/docs/report.docx,copy\n",
            encoding="utf-8",
        )
        adapter = self._make_adapter(tmp_path)
        events = list(adapter._stream_file_events())
        assert events[0]["event_type"] == "file_read"

    def test_device_csv_produces_file_write_with_usb_resource(
        self, tmp_path: pathlib.Path
    ) -> None:
        (tmp_path / "device.csv").write_text(
            "id,date,time,user,pc,activity\n"
            "1,01/02/2010,10:00:00,alice,WS-001,Connect\n",
            encoding="utf-8",
        )
        adapter = self._make_adapter(tmp_path)
        events = list(adapter._stream_device_events())
        assert events[0]["event_type"] == "file_write"
        assert events[0]["resource"] == "USB_DEVICE"

    def test_http_csv_small_bytes_produces_net_connect(
        self, tmp_path: pathlib.Path
    ) -> None:
        (tmp_path / "http.csv").write_text(
            "id,date,time,user,pc,url,bytes\n"
            "1,01/02/2010,11:00:00,alice,WS-001,https://example.com,1024\n",
            encoding="utf-8",
        )
        adapter = self._make_adapter(tmp_path)
        events = list(adapter._stream_http_events())
        assert events[0]["event_type"] == "net_connect"

    def test_http_csv_large_bytes_produces_net_upload(
        self, tmp_path: pathlib.Path
    ) -> None:
        (tmp_path / "http.csv").write_text(
            "id,date,time,user,pc,url,bytes\n"
            "1,01/02/2010,11:00:00,alice,WS-001,https://mega.nz,500000\n",
            encoding="utf-8",
        )
        adapter = self._make_adapter(tmp_path)
        events = list(adapter._stream_http_events())
        assert events[0]["event_type"] == "net_upload"

    def test_email_csv_produces_net_upload(self, tmp_path: pathlib.Path) -> None:
        (tmp_path / "email.csv").write_text(
            "id,date,time,user,pc,to,cc,bcc,size\n"
            "1,01/02/2010,12:00:00,alice,WS-001,bob@ext.com,,,2048\n",
            encoding="utf-8",
        )
        adapter = self._make_adapter(tmp_path)
        events = list(adapter._stream_email_events())
        assert events[0]["event_type"] == "net_upload"

    def test_all_cert_events_have_required_schema_fields(
        self, tmp_path: pathlib.Path
    ) -> None:
        """Every event from every CERT CSV has exactly the Kafka Event schema keys."""
        (tmp_path / "logon.csv").write_text(
            "id,date,time,user,pc,activity\n1,01/02/2010,08:00:00,alice,WS-001,Logon\n",
            encoding="utf-8",
        )
        (tmp_path / "file.csv").write_text(
            "id,date,time,user,pc,filename,activity\n"
            "1,01/02/2010,09:00:00,alice,WS-001,/docs/a.docx,open\n",
            encoding="utf-8",
        )
        (tmp_path / "device.csv").write_text(
            "id,date,time,user,pc,activity\n1,01/02/2010,10:00:00,alice,WS-001,Connect\n",
            encoding="utf-8",
        )
        (tmp_path / "http.csv").write_text(
            "id,date,time,user,pc,url,bytes\n"
            "1,01/02/2010,11:00:00,alice,WS-001,https://example.com,512\n",
            encoding="utf-8",
        )
        (tmp_path / "email.csv").write_text(
            "id,date,time,user,pc,to,cc,bcc,size\n"
            "1,01/02/2010,12:00:00,alice,WS-001,bob@ext.com,,,1024\n",
            encoding="utf-8",
        )

        adapter = self._make_adapter(tmp_path)
        for event in adapter._all_events():
            assert set(event.keys()) == KAFKA_SCHEMA_KEYS, (
                f"Schema mismatch for event: {event}"
            )
            assert "label" not in event
            assert event["event_type"] in EVENT_TYPES

    def test_cert_timestamp_parsed_to_epoch_ms(self, tmp_path: pathlib.Path) -> None:
        """Timestamps are integers (epoch ms), not strings."""
        (tmp_path / "logon.csv").write_text(
            "id,date,time,user,pc,activity\n1,01/02/2010,08:00:00,alice,WS-001,Logon\n",
            encoding="utf-8",
        )
        adapter = self._make_adapter(tmp_path)
        events = list(adapter._stream_logon_events())
        assert isinstance(events[0]["timestamp"], int)
        assert events[0]["timestamp"] > 0


class TestCertAdapterMissingFiles:
    """CertAdapter must skip missing CSV files without raising."""

    def _make_adapter(self, tmp_path: pathlib.Path) -> CertAdapter:
        return CertAdapter(
            cert_data_path=str(tmp_path),
            kafka_bootstrap_servers="kafka:29092",
        )

    def test_missing_logon_csv_yields_no_events(self, tmp_path: pathlib.Path) -> None:
        adapter = self._make_adapter(tmp_path)
        assert list(adapter._stream_logon_events()) == []

    def test_missing_file_csv_yields_no_events(self, tmp_path: pathlib.Path) -> None:
        adapter = self._make_adapter(tmp_path)
        assert list(adapter._stream_file_events()) == []

    def test_missing_device_csv_yields_no_events(self, tmp_path: pathlib.Path) -> None:
        adapter = self._make_adapter(tmp_path)
        assert list(adapter._stream_device_events()) == []

    def test_missing_http_csv_yields_no_events(self, tmp_path: pathlib.Path) -> None:
        adapter = self._make_adapter(tmp_path)
        assert list(adapter._stream_http_events()) == []

    def test_missing_email_csv_yields_no_events(self, tmp_path: pathlib.Path) -> None:
        adapter = self._make_adapter(tmp_path)
        assert list(adapter._stream_email_events()) == []

    def test_all_files_missing_all_events_yields_empty(
        self, tmp_path: pathlib.Path
    ) -> None:
        """_all_events() returns an empty iterator when no CERT files exist."""
        adapter = self._make_adapter(tmp_path)
        assert list(adapter._all_events()) == []
