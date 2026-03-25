"""Tests for scripts/kafka_setup.py — TEST 1.1

Covers:
- All 3 required topics are created (auth-events, file-events, network-events)
- Each topic is created with 3 partitions
- Existing topics are skipped without error
- wait_for_kafka retries on connection failure and succeeds when Kafka is ready
- wait_for_kafka raises RuntimeError after exhausting retries
- verify_topics passes when all topics are present
- verify_topics calls sys.exit(1) when a topic is missing

No running Docker services required — all Kafka interactions are mocked.
"""

import sys
from unittest.mock import MagicMock, call, patch

import pytest
from kafka.errors import KafkaError

import scripts.kafka_setup as kafka_setup


# ── Helpers ───────────────────────────────────────────────────────────────────

REQUIRED_TOPICS = {"auth-events", "file-events", "network-events"}
REQUIRED_PARTITION_COUNT = 3


def _make_admin_mock(existing_topics: list[str] | None = None) -> MagicMock:
    """Return a mock KafkaAdminClient with configurable existing topics.

    Args:
        existing_topics: Topics returned by list_topics(). Defaults to [].

    Returns:
        Configured MagicMock instance.
    """
    mock = MagicMock()
    mock.list_topics.return_value = existing_topics or []
    mock.create_topics.return_value = MagicMock(
        topic_errors=[(t, None) for t in REQUIRED_TOPICS]
    )
    return mock


# ── wait_for_kafka ────────────────────────────────────────────────────────────

class TestWaitForKafka:
    """Tests for wait_for_kafka()."""

    def test_succeeds_on_first_attempt(self) -> None:
        """wait_for_kafka returns immediately when Kafka is reachable."""
        with patch("scripts.kafka_setup.KafkaAdminClient") as mock_cls:
            mock_cls.return_value = _make_admin_mock()
            # Should not raise
            kafka_setup.wait_for_kafka(retries=3, delay=0)
            assert mock_cls.call_count == 1

    def test_retries_on_initial_failure_then_succeeds(self) -> None:
        """wait_for_kafka retries after KafkaError and succeeds on later attempt."""
        with patch("scripts.kafka_setup.KafkaAdminClient") as mock_cls:
            mock_cls.side_effect = [
                KafkaError("not ready"),
                KafkaError("not ready"),
                _make_admin_mock(),  # succeeds on third attempt
            ]
            with patch("time.sleep"):  # don't actually sleep in tests
                kafka_setup.wait_for_kafka(retries=5, delay=0)
            assert mock_cls.call_count == 3

    def test_raises_runtime_error_after_max_retries(self) -> None:
        """wait_for_kafka raises RuntimeError when all retries are exhausted."""
        with patch("scripts.kafka_setup.KafkaAdminClient") as mock_cls:
            mock_cls.side_effect = KafkaError("always failing")
            with patch("time.sleep"):
                with pytest.raises(RuntimeError, match="not reachable after"):
                    kafka_setup.wait_for_kafka(retries=3, delay=0)
            assert mock_cls.call_count == 3

    def test_closes_probe_client_after_success(self) -> None:
        """wait_for_kafka closes the probe client after confirming connectivity."""
        with patch("scripts.kafka_setup.KafkaAdminClient") as mock_cls:
            mock_instance = _make_admin_mock()
            mock_cls.return_value = mock_instance
            kafka_setup.wait_for_kafka(retries=3, delay=0)
            mock_instance.close.assert_called_once()


# ── create_topics ─────────────────────────────────────────────────────────────

class TestCreateTopics:
    """Tests for create_topics()."""

    def test_creates_all_three_topics(self) -> None:
        """create_topics submits exactly 3 NewTopic requests when none exist."""
        with patch("scripts.kafka_setup.KafkaAdminClient") as mock_cls:
            mock_admin = _make_admin_mock(existing_topics=[])
            mock_cls.return_value = mock_admin

            kafka_setup.create_topics()

            mock_admin.create_topics.assert_called_once()
            created: list = mock_admin.create_topics.call_args.kwargs.get(
                "new_topics",
                mock_admin.create_topics.call_args.args[0]
                if mock_admin.create_topics.call_args.args
                else [],
            )
            assert len(created) == 3

    def test_created_topic_names_are_correct(self) -> None:
        """create_topics uses the exact required topic names."""
        with patch("scripts.kafka_setup.KafkaAdminClient") as mock_cls:
            mock_admin = _make_admin_mock(existing_topics=[])
            mock_cls.return_value = mock_admin

            kafka_setup.create_topics()

            created = mock_admin.create_topics.call_args.kwargs.get(
                "new_topics",
                mock_admin.create_topics.call_args.args[0]
                if mock_admin.create_topics.call_args.args
                else [],
            )
            names = {t.name for t in created}
            assert names == REQUIRED_TOPICS

    def test_each_topic_has_three_partitions(self) -> None:
        """create_topics configures each topic with 3 partitions."""
        with patch("scripts.kafka_setup.KafkaAdminClient") as mock_cls:
            mock_admin = _make_admin_mock(existing_topics=[])
            mock_cls.return_value = mock_admin

            kafka_setup.create_topics()

            created = mock_admin.create_topics.call_args.kwargs.get(
                "new_topics",
                mock_admin.create_topics.call_args.args[0]
                if mock_admin.create_topics.call_args.args
                else [],
            )
            for topic in created:
                assert topic.num_partitions == REQUIRED_PARTITION_COUNT, (
                    f"{topic.name} has {topic.num_partitions} partitions, "
                    f"expected {REQUIRED_PARTITION_COUNT}"
                )

    def test_skips_topics_that_already_exist(self) -> None:
        """create_topics does not attempt to recreate an existing topic."""
        with patch("scripts.kafka_setup.KafkaAdminClient") as mock_cls:
            # All 3 topics already present
            mock_admin = _make_admin_mock(existing_topics=list(REQUIRED_TOPICS))
            mock_cls.return_value = mock_admin

            kafka_setup.create_topics()

            mock_admin.create_topics.assert_not_called()

    def test_creates_only_missing_topics_when_some_exist(self) -> None:
        """create_topics only creates topics that are not yet present."""
        with patch("scripts.kafka_setup.KafkaAdminClient") as mock_cls:
            mock_admin = _make_admin_mock(existing_topics=["auth-events"])
            mock_admin.create_topics.return_value = MagicMock(
                topic_errors=[("file-events", None), ("network-events", None)]
            )
            mock_cls.return_value = mock_admin

            kafka_setup.create_topics()

            created = mock_admin.create_topics.call_args.kwargs.get(
                "new_topics",
                mock_admin.create_topics.call_args.args[0]
                if mock_admin.create_topics.call_args.args
                else [],
            )
            names = {t.name for t in created}
            assert names == {"file-events", "network-events"}

    def test_closes_admin_client_after_creation(self) -> None:
        """create_topics closes the admin client even on success."""
        with patch("scripts.kafka_setup.KafkaAdminClient") as mock_cls:
            mock_admin = _make_admin_mock(existing_topics=[])
            mock_cls.return_value = mock_admin

            kafka_setup.create_topics()

            mock_admin.close.assert_called_once()

    def test_exits_on_kafka_error(self) -> None:
        """create_topics calls sys.exit(1) when KafkaError is raised."""
        with patch("scripts.kafka_setup.KafkaAdminClient") as mock_cls:
            mock_admin = _make_admin_mock(existing_topics=[])
            mock_admin.create_topics.side_effect = KafkaError("broker unavailable")
            mock_cls.return_value = mock_admin

            with pytest.raises(SystemExit) as exc_info:
                kafka_setup.create_topics()
            assert exc_info.value.code == 1


# ── verify_topics ─────────────────────────────────────────────────────────────

class TestVerifyTopics:
    """Tests for verify_topics()."""

    def test_passes_when_all_topics_present(self) -> None:
        """verify_topics returns without error when all 3 topics exist."""
        with patch("scripts.kafka_setup.KafkaAdminClient") as mock_cls:
            mock_admin = _make_admin_mock(existing_topics=list(REQUIRED_TOPICS))
            mock_cls.return_value = mock_admin
            # Should not raise or call sys.exit
            kafka_setup.verify_topics()

    def test_exits_when_topic_is_missing(self) -> None:
        """verify_topics calls sys.exit(1) when a required topic is absent."""
        with patch("scripts.kafka_setup.KafkaAdminClient") as mock_cls:
            mock_admin = _make_admin_mock(existing_topics=["auth-events", "file-events"])
            mock_cls.return_value = mock_admin

            with pytest.raises(SystemExit) as exc_info:
                kafka_setup.verify_topics()
            assert exc_info.value.code == 1

    def test_exits_when_all_topics_missing(self) -> None:
        """verify_topics calls sys.exit(1) when no topics exist at all."""
        with patch("scripts.kafka_setup.KafkaAdminClient") as mock_cls:
            mock_admin = _make_admin_mock(existing_topics=[])
            mock_cls.return_value = mock_admin

            with pytest.raises(SystemExit) as exc_info:
                kafka_setup.verify_topics()
            assert exc_info.value.code == 1

    def test_closes_admin_client_after_verification(self) -> None:
        """verify_topics closes the admin client after listing topics."""
        with patch("scripts.kafka_setup.KafkaAdminClient") as mock_cls:
            mock_admin = _make_admin_mock(existing_topics=list(REQUIRED_TOPICS))
            mock_cls.return_value = mock_admin

            kafka_setup.verify_topics()

            mock_admin.close.assert_called_once()
