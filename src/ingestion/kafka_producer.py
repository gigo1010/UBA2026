"""Kafka producer wrapper for the UBA ingestion layer.

Routes events to the correct topic based on event_type and handles
serialisation, retries, and clean shutdown.
"""

import json
import logging
from typing import Any

from kafka import KafkaProducer
from kafka.errors import KafkaError

logger = logging.getLogger(__name__)

# ── Topic routing ────────────────────────────────────────────────────────────

TOPIC_MAP: dict[str, str] = {
    "login_success": "auth-events",
    "login_fail":    "auth-events",
    "file_read":     "file-events",
    "file_write":    "file-events",
    "file_delete":   "file-events",
    "process_exec":  "file-events",
    "net_connect":   "network-events",
    "net_upload":    "network-events",
}


def get_topic(event_type: str) -> str:
    """Return the Kafka topic name for the given event_type.

    Args:
        event_type: One of the 8 valid UBA event types.

    Returns:
        Kafka topic name string.

    Raises:
        ValueError: If event_type is not one of the 8 valid values.
    """
    if event_type not in TOPIC_MAP:
        raise ValueError(
            f"Unknown event_type: {event_type!r}. "
            f"Must be one of: {sorted(TOPIC_MAP)}"
        )
    return TOPIC_MAP[event_type]


# ── Producer ─────────────────────────────────────────────────────────────────

class UBAProducer:
    """Kafka producer for the UBA ingestion layer.

    Wraps ``kafka-python``'s KafkaProducer with JSON serialisation and
    automatic topic routing via ``get_topic()``.

    Intended use::

        with UBAProducer(bootstrap_servers) as producer:
            producer.send_event(event)
    """

    def __init__(self, bootstrap_servers: str) -> None:
        """Initialise and connect the Kafka producer.

        Args:
            bootstrap_servers: Kafka bootstrap address (e.g. ``kafka:29092``).
        """
        self._producer = KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            key_serializer=lambda k: k.encode("utf-8") if k else None,
            acks="all",
            retries=3,
            retry_backoff_ms=200,
        )
        logger.info("UBAProducer connected to %s", bootstrap_servers)

    def send_event(self, event: dict[str, Any]) -> None:
        """Publish a single event to its designated Kafka topic.

        The topic is determined automatically from ``event["event_type"]``
        via :func:`get_topic`.

        Args:
            event: Event dict conforming to the Kafka Event schema
                   (timestamp, user_id, event_type, resource, source_ip, metadata).
                   Must NOT contain a ``label`` field.

        Raises:
            ValueError: If ``event_type`` is missing or invalid.
            KafkaError: On unrecoverable publish failure after retries.
        """
        event_type: str = event.get("event_type", "")
        topic = get_topic(event_type)
        user_id: str = event.get("user_id", "")

        try:
            future = self._producer.send(topic, value=event, key=user_id)
            future.get(timeout=10)
        except KafkaError as exc:
            logger.error("Failed to publish %s to %s: %s", event_type, topic, exc)
            raise

        logger.debug("Published %s → %s (user=%s)", event_type, topic, user_id)

    def flush(self) -> None:
        """Flush all buffered messages to Kafka."""
        self._producer.flush()
        logger.info("Producer flushed")

    def close(self) -> None:
        """Close the underlying Kafka producer connection."""
        self._producer.close()
        logger.info("Producer closed")

    def __enter__(self) -> "UBAProducer":
        return self

    def __exit__(self, *_: Any) -> None:
        self.flush()
        self.close()
