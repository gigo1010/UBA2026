"""
scripts/kafka_setup.py — One-shot Kafka topic setup for the UBA pipeline.

Run once after `docker-compose up -d`:
    docker-compose exec app python /app/scripts/kafka_setup.py

Owner: Giovanni
"""

import logging
import os
import time

from kafka.admin import KafkaAdminClient, NewTopic
from kafka.errors import KafkaError, NoBrokersAvailable, TopicAlreadyExistsError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ── Topic definitions — must match config/kafka/topics.json and CLAUDE.md ──────
TOPICS_CONFIG: list[dict] = [
    {"name": "auth-events",    "partitions": 3, "replication_factor": 1},
    {"name": "file-events",    "partitions": 3, "replication_factor": 1},
    {"name": "network-events", "partitions": 3, "replication_factor": 1},
]

RETRY_INTERVAL_S: int = 5
MAX_RETRIES: int = 12  # 12 × 5 s = 60 s maximum wait


def _build_admin_client(bootstrap_servers: str) -> KafkaAdminClient:
    """Instantiate a KafkaAdminClient connected to the given bootstrap servers.

    Args:
        bootstrap_servers: Comma-separated host:port string (e.g. 'kafka:9092').

    Returns:
        A connected KafkaAdminClient instance.

    Raises:
        NoBrokersAvailable: If Kafka is not reachable (caller handles retries).
    """
    return KafkaAdminClient(
        bootstrap_servers=bootstrap_servers,
        client_id="uba-kafka-setup",
    )


def wait_for_kafka(bootstrap_servers: str) -> KafkaAdminClient:
    """Block until Kafka accepts a connection, then return the admin client.

    Args:
        bootstrap_servers: Kafka broker address read from env.

    Returns:
        A connected KafkaAdminClient.

    Raises:
        RuntimeError: If Kafka is still unreachable after MAX_RETRIES attempts.
    """
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            client = _build_admin_client(bootstrap_servers)
            logger.info("Connected to Kafka at %s on attempt %d.", bootstrap_servers, attempt)
            return client
        except NoBrokersAvailable:
            logger.warning(
                "Kafka not ready (attempt %d/%d). Retrying in %ds …",
                attempt,
                MAX_RETRIES,
                RETRY_INTERVAL_S,
            )
            time.sleep(RETRY_INTERVAL_S)

    raise RuntimeError(
        f"Kafka at '{bootstrap_servers}' did not become available after "
        f"{MAX_RETRIES * RETRY_INTERVAL_S} seconds. "
        "Check that the kafka container is running: docker-compose logs kafka"
    )


def create_topics(admin_client: KafkaAdminClient) -> None:
    """Create UBA Kafka topics that do not already exist (idempotent).

    Args:
        admin_client: Connected KafkaAdminClient.

    Raises:
        KafkaError: On unexpected broker-side errors during topic creation.
    """
    existing: set[str] = set(admin_client.list_topics())

    to_create: list[NewTopic] = []
    for cfg in TOPICS_CONFIG:
        if cfg["name"] in existing:
            logger.info("Topic '%s' already exists — skipping.", cfg["name"])
        else:
            to_create.append(
                NewTopic(
                    name=cfg["name"],
                    num_partitions=cfg["partitions"],
                    replication_factor=cfg["replication_factor"],
                )
            )

    if not to_create:
        logger.info("All topics already exist. Nothing to create.")
        return

    try:
        admin_client.create_topics(new_topics=to_create, validate_only=False)
        for topic in to_create:
            logger.info(
                "Created topic '%s' (partitions=%d, replication_factor=%d).",
                topic.name,
                topic.num_partitions,
                topic.replication_factor,
            )
    except TopicAlreadyExistsError:
        # Race condition: another process created the topics between list and create.
        logger.info("Topics were created concurrently — no action needed.")
    except KafkaError as exc:
        logger.error("Kafka error while creating topics: %s", exc)
        raise


def main() -> None:
    """Read config from env, wait for Kafka, create topics, close client."""
    bootstrap_servers = os.getenv("KAFKA_BOOTSTRAP_SERVERS_INTERNAL")
    if not bootstrap_servers:
        raise EnvironmentError(
            "KAFKA_BOOTSTRAP_SERVERS_INTERNAL is not set. "
            "Make sure .env is loaded and docker-compose passes it to the 'app' container."
        )

    logger.info("Starting Kafka topic setup (bootstrap: %s).", bootstrap_servers)

    admin_client = wait_for_kafka(bootstrap_servers)
    try:
        create_topics(admin_client)
    finally:
        admin_client.close()
        logger.info("Kafka admin client closed. Setup complete.")


if __name__ == "__main__":
    main()
