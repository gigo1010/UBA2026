"""
scripts/kafka_setup.py  —  Giovanni only

Creates the three Kafka topics required by the UBA pipeline.
Run this once after the first docker-compose up:

    docker-compose exec app python /app/scripts/kafka_setup.py

Topics created:
    auth-events     6 partitions, replication factor 1
    file-events     6 partitions, replication factor 1
    network-events  6 partitions, replication factor 1

Partition count is read from KAFKA_NUM_PARTITIONS env var (default 6).
6 partitions × 3 topics = 18 total, matching spark.default.parallelism=18
to sustain the >50,000 events/s throughput SLO.
"""

import logging
import os
import sys
import time

from kafka import KafkaAdminClient
from kafka.admin import NewTopic
from kafka.errors import KafkaError, TopicAlreadyExistsError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Config from environment ────────────────────────────────────────────────
BOOTSTRAP_SERVERS = os.getenv(
    "KAFKA_BOOTSTRAP_SERVERS_INTERNAL", "kafka:29092"
)

# 6 partitions per topic → 18 total across 3 topics.
# Matches spark.default.parallelism=18 so every Spark task maps to one partition.
# Increase further only if throughput profiling shows a bottleneck here.
_NUM_PARTITIONS: int = int(os.getenv("KAFKA_NUM_PARTITIONS", "6"))

TOPICS: list[dict] = [
    {"name": "auth-events",    "partitions": _NUM_PARTITIONS, "replication": 1},
    {"name": "file-events",    "partitions": _NUM_PARTITIONS, "replication": 1},
    {"name": "network-events", "partitions": _NUM_PARTITIONS, "replication": 1},
]

RETENTION_MS = str(7 * 24 * 60 * 60 * 1000)   # 7 days in milliseconds


def wait_for_kafka(retries: int = 10, delay: int = 5) -> None:
    """Block until Kafka is reachable or raise after retries."""
    logger.info("Waiting for Kafka at %s ...", BOOTSTRAP_SERVERS)
    for attempt in range(1, retries + 1):
        try:
            client = KafkaAdminClient(
                bootstrap_servers=BOOTSTRAP_SERVERS,
                client_id="kafka-setup-probe",
                request_timeout_ms=5000,
            )
            client.close()
            logger.info("Kafka is reachable.")
            return
        except KafkaError:
            logger.warning("Attempt %d/%d — Kafka not ready yet.", attempt, retries)
            time.sleep(delay)
    raise RuntimeError(f"Kafka not reachable after {retries} attempts.")


def create_topics() -> None:
    """Create all required topics; skip if they already exist."""
    admin = KafkaAdminClient(
        bootstrap_servers=BOOTSTRAP_SERVERS,
        client_id="kafka-setup",
    )

    existing = set(admin.list_topics())
    logger.info("Existing topics: %s", existing or "(none)")

    new_topics = []
    for spec in TOPICS:
        if spec["name"] in existing:
            logger.info("Topic already exists — skipping: %s", spec["name"])
            continue
        new_topics.append(
            NewTopic(
                name=spec["name"],
                num_partitions=spec["partitions"],
                replication_factor=spec["replication"],
                topic_configs={"retention.ms": RETENTION_MS},
            )
        )

    if not new_topics:
        logger.info("All topics already exist. Nothing to create.")
        admin.close()
        return

    try:
        result = admin.create_topics(new_topics=new_topics, validate_only=False)
        # topic_errors is (topic, error_code[, error_message]).
        # error_code is an integer: 0 = success, 36 = TopicAlreadyExists.
        for error_info in result.topic_errors:
            topic = error_info[0]
            error_code = int(error_info[1]) if error_info[1] is not None else 0
            if error_code not in (0, 36):
                logger.error("Failed to create topic %s: error_code=%s", topic, error_code)
                sys.exit(1)
            logger.info("Created topic: %s", topic)
    except KafkaError as exc:
        logger.error("Error creating topics: %s", exc)
        sys.exit(1)
    finally:
        admin.close()


def verify_topics() -> None:
    """Print final topic list so the operator can confirm."""
    admin = KafkaAdminClient(
        bootstrap_servers=BOOTSTRAP_SERVERS,
        client_id="kafka-verify",
    )
    topics = admin.list_topics()
    admin.close()

    required = {t["name"] for t in TOPICS}
    missing  = required - set(topics)

    if missing:
        logger.error("Verification FAILED — missing topics: %s", missing)
        sys.exit(1)

    logger.info("Verification PASSED — all required topics present:")
    for name in sorted(required):
        logger.info("  + %s", name)


if __name__ == "__main__":
    wait_for_kafka()
    create_topics()
    verify_topics()
    logger.info("Kafka setup complete.")