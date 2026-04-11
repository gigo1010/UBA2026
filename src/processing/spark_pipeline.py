import json
import logging
import os
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from pyspark.sql import DataFrame, SparkSession

from src.processing.features import FeatureEngineer
from src.processing.sessionizer import UserSessionizer

logger = logging.getLogger(__name__)

# ── Kafka topics — fixed per architecture decision ────────────────────────────
KAFKA_TOPICS = ["auth-events", "file-events", "network-events"]

# ── PyArrow schema for sessions Parquet ───────────────────────────────────────
# events column is JSON-serialized (list[dict] → string) for Parquet compat
SESSION_PA_SCHEMA = pa.schema([
    pa.field("session_id", pa.string()),
    pa.field("user_id", pa.string()),
    pa.field("session_start", pa.int64()),
    pa.field("session_end", pa.int64()),
    pa.field("session_duration_s", pa.float64()),
    pa.field("total_events", pa.int64()),
    pa.field("unique_event_types", pa.int64()),
    pa.field("date", pa.string()),
    pa.field("events_json", pa.string()),   # JSON-serialized event list
])

# ── PyArrow schema for feature vectors Parquet ────────────────────────────────
FEATURE_PA_SCHEMA = pa.schema([
    pa.field("session_id", pa.string()),
    pa.field("user_id", pa.string()),
    pa.field("sequence", pa.list_(pa.list_(pa.float64()))),
    pa.field("seq_len", pa.int64()),
    pa.field("label", pa.int64()),          # null during training/inference
])


def create_spark_session(app_name: str = "UBA-Insider-Threat-Pipeline") -> SparkSession:
    """Create and return a configured SparkSession.

    Parallelism settings are read from environment variables so they stay
    in sync with the Kafka partition count set in docker-compose.yml:
        SPARK_DEFAULT_PARALLELISM     — default 18 (3 topics × 6 partitions)
        SPARK_SQL_SHUFFLE_PARTITIONS  — default 18 (prevents Spark's 200 default)

    Args:
        app_name: Spark application name shown in the UI.

    Returns:
        Configured SparkSession.
    """
    parallelism: str = os.getenv("SPARK_DEFAULT_PARALLELISM", "18")
    shuffle_partitions: str = os.getenv("SPARK_SQL_SHUFFLE_PARTITIONS", "18")

    spark = (
        SparkSession.builder
        .appName(app_name)
        .config("spark.default.parallelism", parallelism)
        .config("spark.sql.shuffle.partitions", shuffle_partitions)
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    logger.info(
        "SparkSession created — app: %s  parallelism=%s  shuffle_partitions=%s",
        app_name, parallelism, shuffle_partitions,
    )
    return spark


def build_kafka_stream(spark: SparkSession) -> DataFrame:
    """Build a Spark Structured Streaming DataFrame from all three Kafka topics.

    Reads from KAFKA_BOOTSTRAP_SERVERS_INTERNAL env var for the broker address.
    All three topics (auth-events, file-events, network-events) are subscribed
    in a single stream via comma-separated subscribe option.

    Args:
        spark: Active SparkSession.

    Returns:
        Streaming DataFrame with Kafka envelope columns (key, value, topic, ...).

    Raises:
        ValueError: If KAFKA_BOOTSTRAP_SERVERS_INTERNAL env var is not set.
    """
    bootstrap = os.getenv("KAFKA_BOOTSTRAP_SERVERS_INTERNAL")
    if not bootstrap:
        raise ValueError(
            "KAFKA_BOOTSTRAP_SERVERS_INTERNAL is not set. "
            "Ensure the .env file is loaded and the container has the variable."
        )

    topic_list = ",".join(KAFKA_TOPICS)
    logger.info("Subscribing to Kafka topics: %s via %s", topic_list, bootstrap)

    return (
        spark.readStream
        .format("kafka")
        .option("kafka.bootstrap.servers", bootstrap)
        .option("subscribe", topic_list)
        .option("startingOffsets", "latest")
        .option("failOnDataLoss", "false")
        .load()
    )


def _parse_events(raw_rows: list) -> list[dict[str, Any]]:
    """Decode Kafka value bytes into event dicts.

    Args:
        raw_rows: Collected Spark Row objects with a 'value' bytes field.

    Returns:
        List of parsed event dicts. Rows that fail JSON parsing are skipped.
    """
    events: list[dict[str, Any]] = []
    for row in raw_rows:
        try:
            event = json.loads(row.value.decode("utf-8") if isinstance(row.value, bytes) else row.value)
            events.append(event)
        except (json.JSONDecodeError, AttributeError, UnicodeDecodeError) as exc:
            logger.warning("Skipping unparseable Kafka message: %s", exc)
    return events


def _write_sessions_parquet(
    sessions: list[dict[str, Any]], output_path: str
) -> None:
    """Write session dicts to Parquet, partitioned by date and user_id.

    Args:
        sessions: Completed session dicts from UserSessionizer.
        output_path: Root path for Parquet output (DATA_SESSIONS_PATH).
    """
    if not sessions:
        return

    rows = []
    for s in sessions:
        rows.append({
            "session_id":        s["session_id"],
            "user_id":           s["user_id"],
            "session_start":     int(s["session_start"]),
            "session_end":       int(s["session_end"]),
            "session_duration_s": float(s["session_duration_s"]),
            "total_events":      int(s["total_events"]),
            "unique_event_types": int(s["unique_event_types"]),
            "date":              s["date"],
            "events_json":       json.dumps(s["events"]),
        })

    table = pa.Table.from_pylist(rows, schema=SESSION_PA_SCHEMA)
    pq.write_to_dataset(
        table,
        root_path=output_path,
        partition_cols=["date", "user_id"],
    )
    logger.info("Wrote %d sessions to Parquet at %s", len(sessions), output_path)


def _write_features_parquet(
    features: list[dict[str, Any]], output_path: str
) -> None:
    """Write feature vector dicts to Parquet.

    Args:
        features: Feature dicts from FeatureEngineer.
        output_path: Root path for feature Parquet output.
    """
    if not features:
        return

    rows = []
    for f in features:
        rows.append({
            "session_id": f["session_id"],
            "user_id":    f["user_id"],
            "sequence":   f["sequence"],
            "seq_len":    int(f["seq_len"]),
            "label":      f["label"],      # None → null in Parquet
        })

    table = pa.Table.from_pylist(rows, schema=FEATURE_PA_SCHEMA)
    pq.write_to_dataset(table, root_path=output_path)
    logger.info("Wrote %d feature records to Parquet at %s", len(features), output_path)


def make_batch_processor(
    sessionizer: UserSessionizer,
    feature_engineer: FeatureEngineer,
    sessions_path: str,
    features_path: str,
):
    """Return a foreachBatch handler closure bound to the given components.

    Args:
        sessionizer: Configured UserSessionizer instance.
        feature_engineer: Configured FeatureEngineer instance.
        sessions_path: Parquet output path for sessions.
        features_path: Parquet output path for feature vectors.

    Returns:
        Callable(batch_df, batch_id) suitable for writeStream.foreachBatch().
    """
    def process_batch(batch_df: DataFrame, batch_id: int) -> None:
        """Process one micro-batch: parse → sessionize → extract → write.

        Args:
            batch_df: Spark DataFrame for this micro-batch (static snapshot).
            batch_id: Monotonically increasing batch identifier.
        """
        row_count = batch_df.count()
        logger.info("Batch %d: %d raw Kafka messages", batch_id, row_count)

        if row_count == 0:
            return

        raw_rows = batch_df.select("value").collect()
        events = _parse_events(raw_rows)

        if not events:
            logger.info("Batch %d: no parseable events — skipping", batch_id)
            return

        sessions = sessionizer.create_sessions(events)
        features = feature_engineer.extract_features(sessions)

        _write_sessions_parquet(sessions, sessions_path)
        _write_features_parquet(features, features_path)

    return process_batch


def run() -> None:
    """Entry point: start the Spark Structured Streaming pipeline.

    Reads env vars for all configuration. Runs until interrupted.

    Raises:
        ValueError: If required env vars are missing.
    """
    sessions_path = os.getenv("DATA_SESSIONS_PATH")
    if not sessions_path:
        raise ValueError("DATA_SESSIONS_PATH must be set in the environment.")

    features_path = os.getenv("DATA_FEATURES_PATH")
    if not features_path:
        raise ValueError("DATA_FEATURES_PATH must be set in the environment.")

    checkpoint_path = os.getenv(
        "SPARK_CHECKPOINT_PATH", "/tmp/uba-pipeline-checkpoint"
    )
    micro_batch_interval: str = os.getenv("SPARK_MICRO_BATCH_INTERVAL", "30 seconds")

    spark = create_spark_session()
    kafka_stream = build_kafka_stream(spark)

    sessionizer = UserSessionizer()
    feature_engineer = FeatureEngineer()

    processor = make_batch_processor(
        sessionizer, feature_engineer, sessions_path, features_path
    )

    query = (
        kafka_stream.writeStream
        .foreachBatch(processor)
        .option("checkpointLocation", checkpoint_path)
        .trigger(processingTime=micro_batch_interval)
        .start()
    )

    logger.info("UBA streaming pipeline started — awaiting termination")
    query.awaitTermination()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run()
