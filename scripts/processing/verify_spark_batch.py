"""Spark-side E2E pipeline verification — runs inside the Spark Docker container.

Tests the complete Spark batch processing chain:
    Mock Kafka DataFrame → make_batch_processor → Parquet → DataQualityChecker

Requires a running PySpark environment (JVM + pyspark). This is the Guri-side
verification for Phase 3 Task 3.3.

Run inside the app container (has all project packages + JVM + pyspark installed):
    docker-compose exec app python /app/scripts/processing/verify_spark_batch.py

Do NOT run inside the spark container — it uses a minimal Python environment that
does not have src.processing or scripts.processing installed.

Exit code 0 = all checks pass. Exit code 1 = one or more errors found.
"""

import json
import logging
import os
import sys
import tempfile
import time

from pyspark.sql import SparkSession
from pyspark.sql.types import BinaryType, StringType, StructField, StructType

from src.processing.sessionizer import UserSessionizer
from src.processing.features import FeatureEngineer
from src.processing.spark_pipeline import make_batch_processor
from scripts.processing.data_quality import DataQualityChecker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# Eight event types, one per test event (deterministic)
_EVENT_TYPES: list[str] = [
    "login_success", "login_fail", "file_read", "file_write",
    "file_delete", "net_connect", "net_upload", "process_exec",
]

# Kafka message schema produced by Spark's Kafka source
_KAFKA_SCHEMA = StructType([
    StructField("value", BinaryType(), nullable=True),
])


def _make_kafka_events(
    num_users: int = 3,
    events_per_user: int = 16,
    base_ts_ms: int | None = None,
) -> list[dict]:
    """Build raw event dicts that will be JSON-encoded as Kafka message bytes.

    Args:
        num_users: Number of distinct user_id values.
        events_per_user: Events per user.
        base_ts_ms: Starting epoch millisecond. Defaults to 1 hour ago.

    Returns:
        List of event dicts (not yet encoded).
    """
    if base_ts_ms is None:
        base_ts_ms = int(time.time() * 1000) - 3_600_000

    events = []
    for u in range(num_users):
        user_id = f"u_spark{u:03d}"
        for e in range(events_per_user):
            events.append({
                "timestamp": base_ts_ms + u * 500 + e * 30_000,
                "user_id": user_id,
                "event_type": _EVENT_TYPES[e % len(_EVENT_TYPES)],
                "resource": f"resource-{e}",
                "source_ip": f"10.1.{u}.1",
                "metadata": {"bytes": e * 512},
            })
    return events


def run_spark_verification(
    num_users: int = 3,
    events_per_user: int = 16,
    output_dir: str | None = None,
) -> bool:
    """Run the Spark-side E2E verification using a local SparkSession.

    Creates a local Spark session, builds a mock Kafka DataFrame, then
    exercises the full batch processing pipeline through to Parquet output
    and DataQualityChecker validation.

    Args:
        num_users: Number of synthetic users.
        events_per_user: Events per user.
        output_dir: Root path for Parquet output. Uses a temp dir if None.

    Returns:
        True if all checks pass with zero errors.
    """
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="uba_spark_verify_")

    sessions_path = os.path.join(output_dir, "sessions")
    features_path = os.path.join(output_dir, "features")
    os.makedirs(sessions_path, exist_ok=True)
    os.makedirs(features_path, exist_ok=True)

    logger.info("=== UBA Spark Batch E2E Verification ===")
    logger.info("Output directory: %s", output_dir)

    # ── Step 1: Create local SparkSession ─────────────────────────────────────
    logger.info("[1/5] Creating local SparkSession")
    spark = (
        SparkSession.builder
        .appName("UBA-Spark-Batch-Verify")
        .master("local[2]")
        .config("spark.sql.shuffle.partitions", "2")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    logger.info("      → SparkSession created (local[2])")

    # ── Step 2: Build mock Kafka DataFrame ────────────────────────────────────
    logger.info("[2/5] Building mock Kafka DataFrame — %d users × %d events",
                num_users, events_per_user)
    raw_events = _make_kafka_events(num_users, events_per_user)
    kafka_rows = [
        (json.dumps(ev).encode("utf-8"),)
        for ev in raw_events
    ]
    batch_df = spark.createDataFrame(kafka_rows, schema=_KAFKA_SCHEMA)
    row_count = batch_df.count()
    logger.info("      → mock Kafka DataFrame: %d rows", row_count)

    # ── Step 3: Run batch processor ───────────────────────────────────────────
    logger.info("[3/5] Running make_batch_processor (batch_id=0)")
    sessionizer = UserSessionizer(idle_timeout_minutes=30)
    fe = FeatureEngineer()
    processor = make_batch_processor(sessionizer, fe, sessions_path, features_path)
    processor(batch_df, batch_id=0)
    logger.info("      → batch processor completed")

    # ── Step 4: Verify Parquet files written ──────────────────────────────────
    logger.info("[4/5] Checking Parquet output exists")
    sessions_ok = any(
        fname.endswith(".parquet")
        for _, _, files in os.walk(sessions_path)
        for fname in files
    )
    features_ok = any(
        fname.endswith(".parquet")
        for _, _, files in os.walk(features_path)
        for fname in files
    )

    if not sessions_ok:
        logger.error("      FAIL: no Parquet files written to sessions path")
        spark.stop()
        return False

    if not features_ok:
        logger.error("      FAIL: no Parquet files written to features path")
        spark.stop()
        return False

    logger.info("      → sessions Parquet: %s", sessions_path)
    logger.info("      → features Parquet: %s", features_path)

    # Verify partition keys (date=, user_id=)
    partition_found = any(
        d.startswith("date=") or d.startswith("user_id=")
        for _, dirs, _ in os.walk(sessions_path)
        for d in dirs
    )
    if partition_found:
        logger.info("      → partition keys (date=, user_id=) confirmed")
    else:
        logger.warning("      partition directories not detected in sessions Parquet")

    # ── Step 5: DataQualityChecker validation ─────────────────────────────────
    logger.info("[5/5] Running DataQualityChecker")
    checker = DataQualityChecker()
    sess_result = checker.check_sessions(sessions_path)
    feat_result = checker.check_features(features_path)

    all_ok = True
    for label, result in [("Sessions", sess_result), ("Features", feat_result)]:
        errors: list[str] = result["errors"]
        warnings: list[str] = result["warnings"]
        total: int = result["total"]

        if errors:
            all_ok = False
            logger.error("      %s — %d rows, %d ERRORS, %d warnings",
                         label, total, len(errors), len(warnings))
            for err in errors:
                logger.error("        ✗ %s", err)
        else:
            logger.info("      %s — %d rows, 0 errors, %d warnings",
                        label, total, len(warnings))

        for warn in warnings:
            logger.warning("        ⚠ %s", warn)

    spark.stop()
    logger.info("=== Spark Verification %s ===", "PASSED" if all_ok else "FAILED")
    return all_ok


if __name__ == "__main__":
    ok = run_spark_verification()
    sys.exit(0 if ok else 1)
