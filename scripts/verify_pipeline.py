"""End-to-end pipeline verification — local mode (no Kafka or Spark required).

Exercises the complete processing chain without live infrastructure:
    Synthetic events → UserSessionizer → FeatureEngineer
    → Parquet write → DataQualityChecker validation

This script verifies that all processing components integrate correctly and
that the Parquet outputs satisfy the UBA data schema. It is the Giovanni-side
verification for Phase 3 Task 3.3.

Run inside the app container:
    docker-compose exec app python /app/scripts/verify_pipeline.py

Or locally (PySpark not required):
    python scripts/verify_pipeline.py [--num-users N] [--events-per-user N]

Exit code 0 = all checks pass. Exit code 1 = one or more errors found.
"""

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from typing import Any

from src.processing.sessionizer import UserSessionizer
from src.processing.features import FeatureEngineer
from src.processing.spark_pipeline import (
    _write_sessions_parquet,
    _write_features_parquet,
)
from scripts.processing.data_quality import DataQualityChecker

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# Eight canonical event types
_EVENT_TYPES: list[str] = [
    "login_success", "login_fail", "file_read", "file_write",
    "file_delete", "net_connect", "net_upload", "process_exec",
]

_RESOURCES: list[str] = [
    "WS-001", "/shared/docs/report.docx", "10.0.0.10",
    "/hr/payroll/salaries.xlsx", "dropbox.com",
]


def _generate_synthetic_events(
    num_users: int,
    events_per_user: int,
    base_ts_ms: int | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic synthetic events without Kafka or LogGenerator.

    Args:
        num_users: Number of distinct user_id values to produce.
        events_per_user: Number of events per user (all within one session).
        base_ts_ms: Starting epoch millisecond. Defaults to 1 hour ago.

    Returns:
        Flat list of raw event dicts ready for UserSessionizer.
    """
    if base_ts_ms is None:
        base_ts_ms = int(time.time() * 1000) - 3_600_000  # 1 hour ago

    events: list[dict[str, Any]] = []
    for u in range(num_users):
        user_id = f"u_vrfy{u:04d}"
        for e in range(events_per_user):
            event_type = _EVENT_TYPES[e % len(_EVENT_TYPES)]
            resource = _RESOURCES[e % len(_RESOURCES)]
            events.append({
                "timestamp": base_ts_ms + u * 1_000 + e * 30_000,
                "user_id": user_id,
                "event_type": event_type,
                "resource": resource,
                "source_ip": f"10.0.{u}.1",
                "metadata": {"bytes": e * 1024},
            })
    return events


def _check_partition_keys(parquet_root: str) -> bool:
    """Verify that date= and user_id= partition directories exist under the root.

    Args:
        parquet_root: Root path of the partitioned Parquet dataset.

    Returns:
        True if at least one partition subdirectory is found.
    """
    for _, dirs, _ in os.walk(parquet_root):
        for d in dirs:
            if d.startswith("date=") or d.startswith("user_id="):
                return True
    return False


def run_verification(
    num_users: int = 5,
    events_per_user: int = 20,
    output_dir: str | None = None,
) -> bool:
    """Run the full local E2E pipeline verification.

    Args:
        num_users: Number of synthetic users to generate.
        events_per_user: Events per user (all in one session).
        output_dir: Directory for Parquet output. Uses a temp dir if None.

    Returns:
        True if all DataQualityChecker checks pass with zero errors.
    """
    if output_dir is None:
        output_dir = tempfile.mkdtemp(prefix="uba_verify_")

    sessions_path = os.path.join(output_dir, "sessions")
    features_path = os.path.join(output_dir, "features")
    os.makedirs(sessions_path, exist_ok=True)
    os.makedirs(features_path, exist_ok=True)

    logger.info("=== UBA Pipeline E2E Verification ===")
    logger.info("Output directory: %s", output_dir)

    # ── Step 1: Generate synthetic events ─────────────────────────────────────
    logger.info("[1/5] Generating synthetic events — %d users × %d events",
                num_users, events_per_user)
    events = _generate_synthetic_events(num_users, events_per_user)
    logger.info("      → %d raw events generated", len(events))

    # ── Step 2: Sessionize ────────────────────────────────────────────────────
    logger.info("[2/5] Sessionizing events (30-min idle timeout)")
    sessionizer = UserSessionizer(idle_timeout_minutes=30)
    sessions = sessionizer.create_sessions(events)
    logger.info("      → %d sessions produced", len(sessions))

    if not sessions:
        logger.error("      FAIL: no sessions produced — aborting verification")
        return False

    # ── Step 3: Feature extraction ────────────────────────────────────────────
    logger.info("[3/5] Extracting features")
    fe = FeatureEngineer()
    features = fe.extract_features(sessions)
    logger.info("      → %d feature records produced", len(features))

    if not features:
        logger.error("      FAIL: no features produced — aborting verification")
        return False

    # Sanity-check feature shape
    first_seq = features[0]["sequence"]
    if first_seq and len(first_seq[0]) != 5:
        logger.error(
            "      FAIL: expected 5-dim feature vectors, got %d-dim", len(first_seq[0])
        )
        return False

    # ── Step 4: Write Parquet ─────────────────────────────────────────────────
    logger.info("[4/5] Writing Parquet")
    _write_sessions_parquet(sessions, sessions_path)
    _write_features_parquet(features, features_path)
    logger.info("      → sessions  : %s", sessions_path)
    logger.info("      → features  : %s", features_path)

    # Verify partition keys (date + user_id)
    if _check_partition_keys(sessions_path):
        logger.info("      → partition keys (date=, user_id=) confirmed")
    else:
        logger.warning(
            "      partition directories not detected under %s", sessions_path
        )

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

    logger.info("=== Verification %s ===", "PASSED" if all_ok else "FAILED")
    return all_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="UBA local pipeline E2E verification (no Kafka/Spark required)"
    )
    parser.add_argument(
        "--num-users", type=int, default=5,
        help="Number of synthetic users to generate (default: 5)"
    )
    parser.add_argument(
        "--events-per-user", type=int, default=20,
        help="Events per user, all in one session (default: 20)"
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Directory for Parquet output (default: auto temp dir)"
    )
    args = parser.parse_args()

    ok = run_verification(
        num_users=args.num_users,
        events_per_user=args.events_per_user,
        output_dir=args.output_dir,
    )
    sys.exit(0 if ok else 1)
