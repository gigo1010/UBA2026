"""Generate mixed test dataset for LSTM-Autoencoder evaluation.

TASK 2 — Build the test/evaluation pipeline (data generation step).

Generates a separate test dataset with:
  - anomaly_ratio = 0.20  (20% of sessions are anomalous)
  - seed          = 99    (different from training seed=42 — no data leakage)

Writes:
  data/test_mixed.csv
    session_id, user_id, label (0=normal / 1=anomaly),
    event_count, event_types_summary, start_timestamp_ms, events_json

No Kafka required — fully offline generation.

IMPORTANT: This dataset must NEVER be used for training.

Run inside Docker:
    docker-compose exec app python scripts/generate_test_data.py

Run locally:
    DATA_RAW_PATH=./data/raw python scripts/generate_test_data.py
"""

import csv
import json
import logging
import os
import pathlib
import sys
import uuid
from datetime import datetime, timezone

from src.ingestion.log_generator import LogGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("generate_test_data")

# ── Configuration ─────────────────────────────────────────────────────────────

DATA_RAW_PATH = pathlib.Path(os.getenv("DATA_RAW_PATH", "/app/data/raw"))
DATA_DIR = DATA_RAW_PATH.parent  # /app/data

SEED: int = 99            # Different from training seed=42 — no data leakage
ANOMALY_RATIO: float = 0.20  # 20% anomalies for meaningful evaluation metrics
NUM_SESSIONS: int = int(os.getenv("TEST_NUM_SESSIONS", "500"))
NUM_USERS: int = int(os.getenv("TEST_NUM_USERS", "50"))

# Base timestamp for test data — start 1 day after training window to avoid overlap
_BASE_TS_MS: int = int(
    datetime(2026, 4, 1, 8, 0, 0, tzinfo=timezone.utc).timestamp() * 1000
)
_SESSION_GAP_MS: int = 2 * 60 * 60 * 1000  # 2 hours between session starts


# ── Session generation ────────────────────────────────────────────────────────

def _build_generator() -> LogGenerator:
    """Instantiate LogGenerator for offline session generation (no Kafka)."""
    return LogGenerator(
        num_users=NUM_USERS,
        duration_seconds=1,               # dummy — never calls run()
        anomaly_rate=ANOMALY_RATIO,       # 0.20 — mixed for evaluation
        kafka_bootstrap_servers="OFFLINE",  # never used in offline mode
        data_raw_path=str(DATA_RAW_PATH),
        rng_seed=SEED,
    )


def generate_mixed_sessions(gen: LogGenerator, num_sessions: int) -> list[dict]:
    """Generate mixed normal/anomalous sessions offline.

    Accesses private session-generation methods directly (no Kafka required).
    Labels are assigned based on whether the anomaly RNG check fired.

    Args:
        gen: Configured LogGenerator instance.
        num_sessions: Total number of sessions to produce.

    Returns:
        List of session dicts: {session_id, user_id, label, events}.
        label=0 → normal, label=1 → anomalous.
    """
    sessions = []
    anomaly_count = 0

    for i in range(num_sessions):
        user_id = gen._rng.choice(gen._user_ids)
        is_anomalous = gen._rng.random() < ANOMALY_RATIO
        session_start_ms = _BASE_TS_MS + i * _SESSION_GAP_MS

        if is_anomalous:
            events = gen._generate_anomalous_session(user_id, session_start_ms)
            anomaly_count += 1
        else:
            events = gen._generate_normal_session(user_id, session_start_ms)

        sessions.append({
            "session_id": f"test_s99_{i:06d}_{uuid.uuid4().hex[:6]}",
            "user_id": user_id,
            "label": 1 if is_anomalous else 0,
            "events": events,
        })

    normal_count = len(sessions) - anomaly_count
    logger.info(
        "Generated %d sessions: %d normal (%.1f%%), %d anomalous (%.1f%%) "
        "[anomaly_ratio=%.2f, seed=%d]",
        len(sessions),
        normal_count, 100.0 * normal_count / len(sessions),
        anomaly_count, 100.0 * anomaly_count / len(sessions),
        ANOMALY_RATIO, SEED,
    )
    return sessions


# ── Write CSV ─────────────────────────────────────────────────────────────────

def write_test_csv(sessions: list[dict], output_path: pathlib.Path) -> None:
    """Write session-level test CSV with label column.

    Each row = one session. The 'events_json' column stores the full event
    list as a JSON string so evaluate.py can run the full feature pipeline.

    Schema:
        session_id          — unique session identifier
        user_id             — pseudonymized user ID
        label               — 0=normal, 1=anomalous (ground truth)
        event_count         — number of events in session
        event_types_summary — comma-separated event type sequence
        start_timestamp_ms  — session start epoch milliseconds
        events_json         — full event list as JSON string

    Args:
        sessions: List of session dicts from generate_mixed_sessions().
        output_path: Destination CSV path.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "session_id", "user_id", "label", "event_count",
        "event_types_summary", "start_timestamp_ms", "events_json",
    ]

    n_normal = sum(1 for s in sessions if s["label"] == 0)
    n_anomalous = sum(1 for s in sessions if s["label"] == 1)

    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for s in sessions:
            events = s["events"]
            writer.writerow({
                "session_id": s["session_id"],
                "user_id": s["user_id"],
                "label": s["label"],
                "event_count": len(events),
                "event_types_summary": ",".join(e["event_type"] for e in events),
                "start_timestamp_ms": events[0]["timestamp"] if events else 0,
                "events_json": json.dumps(events),
            })

    logger.info(
        "Written %d rows to %s  (normal=%d  anomalous=%d)",
        len(sessions), output_path, n_normal, n_anomalous,
    )


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    logger.info(
        "=== Generate Test Data: anomaly_ratio=%.2f  seed=%d  sessions=%d ===",
        ANOMALY_RATIO, SEED, NUM_SESSIONS,
    )

    gen = _build_generator()
    sessions = generate_mixed_sessions(gen, NUM_SESSIONS)

    csv_path = DATA_DIR / "test_mixed.csv"
    write_test_csv(sessions, csv_path)

    logger.info(
        "=== Done. Run evaluate.py next: ==="
        "\n  docker-compose exec app python scripts/evaluate.py"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
