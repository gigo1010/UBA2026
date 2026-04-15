"""Generate clean normal-only training data (anomaly_ratio=0.0, seed=42).

TASK 1 — Fix contaminated training pipeline.

This script:
  1. Renames any existing NDJSON files in data/raw/normal/ with a
     _CONTAMINATED_DO_NOT_USE_FOR_TRAIN suffix so they are preserved
     but cannot be accidentally used for training.
  2. Generates fresh sessions with anomaly_ratio=0.0, seed=42.
     Anomalous sessions are NEVER produced.
  3. Writes new NDJSON to data/raw/normal/ for the standard
     prepare_training_data.py → trainer.py pipeline.
  4. Writes data/train_normal_only.csv (session-level audit file with
     label column — always 0 because no anomalies are generated).

No Kafka required — session generation is fully offline.

Run inside Docker:
    docker-compose exec app python scripts/generate_clean_training_data.py

Run locally (no services required):
    DATA_RAW_PATH=./data/raw python scripts/generate_clean_training_data.py
"""

import csv
import json
import logging
import os
import pathlib
import sys
import time
import uuid
from datetime import datetime, timezone

from src.ingestion.log_generator import LogGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("generate_clean_training_data")

# ── Configuration ─────────────────────────────────────────────────────────────

DATA_RAW_PATH = pathlib.Path(os.getenv("DATA_RAW_PATH", "/app/data/raw"))
NORMAL_DIR = DATA_RAW_PATH / "normal"
DATA_DIR = DATA_RAW_PATH.parent  # one level up → /app/data

SEED: int = 42
ANOMALY_RATIO: float = 0.0  # NEVER change this — normal-only training data
NUM_SESSIONS: int = int(os.getenv("TRAIN_NUM_SESSIONS", "1000"))
NUM_USERS: int = int(os.getenv("TRAIN_NUM_USERS", "50"))

# Base timestamp for generated events — spread sessions across a 30-day window
_BASE_TS_MS: int = int(
    datetime(2026, 3, 1, 8, 0, 0, tzinfo=timezone.utc).timestamp() * 1000
)
_SESSION_GAP_MS: int = 2 * 60 * 60 * 1000  # 2 hours between session starts


# ── Step 1: Rename contaminated files ─────────────────────────────────────────

def rename_contaminated_files(normal_dir: pathlib.Path) -> int:
    """Rename existing NDJSON files to prevent accidental use in training.

    Args:
        normal_dir: Path to data/raw/normal/.

    Returns:
        Number of files renamed.
    """
    ndjson_files = [
        f for f in normal_dir.glob("events_*.ndjson")
        if "CONTAMINATED" not in f.name
    ]
    if not ndjson_files:
        logger.info("No existing NDJSON files found in %s — nothing to rename.", normal_dir)
        return 0

    renamed = 0
    for f in sorted(ndjson_files):
        stem = f.stem  # e.g. "events_2026-04-07"
        new_name = f.parent / f"{stem}_CONTAMINATED_DO_NOT_USE_FOR_TRAIN.ndjson"
        if new_name.exists():
            logger.warning(
                "Contaminated backup already exists: %s — skipping rename of %s",
                new_name.name, f.name,
            )
            continue
        f.rename(new_name)
        logger.info("Renamed: %s → %s", f.name, new_name.name)
        renamed += 1

    # Also rename existing features.parquet if present (derived from contaminated data)
    features_dir = normal_dir / "features"
    old_parquet = features_dir / "features.parquet"
    if old_parquet.exists():
        contaminated_parquet = features_dir / "features_CONTAMINATED_DO_NOT_USE_FOR_TRAIN.parquet"
        if not contaminated_parquet.exists():
            old_parquet.rename(contaminated_parquet)
            logger.info("Renamed features.parquet → %s", contaminated_parquet.name)

    logger.info("Step 1 complete: %d file(s) renamed as contaminated.", renamed)
    return renamed


# ── Step 2: Generate normal-only sessions ─────────────────────────────────────

def _build_generator() -> LogGenerator:
    """Instantiate LogGenerator for offline session generation (no Kafka)."""
    return LogGenerator(
        num_users=NUM_USERS,
        duration_seconds=1,            # dummy — we never call run()
        anomaly_rate=ANOMALY_RATIO,    # 0.0 — normal only
        kafka_bootstrap_servers="OFFLINE",  # never used in offline mode
        data_raw_path=str(DATA_RAW_PATH),
        rng_seed=SEED,
    )


def generate_normal_sessions(gen: LogGenerator, num_sessions: int) -> list[dict]:
    """Generate sessions offline using LogGenerator's session logic.

    Accesses private session-generation methods directly (no Kafka required).
    All sessions are normal (anomaly_ratio=0.0 guarantees no anomalous path).

    Args:
        gen: Configured LogGenerator instance.
        num_sessions: Number of sessions to produce.

    Returns:
        List of session dicts: {session_id, user_id, label, events}.
    """
    sessions = []
    for i in range(num_sessions):
        user_id = gen._rng.choice(gen._user_ids)
        session_start_ms = _BASE_TS_MS + i * _SESSION_GAP_MS

        events = gen._generate_normal_session(user_id, session_start_ms)
        sessions.append({
            "session_id": f"train_s42_{i:06d}_{uuid.uuid4().hex[:6]}",
            "user_id": user_id,
            "label": 0,  # always 0 — normal only
            "events": events,
        })

    logger.info(
        "Generated %d normal sessions (anomaly_ratio=%.2f, seed=%d)",
        len(sessions), ANOMALY_RATIO, SEED,
    )
    return sessions


# ── Step 3: Write NDJSON for training pipeline ────────────────────────────────

def write_training_ndjson(sessions: list[dict], normal_dir: pathlib.Path) -> pathlib.Path:
    """Write event-level NDJSON for prepare_training_data.py → trainer.py.

    Args:
        sessions: List of session dicts from generate_normal_sessions().
        normal_dir: Output directory (data/raw/normal/).

    Returns:
        Path to the written NDJSON file.
    """
    date_str = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d")
    out_path = normal_dir / f"events_seed{SEED}_normal_only_{date_str}.ndjson"

    total_events = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for session in sessions:
            for event in session["events"]:
                fh.write(json.dumps(event) + "\n")
                total_events += 1

    logger.info(
        "Written %d events across %d sessions → %s",
        total_events, len(sessions), out_path,
    )
    return out_path


# ── Step 4: Write CSV audit file ───────────────────────────────────────────────

def write_training_csv(sessions: list[dict], output_path: pathlib.Path) -> None:
    """Write session-level CSV with label column for audit purposes.

    Each row = one session. The 'events_json' column contains the full
    event list as a JSON string so evaluate.py can reconstruct features.

    Args:
        sessions: List of session dicts from generate_normal_sessions().
        output_path: Destination CSV path.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "session_id", "user_id", "label", "event_count",
        "event_types_summary", "start_timestamp_ms", "events_json",
    ]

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

    logger.info("Written %d rows → %s", len(sessions), output_path)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    logger.info(
        "=== Generate Clean Training Data: anomaly_ratio=%.2f  seed=%d  sessions=%d ===",
        ANOMALY_RATIO, SEED, NUM_SESSIONS,
    )

    # Ensure directories exist
    NORMAL_DIR.mkdir(parents=True, exist_ok=True)

    # Step 1 — Rename contaminated files
    rename_contaminated_files(NORMAL_DIR)

    # Step 2 — Build offline generator
    gen = _build_generator()

    # Step 3 — Generate sessions
    sessions = generate_normal_sessions(gen, NUM_SESSIONS)

    # Step 4 — Write NDJSON (for prepare_training_data.py pipeline)
    write_training_ndjson(sessions, NORMAL_DIR)

    # Step 5 — Write CSV audit file
    csv_path = DATA_DIR / "train_normal_only.csv"
    write_training_csv(sessions, csv_path)

    logger.info(
        "=== Done. Next steps: ==="
        "\n  1. docker-compose exec app python scripts/prepare_training_data.py"
        "\n  2. docker-compose exec app python -c "
        "\"from src.models.trainer import train; train()\""
        "\n  3. docker-compose exec app python scripts/generate_test_data.py"
        "\n  4. docker-compose exec app python scripts/evaluate.py"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
