"""Converts raw NDJSON events into feature Parquet files for the LSTM trainer.

Run once after log_generator.py synthetic, before trainer.py:

    docker-compose exec app python scripts/prepare_training_data.py

Reads:  DATA_RAW_NORMAL_PATH        (default /app/data/raw/normal)   *.ndjson
Writes: DATA_RAW_NORMAL_PATH/features/features.parquet

The Parquet is written to a dedicated subdirectory so that pq.read_table()
in data_loader.py only sees Parquet files (not the .ndjson files alongside them).
Pass that subdirectory to the trainer:

    from src.models.trainer import train
    train(parquet_path="/app/data/raw/normal/features")
"""

import json
import logging
import os
import pathlib
import sys

import pyarrow as pa
import pyarrow.parquet as pq

from src.processing.sessionizer import UserSessionizer
from src.processing.features import FeatureEngineer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger("prepare_training_data")

NORMAL_PATH = pathlib.Path(os.getenv("DATA_RAW_NORMAL_PATH", "/app/data/raw/normal"))


def main() -> int:
    # ── Load events ───────────────────────────────────────────────────────
    ndjson_files = sorted(
        f for f in NORMAL_PATH.glob("*.ndjson")
        if "CONTAMINATED" not in f.name
    )
    if not ndjson_files:
        logger.error("No clean .ndjson files found in %s — run generate_clean_training_data.py first.", NORMAL_PATH)
        return 1

    events = []
    for f in ndjson_files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                events.append(json.loads(line))

    logger.info("Loaded %d events from %d file(s)", len(events), len(ndjson_files))

    # ── Sessionise ────────────────────────────────────────────────────────
    sessions = UserSessionizer().create_sessions(events)
    logger.info("Sessionised into %d sessions", len(sessions))

    # ── Feature extraction ────────────────────────────────────────────────
    features = FeatureEngineer().extract_features(sessions)
    logger.info("Extracted features for %d sessions", len(features))

    if not features:
        logger.error("No feature records produced — cannot train.")
        return 1

    # ── Write Parquet ─────────────────────────────────────────────────────
    rows = [
        {
            "session_id": f["session_id"],
            "user_id":    f["user_id"],
            "sequence":   f["sequence"],
            "seq_len":    int(f["seq_len"]),
            "label":      None,
        }
        for f in features
    ]

    # Write to a dedicated subdirectory — keeps .ndjson and .parquet files
    # separate so pq.read_table() in data_loader.py doesn't choke on NDJSON.
    features_dir = NORMAL_PATH / "features"
    features_dir.mkdir(exist_ok=True)
    out_path = features_dir / "features.parquet"

    schema = pa.schema([
        pa.field("session_id", pa.string()),
        pa.field("user_id",    pa.string()),
        pa.field("sequence",   pa.list_(pa.list_(pa.float64()))),
        pa.field("seq_len",    pa.int64()),
        pa.field("label",      pa.int64()),
    ])
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), str(out_path))
    logger.info("Written %d feature records to %s", len(rows), out_path)
    logger.info(
        "Next step: docker-compose exec app python -c "
        "\"from src.models.trainer import train; train(parquet_path='%s')\"",
        features_dir,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
