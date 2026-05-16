"""sessionize_raw.py — Convert data/raw/normal NDJSON events into sessions Parquet.

Reads raw event NDJSON files written by log_generator.py, runs UserSessionizer,
and writes the resulting sessions to data/sessions/ as Parquet files that
score_parquet.py can read.

Use this in the retraining workflow (no Spark required):
    1. log_generator.py synthetic ...
    2. fit_c3p.py
    3. sessionize_raw.py          <- this script
    4. score_parquet.py

Environment variables:
    DATA_RAW_NORMAL_PATH   Source NDJSON directory  (default: /app/data/raw/normal)
    DATA_SESSIONS_PATH     Output Parquet directory (default: /app/data/sessions)
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "/app")

from src.processing.sessionizer import UserSessionizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("sessionize_raw")

_NORMAL_PATH = Path(os.getenv("DATA_RAW_NORMAL_PATH", "/app/data/raw/normal"))
_SESSIONS_PATH = Path(os.getenv("DATA_SESSIONS_PATH", "/app/data/sessions"))


def main() -> None:
    ndjson_files = sorted(
        f for f in _NORMAL_PATH.glob("*.ndjson") if "CONTAMINATED" not in f.name
    )
    if not ndjson_files:
        logger.error("No .ndjson files found in %s — run log_generator.py first.", _NORMAL_PATH)
        sys.exit(1)

    events: list[dict] = []
    for f in ndjson_files:
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    logger.info("Loaded %d events from %d file(s)", len(events), len(ndjson_files))

    sessions = UserSessionizer().create_sessions(events)
    logger.info("Sessionised %d sessions", len(sessions))

    if not sessions:
        logger.error("No sessions produced — check that NDJSON events are valid.")
        sys.exit(1)

    _SESSIONS_PATH.mkdir(parents=True, exist_ok=True)

    rows = [
        {
            "session_id": s["session_id"],
            "user_id": s["user_id"],
            "events_json": json.dumps(s["events"]),
        }
        for s in sessions
    ]

    out_file = _SESSIONS_PATH / "part-0.parquet"
    pd.DataFrame(rows).to_parquet(str(out_file), index=False)
    logger.info("Wrote %d sessions -> %s", len(rows), out_file)


if __name__ == "__main__":
    main()
