"""Fits the C3P miner on normal training sessions and stores the model in Redis.

Run after prepare_training_data.py and before cert_validation.py:

    docker-compose exec app python scripts/fit_c3p.py
"""

import json
import logging
import os
import pathlib
import sys

from src.models.c3p_miner import C3PMiner
from src.processing.sessionizer import UserSessionizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger("fit_c3p")

NORMAL_PATH = pathlib.Path(os.getenv("DATA_RAW_NORMAL_PATH", "/app/data/raw/normal"))


def main() -> int:
    ndjson_files = sorted(NORMAL_PATH.glob("*.ndjson"))
    if not ndjson_files:
        logger.error("No .ndjson files found in %s — run log_generator.py first.", NORMAL_PATH)
        return 1

    events = []
    for f in ndjson_files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                events.append(json.loads(line))

    logger.info("Loaded %d events from %d file(s)", len(events), len(ndjson_files))

    sessions = UserSessionizer().create_sessions(events)
    seqs = [[e["event_type"] for e in s["events"]] for s in sessions]
    logger.info("Built %d event sequences from %d sessions", len(seqs), len(sessions))

    c3p = C3PMiner()
    c3p.fit(seqs)
    logger.info("C3P miner fitted and stored in Redis — %d normal sessions", len(seqs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
