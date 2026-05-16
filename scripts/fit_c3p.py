"""Fits the C3P miner on normal training sessions and stores the model in Redis.

Run after prepare_training_data.py and before cert_validation.py:

    docker-compose exec app python scripts/fit_c3p.py
"""

import json
import logging
import os
import pathlib
import sys

import redis

from src.models.c3p_miner import C3PMiner
from src.processing.sessionizer import UserSessionizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger("fit_c3p")

NORMAL_PATH = pathlib.Path(os.getenv("DATA_RAW_NORMAL_PATH", "/app/data/raw/normal"))


def main() -> int:
    ndjson_files = sorted(
        f for f in NORMAL_PATH.glob("*.ndjson") if "CONTAMINATED" not in f.name
    )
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

    redis_host = os.getenv("REDIS_HOST_INTERNAL", os.getenv("REDIS_HOST_EXTERNAL", "localhost"))
    redis_port = int(os.getenv("REDIS_PORT", "6379"))
    r = redis.Redis(host=redis_host, port=redis_port, decode_responses=True)
    prefix = os.getenv("C3P_PREFIX", "c3p")
    stale_keys = r.keys(f"{prefix}:*")
    if stale_keys:
        r.delete(*stale_keys)
        logger.info("Flushed %d stale Redis keys (prefix=%s:*)", len(stale_keys), prefix)

    c3p = C3PMiner(redis_client=r)
    c3p.fit(seqs)
    logger.info("C3P miner fitted and stored in Redis — %d normal sessions", len(seqs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
