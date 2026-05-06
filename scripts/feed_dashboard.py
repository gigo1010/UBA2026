"""Feed CERT sessions to the FastAPI /predict endpoint for dashboard population.

Reads cert_final_scores.csv → identifies top anomalous + sample normal users →
re-streams their CERT events → sessionizes → extracts features → POSTs each
session to POST /predict so alerts appear in the dashboard.

Usage:
    docker exec -e CERT_DATA_PATH=/app/data/raw/cert app python scripts/feed_dashboard.py

Optional env vars:
    FEED_MAX_ANOMALOUS_USERS   How many top anomalous users to include (default 20)
    FEED_MAX_NORMAL_USERS      How many normal users to include (default 20)
    FEED_MAX_SESSIONS          Hard cap on total sessions posted (default 300)
    FEED_API_URL               API base URL (default http://localhost:8000)
    FEED_SCORES_CSV            Path to scores CSV (default data/cert_final_scores.csv)
"""

import csv
import itertools
import logging
import os
import pathlib
import sys
import time
from collections import defaultdict

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("feed_dashboard")

# ── Config ────────────────────────────────────────────────────────────────────
_CERT_DATA_PATH: str = os.getenv("CERT_DATA_PATH", "")
_SCORES_CSV: pathlib.Path = pathlib.Path(
    os.getenv("FEED_SCORES_CSV", "data/cert_final_scores.csv")
)
_API_URL: str = os.getenv("FEED_API_URL", "http://localhost:8000")
_MAX_ANOMALOUS_USERS: int = int(os.getenv("FEED_MAX_ANOMALOUS_USERS", "20"))
_MAX_NORMAL_USERS: int = int(os.getenv("FEED_MAX_NORMAL_USERS", "20"))
_MAX_SESSIONS: int = int(os.getenv("FEED_MAX_SESSIONS", "300"))
_CERT_SALT: str = "cert-r42"
_SESSION_TIMEOUT_MINUTES: int = int(os.getenv("SESSION_IDLE_TIMEOUT_MINUTES", "30"))


def _load_target_users() -> tuple[set[str], set[str]]:
    """Return (anomalous_user_ids, normal_user_ids) from the scores CSV.

    Anomalous users = those with label=1, ranked by max c3p_score descending.
    Normal users = random sample of label=0 users.
    """
    if not _SCORES_CSV.exists():
        logger.error("Scores CSV not found: %s", _SCORES_CSV)
        sys.exit(1)

    anomalous: dict[str, float] = {}
    normal: list[str] = []

    with _SCORES_CSV.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            uid = row["user_id"]
            score = float(row.get("c3p_score", 0))
            label = int(row.get("label", 0))
            if label == 1:
                anomalous[uid] = max(anomalous.get(uid, 0.0), score)
            else:
                normal.append(uid)

    top_anomalous = set(
        sorted(anomalous, key=lambda u: anomalous[u], reverse=True)[:_MAX_ANOMALOUS_USERS]
    )
    # Deduplicate normal users and sample
    normal_unique = list(dict.fromkeys(normal))
    top_normal = set(normal_unique[:_MAX_NORMAL_USERS])

    logger.info(
        "Target users — anomalous: %d, normal: %d",
        len(top_anomalous), len(top_normal),
    )
    return top_anomalous, top_normal


def _stream_user_events(
    target_users: set[str],
) -> dict[str, list[dict]]:
    """Re-stream CERT events for the target users only."""
    from src.ingestion.log_generator import CertAdapter

    adapter = CertAdapter(
        cert_data_path=_CERT_DATA_PATH,
        kafka_bootstrap_servers="localhost:9092",
        pseudonym_salt=_CERT_SALT,
    )

    user_events: dict[str, list[dict]] = defaultdict(list)
    total = 0
    http_count: dict[str, int] = defaultdict(int)

    for event in itertools.chain(
        adapter._stream_logon_events(),
        adapter._stream_file_events(),
        adapter._stream_device_events(),
        adapter._stream_email_events(),
    ):
        uid = event["user_id"]
        if uid in target_users:
            user_events[uid].append(event)
            total += 1
        if total % 50_000 == 0 and total > 0:
            logger.info("Streamed %d non-HTTP events so far …", total)

    http_rows = 0
    for event in adapter._stream_http_events():
        http_rows += 1
        if http_rows > 5_000_000:
            logger.info("HTTP row cap reached — stopping")
            break
        uid = event["user_id"]
        if uid not in target_users:
            continue
        if http_count[uid] >= 500:
            continue
        http_count[uid] += 1
        user_events[uid].append(event)
        total += 1

    logger.info("Streamed %d events for %d users", total, len(user_events))
    return dict(user_events)


def _sessionize(events: list[dict]) -> list[dict]:
    from src.processing.sessionizer import UserSessionizer
    return UserSessionizer(
        idle_timeout_minutes=_SESSION_TIMEOUT_MINUTES
    ).create_sessions(sorted(events, key=lambda e: e["timestamp"]))


def _extract_features(sessions: list[dict]) -> list[dict]:
    from src.processing.features import FeatureEngineer
    return FeatureEngineer().extract_features(sessions)


def _post_session(record: dict) -> bool:
    """POST a feature record to /predict. Returns True on success."""
    payload = {
        "session_id": record["session_id"],
        "user_id": record["user_id"],
        "sequence": record["sequence"],
        "event_sequence": [
            e["event_type"]
            for e in record.get("events", [])
        ] or ["net_upload"],
        "seq_len": record["seq_len"],
    }
    try:
        resp = requests.post(
            f"{_API_URL}/predict",
            json=payload,
            timeout=60,
        )
        if resp.status_code == 200:
            result = resp.json()
            logger.info(
                "Session %s — c3p=%.4f ensemble=%.4f is_anomaly=%s trigger=%s",
                record["session_id"][:8],
                result.get("c3p_score", 0),
                result.get("ensemble_score", 0),
                result.get("is_anomaly"),
                result.get("trigger_source", "—"),
            )
            return True
        else:
            logger.warning(
                "POST /predict failed [%d]: %s",
                resp.status_code, resp.text[:200],
            )
            return False
    except requests.exceptions.RequestException as exc:
        logger.warning("Request error: %s", exc)
        return False


def main() -> None:
    if not _CERT_DATA_PATH:
        logger.error("CERT_DATA_PATH not set.")
        sys.exit(1)

    # ── Health check ──────────────────────────────────────────────────────────
    try:
        health = requests.get(f"{_API_URL}/health", timeout=5).json()
        logger.info("API health: %s", health)
        if not health.get("model_loaded"):
            logger.error(
                "API model not loaded — start uvicorn with MLFLOW_RUN_ID set first."
            )
            sys.exit(1)
    except requests.exceptions.RequestException as exc:
        logger.error("Cannot reach API at %s: %s", _API_URL, exc)
        sys.exit(1)

    # ── Load target users ─────────────────────────────────────────────────────
    anomalous_users, normal_users = _load_target_users()
    all_target = anomalous_users | normal_users

    # ── Stream + sessionize + extract features ────────────────────────────────
    user_events = _stream_user_events(all_target)

    posted = 0
    failed = 0
    t0 = time.time()

    for uid, events in user_events.items():
        if posted >= _MAX_SESSIONS:
            break
        try:
            sessions = _sessionize(events)
            records = _extract_features(sessions)
        except Exception as exc:
            logger.warning("Processing failed for user %s: %s", uid, exc)
            continue

        # Attach raw events to records for event_sequence extraction
        session_map = {s["session_id"]: s for s in sessions}
        for record in records:
            if posted >= _MAX_SESSIONS:
                break
            sid = record["session_id"]
            record["events"] = session_map.get(sid, {}).get("events", [])
            if _post_session(record):
                posted += 1
            else:
                failed += 1
            time.sleep(0.05)  # gentle pacing — avoid flooding the API

    runtime = time.time() - t0
    logger.info(
        "Done — posted=%d failed=%d runtime=%.1f s",
        posted, failed, runtime,
    )
    logger.info("Open http://localhost:8000/ or http://localhost:5601 to view alerts.")


if __name__ == "__main__":
    main()
