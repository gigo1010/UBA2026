"""score_parquet.py — Bridges Spark Parquet output to the FastAPI scoring API.

Polls DATA_SESSIONS_PATH for new session Parquet files written by spark_pipeline.py,
extracts feature vectors inline using FeatureEngineer, and POSTs each session
to POST /predict. Alerts are written to Elasticsearch and appear in the dashboard.

Already-processed files are recorded in SCORE_STATE_PATH so the script never
re-scores sessions across restarts.

Run inside the app container after spark_pipeline is producing sessions:
    docker-compose exec app python scripts/score_parquet.py

Environment variables:
    SCORE_API_URL           FastAPI base URL              (default: http://localhost:8000)
    SCORE_POLL_INTERVAL_S   Seconds between directory scans (default: 10)
    SCORE_REQUEST_TIMEOUT_S Per-request HTTP timeout        (default: 30)
    SCORE_BATCH_DELAY_S     Delay between consecutive POSTs (default: 0.1)
    DATA_SESSIONS_PATH      Root directory of sessions Parquet
    SCORE_STATE_PATH        Path to processed-files state   (default: /app/data/.score_parquet_state.json)
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests

sys.path.insert(0, "/app")

from src.processing.features import FeatureEngineer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("score_parquet")

# ── Config from environment ───────────────────────────────────────────────────
_API_URL: str = os.getenv("SCORE_API_URL", "http://localhost:8000")
_POLL_INTERVAL: float = float(os.getenv("SCORE_POLL_INTERVAL_S", "10"))
_REQUEST_TIMEOUT: float = float(os.getenv("SCORE_REQUEST_TIMEOUT_S", "180"))
_BATCH_DELAY: float = float(os.getenv("SCORE_BATCH_DELAY_S", "0.1"))
_SESSIONS_PATH: str = os.getenv("DATA_SESSIONS_PATH", "/app/data/sessions")
_STATE_PATH: str = os.getenv("SCORE_STATE_PATH", "/app/data/.score_parquet_state.json")


def _load_state() -> tuple[set[Path], set[str]]:
    """Load persisted seen_files and processed_ids from disk."""
    state_file = Path(_STATE_PATH)
    if not state_file.exists():
        return set(), set()
    try:
        data = json.loads(state_file.read_text())
        seen = {Path(p) for p in data.get("seen_files", [])}
        ids = set(data.get("processed_ids", []))
        logger.info("Loaded state: %d seen files, %d processed session IDs", len(seen), len(ids))
        return seen, ids
    except Exception as exc:
        logger.warning("Could not load state file — starting fresh: %s", exc)
        return set(), set()


def _save_state(seen_files: set[Path], processed_ids: set[str]) -> None:
    """Persist seen_files and processed_ids to disk."""
    try:
        Path(_STATE_PATH).write_text(json.dumps({
            "seen_files": [str(p) for p in seen_files],
            "processed_ids": list(processed_ids),
        }))
    except Exception as exc:
        logger.warning("Could not save state file: %s", exc)


def _find_session_files(base: Path) -> list[Path]:
    """Return .parquet files under base, excluding the features sub-directory.

    spark_pipeline.py writes sessions to date/user_id Hive partitions.
    Feature files live in the 'features' sub-directory and are excluded
    to avoid schema mismatch when reading the events_json column.
    """
    return [
        p for p in sorted(base.rglob("*.parquet"))
        if "features" not in p.parts
    ]


def _partition_user_id(file: Path) -> str:
    """Extract user_id from a Hive-style partition path.

    spark_pipeline.py partitions sessions by date and user_id, producing paths
    like .../date=2026-05-08/user_id=<hash>/part-0.parquet.
    Partition columns are encoded in directory names, not in the file content,
    so pd.read_parquet on a single file omits them.
    """
    match = re.search(r"user_id=([^/\\]+)", str(file))
    return match.group(1) if match else ""


def _read_parquet_sessions(file: Path) -> list[dict[str, Any]]:
    """Read a sessions Parquet file and return rows as a list of dicts.

    Restores the user_id partition column from the file path when it is absent
    from the file content (standard behaviour for Hive-partitioned Parquet).
    Returns an empty list on read errors so the poll loop can skip bad files
    without crashing (e.g. a file that Spark is still actively writing).
    """
    try:
        df = pd.read_parquet(str(file))

        # Hive partition columns are not stored inside the file — recover them
        if "user_id" not in df.columns or df["user_id"].eq("").all():
            df["user_id"] = _partition_user_id(file)

        return df.to_dict(orient="records")
    except Exception as exc:
        logger.warning("Could not read %s — will retry next poll: %s", file.name, exc)
        return []


def _build_payload(
    record: dict[str, Any],
    engineer: FeatureEngineer,
) -> dict[str, Any] | None:
    """Build the POST /predict payload from a raw sessions Parquet row.

    Deserializes events_json, runs FeatureEngineer inline, and assembles the
    PredictRequest dict expected by the FastAPI endpoint.

    Args:
        record:   One row from the sessions Parquet (must have events_json).
        engineer: Stateless FeatureEngineer; safe to share across calls.

    Returns:
        PredictRequest dict, or None if the session cannot be processed.
    """
    session_id: str = str(record.get("session_id", ""))
    user_id: str = str(record.get("user_id", ""))
    events_raw: Any = record.get("events_json", "[]")

    try:
        events: list[dict[str, Any]] = (
            json.loads(events_raw) if isinstance(events_raw, str) else list(events_raw)
        )
    except (json.JSONDecodeError, TypeError) as exc:
        logger.warning("Session %s: malformed events_json — %s", session_id[:8], exc)
        return None

    if not events:
        logger.debug("Session %s: no events, skipping", session_id[:8])
        return None

    # FeatureEngineer expects the same dict structure UserSessionizer produces
    session_dict: dict[str, Any] = {
        "session_id": session_id,
        "user_id": user_id,
        "events": events,
    }

    feature_records = engineer.extract_features([session_dict])
    if not feature_records:
        logger.warning("Session %s: feature extraction returned nothing", session_id[:8])
        return None

    feat = feature_records[0]

    # event_sequence is the ordered list of event_type strings used by C3P and LLM
    event_sequence: list[str] = [
        str(e.get("event_type", "login_success")) for e in events
    ]

    return {
        "session_id": feat["session_id"],
        "user_id": feat["user_id"],
        "sequence": feat["sequence"],
        "event_sequence": event_sequence,
        "seq_len": feat["seq_len"],
    }


def _post_session(payload: dict[str, Any]) -> bool:
    """POST one session to /predict and log the result.

    Args:
        payload: PredictRequest dict.

    Returns:
        True on HTTP 200, False on any error or non-2xx response.
    """
    try:
        resp = requests.post(
            f"{_API_URL}/predict",
            json=payload,
            timeout=_REQUEST_TIMEOUT,
        )
        if resp.status_code == 200:
            body = resp.json()
            label = "ANOMALY !" if body.get("is_anomaly") else "normal  "
            logger.info(
                "[%s]  session=%-8s  user=%-20s  c3p=%.3f  ensemble=%.3f",
                label,
                payload["session_id"][:8],
                payload["user_id"][:20],
                body.get("c3p_score", 0.0),
                body.get("ensemble_score", 0.0),
            )
            return True

        logger.warning(
            "POST /predict → HTTP %d for session %s: %s",
            resp.status_code,
            payload["session_id"][:8],
            resp.text[:200],
        )
        return False

    except requests.exceptions.Timeout:
        logger.error("Timeout scoring session %s", payload["session_id"][:8])
        return False
    except requests.exceptions.RequestException as exc:
        logger.error("Request error for session %s: %s", payload["session_id"][:8], exc)
        return False


def _warmup_ollama() -> None:
    """Send a minimal prompt to Ollama so the model is loaded before real sessions arrive.

    Mistral (4.4 GB) takes 30–90 s to load from disk on CPU. Without this warm-up
    the first 1–2 LLM calls hit the timeout and fall back to the generic explanation.
    A failed warm-up is non-fatal — scoring continues regardless.
    """
    ollama_url = os.getenv("OLLAMA_URL_INTERNAL", "http://ollama:11434")
    model = os.getenv("LLM_MODEL", "mistral")
    timeout = float(os.getenv("LLM_TIMEOUT_SECONDS", "120"))

    logger.info("Warming up Ollama model '%s' (this may take ~60s on first load) ...", model)
    try:
        resp = requests.post(
            f"{ollama_url}/api/generate",
            json={"model": model, "prompt": "Hello.", "stream": False},
            timeout=timeout,
        )
        if resp.status_code == 200:
            logger.info("Ollama warm-up complete — model is in memory")
        else:
            logger.warning("Ollama warm-up returned HTTP %d — continuing anyway", resp.status_code)
    except requests.exceptions.Timeout:
        logger.warning("Ollama warm-up timed out after %.0f s — LLM explanations may use fallback", timeout)
    except requests.exceptions.RequestException as exc:
        logger.warning("Ollama warm-up failed: %s — LLM explanations may use fallback", exc)


def _wait_for_api(max_retries: int = 12, delay: float = 5.0) -> bool:
    """Block until GET /health returns 200 or max_retries is exhausted.

    Args:
        max_retries: Maximum number of health check attempts.
        delay:       Seconds between attempts.

    Returns:
        True if the API is reachable and healthy, False otherwise.
    """
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(f"{_API_URL}/health", timeout=5.0)
            if resp.status_code == 200:
                health = resp.json()
                logger.info(
                    "API healthy at %s — model_loaded=%s  redis=%s  es=%s",
                    _API_URL,
                    health.get("model_loaded"),
                    health.get("redis"),
                    health.get("elasticsearch"),
                )
                return True
        except requests.exceptions.RequestException:
            pass
        logger.info("Waiting for API ... (%d/%d)", attempt, max_retries)
        time.sleep(delay)
    return False


def main() -> None:
    sessions_dir = Path(_SESSIONS_PATH)
    if not sessions_dir.exists():
        logger.error("Sessions directory does not exist: %s", sessions_dir)
        sys.exit(1)

    logger.info(
        "score_parquet starting — dir=%s  poll=%.0fs  api=%s",
        sessions_dir,
        _POLL_INTERVAL,
        _API_URL,
    )

    if not _wait_for_api():
        logger.error("API did not become healthy after retries — aborting")
        sys.exit(1)

    _warmup_ollama()

    engineer = FeatureEngineer()

    seen_files, processed_ids = _load_state()
    scored_total = 0

    while True:
        try:
            current_files = set(_find_session_files(sessions_dir))
            new_files = current_files - seen_files

            if new_files:
                logger.info("Found %d new Parquet file(s) to process", len(new_files))

            for file in sorted(new_files):
                rows = _read_parquet_sessions(file)
                file_scored = 0

                for row in rows:
                    sid = str(row.get("session_id", ""))

                    if sid in processed_ids:
                        continue

                    payload = _build_payload(row, engineer)
                    if payload is None:
                        processed_ids.add(sid)
                        continue

                    if _post_session(payload):
                        file_scored += 1
                        scored_total += 1

                    processed_ids.add(sid)
                    time.sleep(_BATCH_DELAY)

                if file_scored:
                    logger.info(
                        "Finished %s — scored %d session(s)  [running total: %d]",
                        file.name,
                        file_scored,
                        scored_total,
                    )

                # Mark file as seen even if all rows were skipped or errored,
                # to avoid re-reading files that produce no new sessions.
                seen_files.add(file)
                _save_state(seen_files, processed_ids)

        except KeyboardInterrupt:
            logger.info("Shutdown requested — total sessions scored: %d", scored_total)
            break
        except Exception as exc:
            logger.error("Unexpected error in poll loop: %s", exc, exc_info=True)

        time.sleep(_POLL_INTERVAL)


if __name__ == "__main__":
    main()
