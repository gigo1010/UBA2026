import logging
import math
from typing import Any

logger = logging.getLogger(__name__)

# ── Fixed vocabulary — 8 event types, order defines the encoded integer ──────
EVENT_TYPE_ENCODING: dict[str, int] = {
    "login_success": 0,
    "login_fail":    1,
    "file_read":     2,
    "file_write":    3,
    "file_delete":   4,
    "net_connect":   5,
    "net_upload":    6,
    "process_exec":  7,
}

# Base resource sensitivity score per event type (0.0–1.0)
_SENSITIVITY_BY_TYPE: dict[str, float] = {
    "login_success": 0.1,
    "login_fail":    0.5,
    "file_read":     0.4,
    "file_write":    0.7,
    "file_delete":   0.9,
    "net_connect":   0.3,
    "net_upload":    0.8,
    "process_exec":  0.6,
}

# Resource path/name keywords that push sensitivity toward 1.0
_HIGH_SENSITIVITY_KEYWORDS: frozenset[str] = frozenset([
    "password", "passwd", "secret", "private",
    "credential", "admin", "root", "shadow", "key",
])

# Normalization cap for byte counts (100 MB)
_MAX_BYTES: float = 100_000_000.0


class FeatureEngineer:
    """Extracts per-event 5-feature sequences from sessionized event data.

    Each event in a session is mapped to a 5-dimensional feature vector:
        [0] event_type_encoded   — int, label-encoded 0–7
        [1] time_delta_s         — float, seconds since the previous event
        [2] hour_of_day          — int, 0–23 (UTC)
        [3] resource_sensitivity — float, 0.0–1.0
        [4] bytes_normalized     — float, 0.0–1.0 (log1p-scaled)

    The full session produces a sequence of shape [seq_len, 5].
    """

    def extract_features(
        self, sessions: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Extract feature sequences from a list of sessionized sessions.

        Args:
            sessions: Output of UserSessionizer.create_sessions().

        Returns:
            List of feature dicts conforming to the Feature Vector schema:
            {session_id, user_id, sequence: [[f0..f4], ...], seq_len, label}.
        """
        records: list[dict[str, Any]] = []

        for session in sessions:
            record = self._extract_session(session)
            if record is not None:
                records.append(record)

        logger.info(
            "Feature extraction: %d/%d sessions produced records",
            len(records), len(sessions)
        )
        return records

    def _extract_session(
        self, session: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Build the feature record for a single session.

        Args:
            session: A single Sessionized Event dict.

        Returns:
            Feature Vector dict, or None if the session has no events.
        """
        events: list[dict[str, Any]] = session.get("events", [])
        if not events:
            logger.warning(
                "Session %s has no events — skipping", session.get("session_id")
            )
            return None

        sequence: list[list[float]] = []
        prev_ts_ms: int | None = None

        for event in events:
            ts_ms = int(event.get("timestamp", 0))
            event_type = str(event.get("event_type", "login_success"))
            resource = str(event.get("resource", ""))
            metadata: dict[str, Any] = event.get("metadata") or {}

            vec: list[float] = [
                float(EVENT_TYPE_ENCODING.get(event_type, 0)),
                self._time_delta_s(ts_ms, prev_ts_ms),
                float((ts_ms // 3_600_000) % 24),
                self._resource_sensitivity(event_type, resource),
                self._bytes_normalized(metadata.get("bytes", 0)),
            ]
            sequence.append(vec)
            prev_ts_ms = ts_ms

        return {
            "session_id": session["session_id"],
            "user_id": session["user_id"],
            "sequence": sequence,
            "seq_len": len(sequence),
            "label": None,
        }

    @staticmethod
    def _time_delta_s(ts_ms: int, prev_ts_ms: int | None) -> float:
        """Compute seconds elapsed since the previous event.

        Args:
            ts_ms: Current event timestamp in epoch milliseconds.
            prev_ts_ms: Previous event timestamp in epoch ms, or None for
                        the first event in the session.

        Returns:
            Elapsed seconds (0.0 for the first event).
        """
        if prev_ts_ms is None:
            return 0.0
        return max(0.0, (ts_ms - prev_ts_ms) / 1000.0)

    @staticmethod
    def _resource_sensitivity(event_type: str, resource: str) -> float:
        """Estimate resource sensitivity from event type and resource string.

        Base score is derived from the event type. If the resource contains
        a high-sensitivity keyword (e.g., 'password', 'secret'), the score
        is blended upward toward 1.0.

        Args:
            event_type: One of the 8 canonical event type strings.
            resource: File path, hostname, URL, or PC name.

        Returns:
            Sensitivity score in [0.0, 1.0].
        """
        base = _SENSITIVITY_BY_TYPE.get(event_type, 0.5)
        if any(kw in resource.lower() for kw in _HIGH_SENSITIVITY_KEYWORDS):
            return min(1.0, base + (1.0 - base) * 0.5)
        return base

    @staticmethod
    def _bytes_normalized(raw_bytes: Any) -> float:
        """Normalize a byte count to [0.0, 1.0] using log1p scaling.

        Uses log1p(bytes) / log1p(100 MB) so that a 100 MB transfer maps
        to ≈1.0. Values beyond 100 MB are clipped to 1.0.

        Args:
            raw_bytes: Raw byte count. Non-numeric values are treated as 0.

        Returns:
            Normalized value in [0.0, 1.0].
        """
        try:
            b = float(raw_bytes)
        except (TypeError, ValueError):
            return 0.0

        if b <= 0:
            return 0.0

        return min(1.0, math.log1p(b) / math.log1p(_MAX_BYTES))
