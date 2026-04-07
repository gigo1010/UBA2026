import logging
import os
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any

logger = logging.getLogger(__name__)


class UserSessionizer:
    """Groups raw user events into sessions based on idle timeout.

    A new session begins when the same user is idle for longer than
    SESSION_IDLE_TIMEOUT_MINUTES minutes.
    """

    def __init__(self, idle_timeout_minutes: int | None = None) -> None:
        """Initialize with idle timeout from env var or explicit parameter.

        Args:
            idle_timeout_minutes: Override the timeout. When None, reads from
                SESSION_IDLE_TIMEOUT_MINUTES env var (default 30).
        """
        timeout = idle_timeout_minutes or int(
            os.getenv("SESSION_IDLE_TIMEOUT_MINUTES", "30")
        )
        self.timeout = timedelta(minutes=timeout)
        logger.info("UserSessionizer initialized — idle timeout: %d minutes", timeout)

    def create_sessions(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Group a flat list of events into user sessions by idle timeout.

        Events may span multiple users. They are sorted by user_id then
        timestamp before processing.

        Args:
            events: Raw event dicts. Each must contain 'user_id' (str) and
                    'timestamp' (Unix epoch ms, int or str).

        Returns:
            List of session dicts conforming to the Sessionized Event schema.
        """
        if not events:
            return []

        sorted_events = sorted(
            events,
            key=lambda e: (e["user_id"], int(e["timestamp"]))
        )

        sessions: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None

        for event in sorted_events:
            user_id = event["user_id"]
            ts_ms = int(event["timestamp"])

            if current is None:
                current = self._start_session(user_id, event, ts_ms)
                continue

            same_user = current["user_id"] == user_id
            gap = timedelta(milliseconds=ts_ms - current["session_end"])

            if same_user and gap <= self.timeout:
                current["session_end"] = ts_ms
                current["events"].append(event)
            else:
                sessions.append(self._finalize(current))
                current = self._start_session(user_id, event, ts_ms)

        if current is not None:
            sessions.append(self._finalize(current))

        logger.info(
            "Sessionized %d events → %d sessions", len(events), len(sessions)
        )
        return sessions

    @staticmethod
    def _start_session(
        user_id: str, event: dict[str, Any], ts_ms: int
    ) -> dict[str, Any]:
        return {
            "session_id": str(uuid.uuid4()),
            "user_id": user_id,
            "session_start": ts_ms,
            "session_end": ts_ms,
            "events": [event],
        }

    @staticmethod
    def _finalize(session: dict[str, Any]) -> dict[str, Any]:
        """Compute derived fields and complete the session dict.

        Args:
            session: In-progress session dict built by create_sessions.

        Returns:
            Completed session conforming to the Sessionized Event schema.
        """
        start_ms: int = session["session_start"]
        end_ms: int = session["session_end"]
        events: list[dict[str, Any]] = session["events"]

        session["session_duration_s"] = (end_ms - start_ms) / 1000.0
        session["total_events"] = len(events)
        session["unique_event_types"] = len(
            {e.get("event_type") for e in events if e.get("event_type")}
        )
        session["date"] = datetime.fromtimestamp(
            start_ms / 1000.0, tz=timezone.utc
        ).strftime("%Y-%m-%d")

        return session
