from datetime import datetime, timedelta
from typing import Any, Dict, List


class UserSessionizer:
    """
    Groups raw user events into sessions.

    Rule:
    - If the same user is inactive for more than 30 minutes,
      a new session starts.
    """

    def __init__(self, timeout_minutes: int = 30):
        self.timeout = timedelta(minutes=timeout_minutes)

    def create_sessions(self, events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Convert raw events into user sessions.

        Each event is expected to contain:
        - user_id
        - timestamp

        Returns a list of session dictionaries.
        """
        if not events:
            return []

        sorted_events = sorted(
            events,
            key=lambda event: (event["user_id"], self._to_datetime(event["timestamp"]))
        )

        sessions = []
        current_session = None
        session_counter = 0

        for event in sorted_events:
            user_id = event["user_id"]
            event_time = self._to_datetime(event["timestamp"])

            if current_session is None:
                session_counter += 1
                current_session = self._start_new_session(
                    user_id=user_id,
                    event=event,
                    event_time=event_time,
                    session_counter=session_counter,
                )
                continue

            same_user = current_session["user_id"] == user_id
            time_gap = event_time - current_session["session_end"]

            if same_user and time_gap <= self.timeout:
                current_session["session_end"] = event_time
                current_session["events"].append(event)
            else:
                sessions.append(self._finalize_session(current_session))
                session_counter += 1
                current_session = self._start_new_session(
                    user_id=user_id,
                    event=event,
                    event_time=event_time,
                    session_counter=session_counter,
                )

        if current_session is not None:
            sessions.append(self._finalize_session(current_session))

        return sessions

    def _start_new_session(
        self,
        user_id: str,
        event: Dict[str, Any],
        event_time: datetime,
        session_counter: int,
    ) -> Dict[str, Any]:
        return {
            "session_id": f"{user_id}_session_{session_counter}",
            "user_id": user_id,
            "session_start": event_time,
            "session_end": event_time,
            "events": [event],
        }

    def _finalize_session(self, session: Dict[str, Any]) -> Dict[str, Any]:
        session["event_count"] = len(session["events"])
        session["duration_seconds"] = int(
            (session["session_end"] - session["session_start"]).total_seconds()
        )
        return session

    @staticmethod
    def _to_datetime(value: Any) -> datetime:
        if isinstance(value, datetime):
            return value
        return datetime.fromisoformat(value)