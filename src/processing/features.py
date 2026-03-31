from typing import Any, Dict, List


class FeatureExtractor:
    """
    Extract basic session-level features from grouped user sessions.
    """

    def extract_features(self, sessions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        features = []

        for session in sessions:
            events = session.get("events", [])

            feature_row = {
                "session_id": session.get("session_id"),
                "user_id": session.get("user_id"),
                "session_start": session.get("session_start"),
                "session_end": session.get("session_end"),
                "event_count": len(events),
                "duration_seconds": session.get("duration_seconds", 0),
                "unique_event_types": self._count_unique_event_types(events),
            }

            features.append(feature_row)

        return features

    def _count_unique_event_types(self, events: List[Dict[str, Any]]) -> int:
        event_types = set()

        for event in events:
            event_type = event.get("event_type")
            if event_type:
                event_types.add(event_type)

        return len(event_types)