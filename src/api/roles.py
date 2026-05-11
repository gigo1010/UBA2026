"""Role definitions and field-level access control."""
from enum import Enum
from typing import Any

from fastapi import Depends, HTTPException, status


class Role(str, Enum):
    CISO       = "CISO"
    MANAGER    = "MANAGER"
    ANALYST_T2 = "ANALYST_T2"
    ANALYST_T1 = "ANALYST_T1"


ROLE_FIELDS: dict[Role, set[str]] = {
    Role.CISO: {
        "timestamp", "is_anomaly", "explanation",
    },
    Role.MANAGER: {
        "alert_id", "session_id", "user_id", "timestamp",
        "ensemble_score", "c3p_score", "lstm_score", "threshold",
        "is_anomaly", "top_events", "explanation",
        "shap_attribution", "trigger_source",
    },
    Role.ANALYST_T2: {
        "alert_id", "session_id", "user_id", "timestamp",
        "ensemble_score", "c3p_score", "lstm_score",
        "is_anomaly", "top_events", "explanation",
        "shap_attribution", "trigger_source",
    },
    Role.ANALYST_T1: {
        "alert_id", "session_id", "timestamp",
        "is_anomaly", "top_events", "explanation",
    },
}


def filter_alert(alert: dict[str, Any], role: Role) -> dict[str, Any]:
    """Return only the fields the role is allowed to see."""
    allowed = ROLE_FIELDS[role]
    return {k: v for k, v in alert.items() if k in allowed}


def require_role(*allowed_roles: Role):
    """FastAPI dependency factory — raises 403 if caller's role is not allowed."""
    from src.api.dependencies import get_current_user  # deferred to break circular import

    async def _check(current_user: dict = Depends(get_current_user)) -> dict:
        if Role(current_user["role"]) not in allowed_roles:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Insufficient permissions",
            )
        return current_user

    return _check
