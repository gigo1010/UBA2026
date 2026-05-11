"""Alerts router — paginated, field-filtered by role."""
import logging
import os
from datetime import datetime, timezone
from typing import Any, Optional

from elasticsearch import AsyncElasticsearch
from fastapi import APIRouter, Depends, HTTPException, status

from src.api.dependencies import get_current_user
from src.api.roles import Role, filter_alert, require_role

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/alerts", tags=["alerts"])

_ES_HOST: str = os.getenv("ES_HOST_INTERNAL", os.getenv("ES_HOST_EXTERNAL", "elasticsearch"))
_ES_PORT: int = int(os.getenv("ES_PORT", "9200"))
_ES_INDEX: str = os.getenv("ES_INDEX_ALERTS", "uba-alerts")

_es = AsyncElasticsearch(f"http://{_ES_HOST}:{_ES_PORT}")


@router.get("")
async def list_alerts(
    page: int = 1,
    size: int = 50,
    is_anomaly: Optional[bool] = None,
    current_user: dict = Depends(get_current_user),
) -> dict:
    """Return paginated, field-filtered alerts from Elasticsearch."""
    query: dict[str, Any] = {"match_all": {}} if is_anomaly is None else {"term": {"is_anomaly": is_anomaly}}
    try:
        result = await _es.search(
            index=_ES_INDEX,
            body={
                "query": query,
                "from": (page - 1) * size,
                "size": size,
                "sort": [{"timestamp": "desc"}],
            },
        )
    except Exception as exc:
        logger.warning("ES list_alerts failed: %s", exc)
        return {"alerts": [], "total": 0, "page": page, "size": size}

    role = Role(current_user["role"])
    alerts = [
        filter_alert(hit["_source"], role)
        for hit in result["hits"]["hits"]
    ]
    total = result["hits"]["total"]["value"]
    return {"alerts": alerts, "total": total, "page": page, "size": size}


@router.get("/{alert_id}")
async def get_alert(
    alert_id: str,
    current_user: dict = Depends(get_current_user),
) -> dict:
    """Return a single alert by alert_id, field-filtered by role."""
    try:
        result = await _es.get(index=_ES_INDEX, id=alert_id)
        alert = result["_source"]
    except Exception:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Alert not found")

    return filter_alert(alert, Role(current_user["role"]))


@router.patch("/{alert_id}/acknowledge")
async def acknowledge(
    alert_id: str,
    current_user: dict = Depends(get_current_user),
    _: dict = Depends(require_role(Role.ANALYST_T2, Role.MANAGER)),
) -> dict:
    """Mark an alert as acknowledged. Requires ANALYST_T2 or MANAGER role."""
    try:
        await _es.update(
            index=_ES_INDEX,
            id=alert_id,
            body={
                "doc": {
                    "acknowledged": True,
                    "acknowledged_by": current_user["username"],
                    "acknowledged_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            },
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Alert not found or update failed: {exc}",
        )
    return {"message": "Alert acknowledged", "alert_id": alert_id}
