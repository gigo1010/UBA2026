"""Admin router — user management and threshold updates. MANAGER only."""
import json
import logging
import os
import pathlib
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from src.api.dependencies import get_current_user
from src.api.roles import Role, require_role
from src.api.user_store import create_user, deactivate_user, list_users

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/admin", tags=["admin"])

_THRESHOLD_PATH = pathlib.Path(os.getenv("THRESHOLD_JSON_PATH", "/app/data/threshold.json"))

_manager_required = require_role(Role.MANAGER)


class CreateUserRequest(BaseModel):
    username: str
    password: str
    role: Role


class ThresholdUpdateRequest(BaseModel):
    threshold: float


@router.get("/users")
async def get_users(
    _: dict = Depends(_manager_required),
) -> list[dict]:
    """List all users (MANAGER only)."""
    return list_users()


@router.post("/users", status_code=status.HTTP_201_CREATED)
async def add_user(
    body: CreateUserRequest,
    _: dict = Depends(_manager_required),
) -> dict:
    """Create a new user (MANAGER only)."""
    try:
        return create_user(body.username, body.password, body.role.value)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Could not create user: {exc}",
        )


@router.delete("/users/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
async def remove_user(
    user_id: int,
    _: dict = Depends(_manager_required),
) -> None:
    """Deactivate a user by ID (MANAGER only)."""
    if not deactivate_user(user_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")


@router.put("/threshold")
async def update_threshold(
    body: ThresholdUpdateRequest,
    _: dict = Depends(_manager_required),
) -> dict:
    """Update the anomaly threshold in data/threshold.json (MANAGER only)."""
    if not (0.0 <= body.threshold <= 1.0):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Threshold must be between 0.0 and 1.0",
        )
    try:
        data: dict[str, Any] = {}
        if _THRESHOLD_PATH.exists():
            data = json.loads(_THRESHOLD_PATH.read_text())
        data["threshold"] = body.threshold
        _THRESHOLD_PATH.write_text(json.dumps(data, indent=2))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to update threshold: {exc}",
        )
    return {"threshold": body.threshold, "message": "Threshold updated"}
