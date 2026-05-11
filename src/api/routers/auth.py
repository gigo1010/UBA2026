"""Authentication router — login, logout, me."""
import logging
from datetime import datetime, timezone, timedelta

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm

from src.api.auth import (
    EXPIRE_MIN,
    create_access_token,
    decode_token,
    verify_password,
)
from src.api.dependencies import get_current_user, oauth2_scheme
from src.api.user_store import blacklist_token, get_user

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/login")
async def login(form: OAuth2PasswordRequestForm = Depends()) -> dict:
    """Authenticate and return a JWT bearer token."""
    user = get_user(form.username)
    if not user or not user["active"] or not verify_password(form.password, user["hashed_password"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = create_access_token(sub=user["username"], role=user["role"])
    logger.info("User %s logged in (role=%s)", user["username"], user["role"])
    return {"access_token": token, "token_type": "bearer"}


@router.post("/logout")
async def logout(
    current_user: dict = Depends(get_current_user),
    token: str = Depends(oauth2_scheme),
) -> dict:
    """Revoke the current JWT by adding its jti to the blacklist."""
    payload = decode_token(token)
    jti = payload.get("jti", "")
    exp = payload.get("exp")
    expires_at = (
        datetime.fromtimestamp(exp, tz=timezone.utc)
        if exp
        else datetime.now(timezone.utc) + timedelta(minutes=EXPIRE_MIN)
    )
    if jti:
        blacklist_token(jti, expires_at)
    logger.info("User %s logged out", current_user["username"])
    return {"message": "Logged out successfully"}


@router.get("/me")
async def me(current_user: dict = Depends(get_current_user)) -> dict:
    """Return the current user's username and role."""
    return {"username": current_user["username"], "role": current_user["role"]}
