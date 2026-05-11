"""Shared FastAPI dependencies."""
from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer

from src.api.auth import decode_token
from src.api.roles import Role
from src.api.user_store import get_user, is_token_blacklisted

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")


async def get_current_user(token: str = Depends(oauth2_scheme)) -> dict:
    """Decode JWT, verify blacklist, return user dict with role as Role enum."""
    payload = decode_token(token)  # raises 401 if invalid/expired
    jti: str = payload.get("jti", "")
    if jti and is_token_blacklisted(jti):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has been revoked",
        )
    user = get_user(payload["sub"])
    if not user or not user["active"]:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found or inactive",
        )
    user["role"] = Role(user["role"])
    user["jti"] = jti
    return user
