"""SQLite-backed user store. Uses Python built-in sqlite3 — no SQLAlchemy."""
import logging
import os
import sqlite3
from datetime import datetime
from typing import Optional

logger = logging.getLogger(__name__)

_DB_PATH: str = os.getenv("USER_DB_PATH", "/app/data/users.db")

_DEMO_USERS: list[tuple[str, str, str]] = [
    ("ciso_demo",     "Cis0Demo!",  "CISO"),
    ("manager_demo",  "M4nDemo!",   "MANAGER"),
    ("analyst2_demo", "An2Demo!",   "ANALYST_T2"),
    ("analyst1_demo", "An1Demo!",   "ANALYST_T1"),
]


def _conn() -> sqlite3.Connection:
    con = sqlite3.connect(_DB_PATH)
    con.row_factory = sqlite3.Row
    return con


def init_db() -> None:
    """Create tables and seed demo users on first run."""
    from src.api.auth import hash_password  # deferred to avoid import-time bcrypt cost
    with _conn() as con:
        con.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id               INTEGER PRIMARY KEY AUTOINCREMENT,
                username         TEXT    UNIQUE NOT NULL,
                hashed_password  TEXT    NOT NULL,
                role             TEXT    NOT NULL,
                active           INTEGER NOT NULL DEFAULT 1
            )
        """)
        con.execute("""
            CREATE TABLE IF NOT EXISTS token_blacklist (
                jti        TEXT PRIMARY KEY,
                expires_at TEXT NOT NULL
            )
        """)
        for username, password, role in _DEMO_USERS:
            con.execute(
                "INSERT OR IGNORE INTO users (username, hashed_password, role) VALUES (?, ?, ?)",
                (username, hash_password(password), role),
            )
    logger.info("User database ready at %s", _DB_PATH)


def get_user(username: str) -> Optional[dict]:
    with _conn() as con:
        row = con.execute(
            "SELECT id, username, hashed_password, role, active FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    if row is None:
        return None
    return dict(row)


def blacklist_token(jti: str, expires_at: datetime) -> None:
    with _conn() as con:
        con.execute(
            "INSERT OR IGNORE INTO token_blacklist (jti, expires_at) VALUES (?, ?)",
            (jti, expires_at.isoformat()),
        )


def is_token_blacklisted(jti: str) -> bool:
    with _conn() as con:
        row = con.execute(
            "SELECT 1 FROM token_blacklist WHERE jti = ?", (jti,)
        ).fetchone()
    return row is not None


def create_user(username: str, password: str, role: str) -> dict:
    from src.api.auth import hash_password
    with _conn() as con:
        cur = con.execute(
            "INSERT INTO users (username, hashed_password, role) VALUES (?, ?, ?)",
            (username, hash_password(password), role),
        )
    return {"id": cur.lastrowid, "username": username, "role": role, "active": True}


def list_users() -> list[dict]:
    with _conn() as con:
        rows = con.execute(
            "SELECT id, username, role, active FROM users ORDER BY id"
        ).fetchall()
    return [dict(r) for r in rows]


def deactivate_user(user_id: int) -> bool:
    with _conn() as con:
        cur = con.execute("UPDATE users SET active = 0 WHERE id = ?", (user_id,))
    return cur.rowcount > 0
