"""RBAC tests — 13 cases covering auth, field filtering, and role enforcement."""
import json
import os
import pytest
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

# ── 5 synthetic alert dicts used across tests ─────────────────────────────────
SAMPLE_ALERTS = [
    {
        "alert_id":        f"alert-{i}",
        "session_id":      f"sess-{i}",
        "user_id":         f"u_user{i}",
        "timestamp":       "2026-05-01T10:00:00Z",
        "lstm_score":      0.9,
        "c3p_score":       0.87,
        "ensemble_score":  0.88,
        "threshold":       0.65,
        "is_anomaly":      True,
        "trigger_source":  "c3p",
        "top_events":      ["net_upload", "file_read"],
        "explanation":     "Anomalous pattern detected.",
        "shap_attribution": {"f_0_0": 0.3},
    }
    for i in range(5)
]


@pytest.fixture(autouse=True)
def _patch_load_models():
    """Prevent model loading during tests."""
    # Stub out heavy optional deps that main.py imports at module level.
    # These are only absent locally; inside the Docker app container they are
    # all installed.  We mock them here so tests can run without a full env.
    import sys
    _stubs = {}
    for mod in [
        "mlflow", "mlflow.artifacts", "mlflow.pytorch",
        "torch", "pyarrow", "pyarrow.dataset",
        "src.models.anomaly_scorer",
        "src.models.c3p_miner",
        "src.models.ensemble",
        "src.models.llm_explainer",
        "src.models.lstm_autoencoder",
        "src.models.shap_explainer",
        "elasticsearch",
    ]:
        if mod not in sys.modules:
            _stubs[mod] = MagicMock()
            sys.modules[mod] = _stubs[mod]

    import src.api.main  # now safe to import
    with patch("src.api.main._load_models"):
        yield

    # Remove only the stubs we injected (leave real modules untouched)
    for mod, stub in _stubs.items():
        if sys.modules.get(mod) is stub:
            del sys.modules[mod]


@pytest.fixture()
def tmp_db(tmp_path):
    """Isolated SQLite DB for each test."""
    db_file = str(tmp_path / "test_users.db")
    with patch.dict(os.environ, {"USER_DB_PATH": db_file}):
        from src.api import user_store
        # Patch _DB_PATH in the module
        with patch.object(user_store, "_DB_PATH", db_file):
            user_store.init_db()
            yield db_file


@pytest.fixture()
def client(tmp_db):
    from src.api.main import app
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def _login(client, username: str, password: str) -> str:
    r = client.post(
        "/auth/login",
        data={"username": username, "password": password},
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert r.status_code == 200, f"Login failed: {r.text}"
    return r.json()["access_token"]


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def _mock_es_search(alerts=None):
    """Return an AsyncMock for ES that yields the given alerts."""
    alerts = alerts or SAMPLE_ALERTS
    m = AsyncMock()
    m.search.return_value = {
        "hits": {
            "hits": [{"_source": a} for a in alerts],
            "total": {"value": len(alerts)},
        }
    }
    m.get.return_value = {"_source": alerts[0]}
    m.update = AsyncMock(return_value={"result": "updated"})
    return m


# ─── 1. Valid login ────────────────────────────────────────────────────────────
def test_login_valid_credentials(client):
    r = client.post(
        "/auth/login",
        data={"username": "manager_demo", "password": "M4nDemo!"},
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert r.status_code == 200
    assert "access_token" in r.json()


# ─── 2. Invalid login ─────────────────────────────────────────────────────────
def test_login_invalid_credentials(client):
    r = client.post(
        "/auth/login",
        data={"username": "manager_demo", "password": "wrongpassword"},
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert r.status_code == 401


# ─── 3. No token → 401 ───────────────────────────────────────────────────────
def test_protected_endpoint_no_token(client):
    with patch("src.api.routers.alerts._es", _mock_es_search()):
        r = client.get("/alerts")
    assert r.status_code == 401


# ─── 4. T1: user_id absent ───────────────────────────────────────────────────
def test_analyst_t1_no_user_id(client):
    token = _login(client, "analyst1_demo", "An1Demo!")
    with patch("src.api.routers.alerts._es", _mock_es_search()):
        r = client.get("/alerts", headers=_auth(token))
    assert r.status_code == 200
    for alert in r.json()["alerts"]:
        assert "user_id" not in alert


# ─── 5. T1: ensemble_score absent ────────────────────────────────────────────
def test_analyst_t1_no_scores(client):
    token = _login(client, "analyst1_demo", "An1Demo!")
    with patch("src.api.routers.alerts._es", _mock_es_search()):
        r = client.get("/alerts", headers=_auth(token))
    assert r.status_code == 200
    for alert in r.json()["alerts"]:
        assert "ensemble_score" not in alert
        assert "lstm_score" not in alert
        assert "c3p_score" not in alert


# ─── 6. T2: user_id present ──────────────────────────────────────────────────
def test_analyst_t2_sees_user_id(client):
    token = _login(client, "analyst2_demo", "An2Demo!")
    with patch("src.api.routers.alerts._es", _mock_es_search()):
        r = client.get("/alerts", headers=_auth(token))
    assert r.status_code == 200
    assert len(r.json()["alerts"]) > 0
    assert "user_id" in r.json()["alerts"][0]


# ─── 7. CISO: session_id absent ──────────────────────────────────────────────
def test_ciso_no_session_id(client):
    token = _login(client, "ciso_demo", "Cis0Demo!")
    with patch("src.api.routers.alerts._es", _mock_es_search()):
        r = client.get("/alerts", headers=_auth(token))
    assert r.status_code == 200
    for alert in r.json()["alerts"]:
        assert "session_id" not in alert


# ─── 8. MANAGER: all fields present ──────────────────────────────────────────
def test_manager_full_fields(client):
    token = _login(client, "manager_demo", "M4nDemo!")
    with patch("src.api.routers.alerts._es", _mock_es_search()):
        r = client.get("/alerts", headers=_auth(token))
    assert r.status_code == 200
    alert = r.json()["alerts"][0]
    for field in ["alert_id", "session_id", "user_id", "ensemble_score", "c3p_score",
                  "lstm_score", "is_anomaly", "trigger_source", "explanation"]:
        assert field in alert, f"Missing field: {field}"


# ─── 9. T1 cannot acknowledge ────────────────────────────────────────────────
def test_t1_cannot_acknowledge(client):
    token = _login(client, "analyst1_demo", "An1Demo!")
    with patch("src.api.routers.alerts._es", _mock_es_search()):
        r = client.patch("/alerts/alert-0/acknowledge", headers=_auth(token))
    assert r.status_code == 403


# ─── 10. T1 cannot access admin ──────────────────────────────────────────────
def test_t1_cannot_access_admin(client):
    token = _login(client, "analyst1_demo", "An1Demo!")
    r = client.get("/admin/users", headers=_auth(token))
    assert r.status_code == 403


# ─── 11. MANAGER can create user ─────────────────────────────────────────────
def test_manager_can_create_user(client):
    token = _login(client, "manager_demo", "M4nDemo!")
    r = client.post(
        "/admin/users",
        json={"username": "newuser_test", "password": "TestPass1!", "role": "ANALYST_T1"},
        headers=_auth(token),
    )
    assert r.status_code == 201
    assert r.json()["username"] == "newuser_test"


# ─── 12. Expired token rejected ──────────────────────────────────────────────
def test_expired_token_rejected(client):
    from src.api.auth import SECRET_KEY, ALGORITHM
    from jose import jwt
    expired_payload = {
        "sub": "manager_demo",
        "role": "MANAGER",
        "exp": datetime.now(timezone.utc) - timedelta(hours=1),
        "jti": "expired-jti-123",
    }
    expired_token = jwt.encode(expired_payload, SECRET_KEY, algorithm=ALGORITHM)
    with patch("src.api.routers.alerts._es", _mock_es_search()):
        r = client.get("/alerts", headers=_auth(expired_token))
    assert r.status_code == 401


# ─── 13. Logout blacklists token ─────────────────────────────────────────────
def test_logout_blacklists_token(client):
    token = _login(client, "analyst2_demo", "An2Demo!")
    # Logout
    r = client.post("/auth/logout", headers=_auth(token))
    assert r.status_code == 200
    # Same token should now be rejected
    with patch("src.api.routers.alerts._es", _mock_es_search()):
        r2 = client.get("/alerts", headers=_auth(token))
    assert r2.status_code == 401
