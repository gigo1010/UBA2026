"""Dashboard setup script — Task 6.3.

Creates the Kibana data view for the ``uba-alerts`` Elasticsearch index
and imports the UBA Grafana dashboard with a Prometheus datasource.

Run once after ``docker-compose up`` with all services healthy:

    python scripts/setup_dashboards.py

Or from inside the app container:

    docker-compose exec app python scripts/setup_dashboards.py

Idempotent — safe to run multiple times.  Existing objects are updated,
not duplicated.

Environment variables (all have sensible defaults for local dev):
    KIBANA_HOST         — Kibana base URL (default: http://localhost:5601)
    GRAFANA_HOST        — Grafana base URL (default: http://localhost:3000)
    GRAFANA_USER        — Grafana admin username (default: admin)
    GRAFANA_PASSWORD    — Grafana admin password (default: admin)
    ES_INDEX_ALERTS     — Elasticsearch index name (default: uba-alerts)
    PROMETHEUS_URL      — Prometheus URL visible to Grafana container
                          (default: http://prometheus:9090)
"""

import json
import logging
import os
import pathlib
import sys
import time
from typing import Any

import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger("setup_dashboards")

# ── Configuration ─────────────────────────────────────────────────────────────

_KIBANA_HOST: str = os.getenv("KIBANA_HOST", "http://localhost:5601")
_GRAFANA_HOST: str = os.getenv("GRAFANA_HOST", "http://localhost:3000")
_GRAFANA_USER: str = os.getenv("GRAFANA_USER", "admin")
_GRAFANA_PASSWORD: str = os.getenv("GRAFANA_PASSWORD", "admin")
_ES_INDEX: str = os.getenv("ES_INDEX_ALERTS", "uba-alerts")
_PROMETHEUS_URL: str = os.getenv("PROMETHEUS_URL", "http://prometheus:9090")

_DASHBOARD_JSON_PATH: pathlib.Path = (
    pathlib.Path(__file__).parent.parent
    / "config"
    / "grafana"
    / "dashboards"
    / "uba_alerts.json"
)

_REQUEST_TIMEOUT: int = 10  # seconds
_RETRY_ATTEMPTS: int = 3
_RETRY_DELAY: float = 2.0  # seconds between retries


# ── HTTP helpers ──────────────────────────────────────────────────────────────


def _post(url: str, payload: dict[str, Any], auth: tuple | None = None) -> requests.Response:
    """POST JSON with retries."""
    for attempt in range(1, _RETRY_ATTEMPTS + 1):
        try:
            resp = requests.post(
                url,
                json=payload,
                auth=auth,
                headers={"Content-Type": "application/json", "kbn-xsrf": "true"},
                timeout=_REQUEST_TIMEOUT,
            )
            return resp
        except requests.exceptions.ConnectionError as exc:
            if attempt == _RETRY_ATTEMPTS:
                raise
            logger.warning("Connection failed (attempt %d/%d): %s", attempt, _RETRY_ATTEMPTS, exc)
            time.sleep(_RETRY_DELAY)
    raise RuntimeError("Unreachable")  # pragma: no cover


def _get(url: str, auth: tuple | None = None) -> requests.Response:
    """GET with retries."""
    for attempt in range(1, _RETRY_ATTEMPTS + 1):
        try:
            resp = requests.get(
                url,
                auth=auth,
                headers={"kbn-xsrf": "true"},
                timeout=_REQUEST_TIMEOUT,
            )
            return resp
        except requests.exceptions.ConnectionError as exc:
            if attempt == _RETRY_ATTEMPTS:
                raise
            logger.warning("Connection failed (attempt %d/%d): %s", attempt, _RETRY_ATTEMPTS, exc)
            time.sleep(_RETRY_DELAY)
    raise RuntimeError("Unreachable")  # pragma: no cover


def _service_reachable(url: str) -> bool:
    """Return True if the service responds to a GET on its root URL."""
    try:
        resp = requests.get(url, timeout=_REQUEST_TIMEOUT)
        return resp.status_code < 500
    except requests.exceptions.RequestException:
        return False


# ── Kibana setup ──────────────────────────────────────────────────────────────


def setup_kibana_data_view() -> bool:
    """Create (or update) the Kibana data view for the uba-alerts index.

    Uses the Kibana Saved Objects API (v8):
        POST /api/data_views/data_view

    Returns:
        True on success, False on failure.
    """
    logger.info("Checking Kibana at %s …", _KIBANA_HOST)
    if not _service_reachable(_KIBANA_HOST):
        logger.error(
            "Kibana is not reachable at %s. "
            "Make sure the kibana container is running.",
            _KIBANA_HOST,
        )
        return False

    # Check if a data view for this index already exists
    check_url = f"{_KIBANA_HOST}/api/data_views"
    try:
        resp = _get(check_url)
        if resp.status_code == 200:
            existing = resp.json().get("data_view", [])
            for dv in existing:
                if dv.get("title", "") == f"{_ES_INDEX}*":
                    logger.info(
                        "Kibana data view for '%s*' already exists (id=%s) — skipping create",
                        _ES_INDEX, dv.get("id"),
                    )
                    return True
    except Exception as exc:
        logger.warning("Could not list existing data views: %s", exc)

    # Create the data view
    payload = {
        "data_view": {
            "title": f"{_ES_INDEX}*",
            "name": "UBA Alerts",
            "timeFieldName": "timestamp",
        }
    }
    create_url = f"{_KIBANA_HOST}/api/data_views/data_view"

    try:
        resp = _post(create_url, payload)
    except requests.exceptions.ConnectionError as exc:
        logger.error("Failed to connect to Kibana: %s", exc)
        return False

    if resp.status_code in (200, 201):
        dv_id = resp.json().get("data_view", {}).get("id", "<unknown>")
        logger.info("Kibana data view created — id=%s  title=%s*", dv_id, _ES_INDEX)
        return True

    logger.error(
        "Kibana data view creation failed: HTTP %d — %s",
        resp.status_code, resp.text[:300],
    )
    return False


# ── Grafana setup ─────────────────────────────────────────────────────────────


def _ensure_prometheus_datasource() -> str | None:
    """Create (or find) the Prometheus datasource in Grafana.

    Returns:
        Datasource UID string, or None on failure.
    """
    auth = (_GRAFANA_USER, _GRAFANA_PASSWORD)
    ds_url = f"{_GRAFANA_HOST}/api/datasources"

    # Check for existing datasource
    try:
        resp = _get(ds_url, auth=auth)
        if resp.status_code == 200:
            for ds in resp.json():
                if ds.get("type") == "prometheus":
                    logger.info(
                        "Prometheus datasource already exists in Grafana (uid=%s)",
                        ds.get("uid"),
                    )
                    return ds.get("uid")
    except Exception as exc:
        logger.warning("Could not list Grafana datasources: %s", exc)

    # Create datasource
    payload = {
        "name": "Prometheus",
        "type": "prometheus",
        "url": _PROMETHEUS_URL,
        "access": "proxy",
        "isDefault": True,
        "jsonData": {
            "timeInterval": "15s",
            "httpMethod": "POST",
        },
    }
    try:
        resp = _post(ds_url, payload, auth=auth)
    except requests.exceptions.ConnectionError as exc:
        logger.error("Failed to connect to Grafana: %s", exc)
        return None

    if resp.status_code in (200, 201):
        uid = resp.json().get("datasource", {}).get("uid") or resp.json().get("uid")
        logger.info("Prometheus datasource created in Grafana (uid=%s)", uid)
        return uid

    logger.error(
        "Failed to create Prometheus datasource: HTTP %d — %s",
        resp.status_code, resp.text[:300],
    )
    return None


def setup_grafana_dashboard() -> bool:
    """Import the UBA dashboard JSON into Grafana.

    Returns:
        True on success, False on failure.
    """
    logger.info("Checking Grafana at %s …", _GRAFANA_HOST)
    if not _service_reachable(_GRAFANA_HOST):
        logger.error(
            "Grafana is not reachable at %s. "
            "Make sure the grafana container is running.",
            _GRAFANA_HOST,
        )
        return False

    auth = (_GRAFANA_USER, _GRAFANA_PASSWORD)

    # Ensure Prometheus datasource exists
    ds_uid = _ensure_prometheus_datasource()
    if ds_uid is None:
        logger.error("Cannot proceed without a Prometheus datasource.")
        return False

    # Load dashboard JSON
    if not _DASHBOARD_JSON_PATH.exists():
        logger.error("Dashboard JSON not found at %s", _DASHBOARD_JSON_PATH)
        return False

    dashboard_json: dict[str, Any] = json.loads(_DASHBOARD_JSON_PATH.read_text(encoding="utf-8"))

    # Substitute the datasource UID into __inputs references
    for inp in dashboard_json.get("__inputs", []):
        if inp.get("name") == "DS_PROMETHEUS":
            inp["value"] = ds_uid

    # Grafana import API expects a wrapper object
    payload = {
        "dashboard": dashboard_json,
        "overwrite": True,
        "inputs": [
            {
                "name": "DS_PROMETHEUS",
                "type": "datasource",
                "pluginId": "prometheus",
                "value": ds_uid,
            }
        ],
        "folderId": 0,
    }

    import_url = f"{_GRAFANA_HOST}/api/dashboards/import"
    try:
        resp = _post(import_url, payload, auth=auth)
    except requests.exceptions.ConnectionError as exc:
        logger.error("Failed to import dashboard: %s", exc)
        return False

    if resp.status_code in (200, 201):
        result = resp.json()
        dashboard_url = f"{_GRAFANA_HOST}{result.get('importedUrl', '')}"
        logger.info("Grafana dashboard imported — %s", dashboard_url)
        return True

    logger.error(
        "Grafana dashboard import failed: HTTP %d — %s",
        resp.status_code, resp.text[:300],
    )
    return False


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> int:
    """Run both setup steps.

    Returns:
        0 if both succeeded (or services unavailable → graceful skip), 1 otherwise.
    """
    print()
    print("=" * 60)
    print("  UBA Dashboard Setup — Phase 6.3")
    print("=" * 60)

    kibana_ok = setup_kibana_data_view()
    grafana_ok = setup_grafana_dashboard()

    print()
    print("=" * 60)
    print(f"  Kibana data view  : {'OK' if kibana_ok  else 'FAILED'}")
    print(f"  Grafana dashboard : {'OK' if grafana_ok else 'FAILED'}")
    print("=" * 60)
    print()

    if kibana_ok:
        print(f"  Kibana Discover   → {_KIBANA_HOST}/app/discover")
        print(f"  Kibana Dashboard  → {_KIBANA_HOST}/app/dashboards")
    if grafana_ok:
        print(f"  Grafana Dashboard → {_GRAFANA_HOST}/d/uba-insider-threat-v1")
    print()

    return 0 if (kibana_ok and grafana_ok) else 1


if __name__ == "__main__":
    sys.exit(main())
