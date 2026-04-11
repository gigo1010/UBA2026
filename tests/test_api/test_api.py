"""Tests for src/api/main.py — TEST 5.1

Covers:
- POST /predict: 503 when model not loaded
- POST /predict: successful scoring returns correct PredictResponse schema
- POST /predict: normal session (is_anomaly=False) — SHAP/LLM not invoked
- POST /predict: anomalous session (is_anomaly=True) — SHAP/LLM invoked post-hoc
- POST /predict: C3P scoring failure falls back to 0.0 without crashing
- POST /predict: invalid payload → 422
- GET /health: all services up → status "ok"
- GET /health: partial degradation → status "degraded"
- GET /sessions/{id}: session found returns correct SessionResponse
- GET /sessions/{id}: unknown session_id → 404
- GET /sessions/{id}: Parquet read error → 404
- GET /alerts: ES unavailable returns empty list
- GET /alerts: ES available returns alert list; size capped at 500
- GET /: HTML dashboard returns 200 with text/html content

No running Docker services required — all external dependencies mocked.
"""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from fastapi.testclient import TestClient

import src.api.main as api_module
from src.api.main import app


# ── Helpers & shared payload ──────────────────────────────────────────────────

_VALID_PAYLOAD: dict[str, Any] = {
    "session_id": "sess-abc-123",
    "user_id": "u_a3f9b2",
    "sequence": [[float(i % 5)] * 5 for i in range(10)],
    "event_sequence": ["login_success", "file_read", "net_upload"],
    "seq_len": 10,
}


def _build_state(
    *,
    model_loaded: bool = True,
    is_anomaly: bool = False,
    lstm_score: float = 0.2,
    c3p_score: float = 0.1,
    ensemble_score: float = 0.24,
    threshold: float = 0.65,
    c3p_raises: bool = False,
    es: Any = None,
) -> dict[str, Any]:
    """Return a fully mocked _state dict for inject-free endpoint testing."""
    model = MagicMock()
    model.reconstruction_error.return_value = torch.tensor(0.05)

    scorer = MagicMock()
    scorer.score.return_value = lstm_score

    c3p = MagicMock()
    if c3p_raises:
        c3p.score_session.side_effect = RuntimeError("Redis unavailable")
    else:
        c3p.score_session.return_value = c3p_score

    ensemble = MagicMock()
    ensemble.score.return_value = {
        "ensemble_score": ensemble_score,
        "is_anomaly": is_anomaly,
        "threshold": threshold,
    }

    shap = MagicMock()
    shap.explain.return_value = {
        "time_delta_s": 0.45,
        "event_type_enc": 0.30,
        "hour_of_day": 0.15,
        "bytes_norm": 0.07,
        "resource_risk": 0.03,
    }

    llm = MagicMock()
    llm.explain.return_value = "Anomalous upload pattern detected after hours."

    return {
        "model": model,
        "scorer": scorer,
        "c3p": c3p,
        "ensemble": ensemble,
        "shap": shap,
        "llm": llm,
        "es": es,
        "model_loaded": model_loaded,
    }


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def client() -> TestClient:
    """TestClient with _load_models patched to a no-op; _state reset after use."""
    saved = dict(api_module._state)
    api_module._state.update({
        "model": None,
        "scorer": None,
        "c3p": None,
        "ensemble": None,
        "shap": None,
        "llm": None,
        "es": None,
        "model_loaded": False,
    })
    with patch.object(api_module, "_load_models", return_value=None):
        with TestClient(app) as c:
            yield c
    api_module._state.update(saved)


# ── POST /predict — model not loaded ─────────────────────────────────────────

class TestPredictModelNotLoaded:
    """503 is returned immediately when no model is in _state."""

    def test_returns_503(self, client: TestClient) -> None:
        resp = client.post("/predict", json=_VALID_PAYLOAD)
        assert resp.status_code == 503

    def test_503_detail_mentions_mlflow_run_id(self, client: TestClient) -> None:
        resp = client.post("/predict", json=_VALID_PAYLOAD)
        assert "MLFLOW_RUN_ID" in resp.json()["detail"]


# ── POST /predict — normal session (is_anomaly=False) ────────────────────────

class TestPredictNormalSession:
    """Successful scoring path for a non-anomalous session."""

    @pytest.fixture(autouse=True)
    def _inject_normal_state(self, client: TestClient) -> None:
        api_module._state.update(_build_state(
            is_anomaly=False,
            lstm_score=0.2,
            c3p_score=0.1,
            ensemble_score=0.24,
        ))

    def test_returns_200(self, client: TestClient) -> None:
        assert client.post("/predict", json=_VALID_PAYLOAD).status_code == 200

    def test_response_contains_alert_id(self, client: TestClient) -> None:
        body = client.post("/predict", json=_VALID_PAYLOAD).json()
        assert "alert_id" in body
        assert len(body["alert_id"]) > 0

    def test_response_user_id_matches_request(self, client: TestClient) -> None:
        body = client.post("/predict", json=_VALID_PAYLOAD).json()
        assert body["user_id"] == _VALID_PAYLOAD["user_id"]

    def test_response_session_id_matches_request(self, client: TestClient) -> None:
        body = client.post("/predict", json=_VALID_PAYLOAD).json()
        assert body["session_id"] == _VALID_PAYLOAD["session_id"]

    def test_is_anomaly_false(self, client: TestClient) -> None:
        body = client.post("/predict", json=_VALID_PAYLOAD).json()
        assert body["is_anomaly"] is False

    def test_lstm_score_matches_scorer_output(self, client: TestClient) -> None:
        body = client.post("/predict", json=_VALID_PAYLOAD).json()
        assert body["lstm_score"] == pytest.approx(0.2)

    def test_c3p_score_matches_c3p_output(self, client: TestClient) -> None:
        body = client.post("/predict", json=_VALID_PAYLOAD).json()
        assert body["c3p_score"] == pytest.approx(0.1)

    def test_ensemble_score_matches_ensemble_output(self, client: TestClient) -> None:
        body = client.post("/predict", json=_VALID_PAYLOAD).json()
        assert body["ensemble_score"] == pytest.approx(0.24)

    def test_top_events_is_tail_of_event_sequence(self, client: TestClient) -> None:
        body = client.post("/predict", json=_VALID_PAYLOAD).json()
        assert body["top_events"] == _VALID_PAYLOAD["event_sequence"][-5:]

    def test_timestamp_ends_with_z(self, client: TestClient) -> None:
        body = client.post("/predict", json=_VALID_PAYLOAD).json()
        assert body["timestamp"].endswith("Z")

    def test_shap_not_called_for_normal_session(self, client: TestClient) -> None:
        """XAI must be strictly post-hoc — never called unless is_anomaly=True."""
        client.post("/predict", json=_VALID_PAYLOAD)
        api_module._state["shap"].explain.assert_not_called()

    def test_llm_not_called_for_normal_session(self, client: TestClient) -> None:
        """LLM must never be invoked before is_anomaly is determined."""
        client.post("/predict", json=_VALID_PAYLOAD)
        api_module._state["llm"].explain.assert_not_called()

    def test_response_schema_has_all_required_keys(self, client: TestClient) -> None:
        body = client.post("/predict", json=_VALID_PAYLOAD).json()
        required = {
            "alert_id", "timestamp", "user_id", "session_id",
            "lstm_score", "c3p_score", "ensemble_score", "threshold",
            "is_anomaly", "top_events", "explanation", "shap_attribution",
        }
        assert required.issubset(body.keys())


# ── POST /predict — anomalous session (is_anomaly=True) ──────────────────────

class TestPredictAnomalousSession:
    """When ensemble_score >= threshold, SHAP and LLM are invoked post-hoc."""

    @pytest.fixture(autouse=True)
    def _inject_anomaly_state(self, client: TestClient) -> None:
        api_module._state.update(_build_state(
            is_anomaly=True,
            lstm_score=0.85,
            c3p_score=0.72,
            ensemble_score=0.80,
        ))

    def test_returns_200(self, client: TestClient) -> None:
        assert client.post("/predict", json=_VALID_PAYLOAD).status_code == 200

    def test_is_anomaly_true(self, client: TestClient) -> None:
        body = client.post("/predict", json=_VALID_PAYLOAD).json()
        assert body["is_anomaly"] is True

    def test_shap_called_once(self, client: TestClient) -> None:
        client.post("/predict", json=_VALID_PAYLOAD)
        api_module._state["shap"].explain.assert_called_once()

    def test_llm_called_once(self, client: TestClient) -> None:
        client.post("/predict", json=_VALID_PAYLOAD)
        api_module._state["llm"].explain.assert_called_once()

    def test_explanation_present_in_response(self, client: TestClient) -> None:
        body = client.post("/predict", json=_VALID_PAYLOAD).json()
        assert body["explanation"] == "Anomalous upload pattern detected after hours."

    def test_shap_attribution_dict_in_response(self, client: TestClient) -> None:
        body = client.post("/predict", json=_VALID_PAYLOAD).json()
        assert isinstance(body["shap_attribution"], dict)
        assert "time_delta_s" in body["shap_attribution"]

    def test_shap_called_before_llm(self, client: TestClient) -> None:
        """SHAP attribution must be computed before LLM prompt is built."""
        call_order: list[str] = []
        api_module._state["shap"].explain.side_effect = (
            lambda *a, **k: call_order.append("shap") or {"time_delta_s": 0.5}
        )
        api_module._state["llm"].explain.side_effect = (
            lambda *a, **k: call_order.append("llm") or "explanation"
        )
        client.post("/predict", json=_VALID_PAYLOAD)
        assert call_order == ["shap", "llm"]

    def test_shap_failure_does_not_crash_endpoint(self, client: TestClient) -> None:
        api_module._state["shap"].explain.side_effect = RuntimeError("SHAP error")
        resp = client.post("/predict", json=_VALID_PAYLOAD)
        assert resp.status_code == 200


# ── POST /predict — C3P fallback ─────────────────────────────────────────────

class TestPredictC3PFallback:
    """C3P scoring failure must not crash the endpoint; score defaults to 0.0."""

    def test_endpoint_returns_200_despite_c3p_failure(self, client: TestClient) -> None:
        api_module._state.update(_build_state(
            c3p_raises=True, is_anomaly=False, c3p_score=0.0, ensemble_score=0.12,
        ))
        assert client.post("/predict", json=_VALID_PAYLOAD).status_code == 200

    def test_c3p_exception_falls_back_to_zero(self, client: TestClient) -> None:
        api_module._state.update(_build_state(
            c3p_raises=True, is_anomaly=False, c3p_score=0.0, ensemble_score=0.12,
        ))
        body = client.post("/predict", json=_VALID_PAYLOAD).json()
        assert body["c3p_score"] == pytest.approx(0.0)


# ── POST /predict — input validation ─────────────────────────────────────────

class TestPredictInputValidation:
    """Invalid payloads must return 422 Unprocessable Entity."""

    def test_missing_session_id_returns_422(self, client: TestClient) -> None:
        payload = {k: v for k, v in _VALID_PAYLOAD.items() if k != "session_id"}
        assert client.post("/predict", json=payload).status_code == 422

    def test_missing_user_id_returns_422(self, client: TestClient) -> None:
        payload = {k: v for k, v in _VALID_PAYLOAD.items() if k != "user_id"}
        assert client.post("/predict", json=payload).status_code == 422

    def test_missing_sequence_returns_422(self, client: TestClient) -> None:
        payload = {k: v for k, v in _VALID_PAYLOAD.items() if k != "sequence"}
        assert client.post("/predict", json=payload).status_code == 422

    def test_seq_len_zero_returns_422(self, client: TestClient) -> None:
        assert client.post("/predict", json={**_VALID_PAYLOAD, "seq_len": 0}).status_code == 422

    def test_empty_body_returns_422(self, client: TestClient) -> None:
        assert client.post("/predict", json={}).status_code == 422


# ── GET /health ───────────────────────────────────────────────────────────────

class TestHealth:
    """Health endpoint reflects live state of all registered dependencies."""

    def test_default_state_returns_degraded(self, client: TestClient) -> None:
        assert client.get("/health").json()["status"] == "degraded"

    def test_model_not_loaded_field_is_false(self, client: TestClient) -> None:
        assert client.get("/health").json()["model_loaded"] is False

    def test_elasticsearch_false_when_client_is_none(self, client: TestClient) -> None:
        assert client.get("/health").json()["elasticsearch"] is False

    def test_redis_false_when_c3p_is_none(self, client: TestClient) -> None:
        assert client.get("/health").json()["redis"] is False

    def test_status_ok_when_all_services_healthy(self, client: TestClient) -> None:
        es_mock = MagicMock()
        es_mock.ping.return_value = True
        c3p_mock = MagicMock()
        c3p_mock._redis.ping.return_value = True
        api_module._state.update({"model_loaded": True, "es": es_mock, "c3p": c3p_mock})
        body = client.get("/health").json()
        assert body["status"] == "ok"
        assert body["elasticsearch"] is True
        assert body["redis"] is True
        assert body["model_loaded"] is True

    def test_status_degraded_when_es_ping_fails(self, client: TestClient) -> None:
        es_mock = MagicMock()
        es_mock.ping.side_effect = Exception("Connection refused")
        c3p_mock = MagicMock()
        c3p_mock._redis.ping.return_value = True
        api_module._state.update({"model_loaded": True, "es": es_mock, "c3p": c3p_mock})
        body = client.get("/health").json()
        assert body["status"] == "degraded"
        assert body["elasticsearch"] is False

    def test_response_has_required_schema_keys(self, client: TestClient) -> None:
        body = client.get("/health").json()
        assert {"status", "elasticsearch", "redis", "model_loaded"}.issubset(body.keys())


# ── GET /sessions/{id} ────────────────────────────────────────────────────────

class TestGetSession:
    """Session lookup from the Parquet store via pyarrow.dataset."""

    _SAMPLE_ROW: dict[str, list] = {
        "session_id": ["sess-abc-123"],
        "user_id": ["u_a3f9b2"],
        "session_start": [1_700_000_000],
        "session_end": [1_700_001_800],
        "session_duration_s": [1800.0],
        "total_events": [3],
        "unique_event_types": [2],
        "date": ["2023-11-14"],
        "events_json": [json.dumps([
            {"event_type": "login_success", "timestamp": 1_700_000_000},
            {"event_type": "file_read",     "timestamp": 1_700_000_060},
        ])],
    }

    def _parquet_mock(self, num_rows: int = 1) -> MagicMock:
        table = MagicMock()
        table.num_rows = num_rows
        table.to_pydict.return_value = self._SAMPLE_ROW if num_rows > 0 else {}
        ds = MagicMock()
        ds.to_table.return_value = table
        return ds

    def test_found_session_returns_200(self, client: TestClient) -> None:
        with patch("src.api.main.pads.dataset", return_value=self._parquet_mock()):
            assert client.get("/sessions/sess-abc-123").status_code == 200

    def test_found_session_returns_correct_session_id(self, client: TestClient) -> None:
        with patch("src.api.main.pads.dataset", return_value=self._parquet_mock()):
            body = client.get("/sessions/sess-abc-123").json()
        assert body["session_id"] == "sess-abc-123"

    def test_found_session_returns_correct_user_id(self, client: TestClient) -> None:
        with patch("src.api.main.pads.dataset", return_value=self._parquet_mock()):
            body = client.get("/sessions/sess-abc-123").json()
        assert body["user_id"] == "u_a3f9b2"

    def test_found_session_events_deserialized_as_list(self, client: TestClient) -> None:
        with patch("src.api.main.pads.dataset", return_value=self._parquet_mock()):
            body = client.get("/sessions/sess-abc-123").json()
        assert isinstance(body["events"], list)
        assert len(body["events"]) == 2

    def test_unknown_session_returns_404(self, client: TestClient) -> None:
        with patch("src.api.main.pads.dataset", return_value=self._parquet_mock(num_rows=0)):
            assert client.get("/sessions/no-such-session").status_code == 404

    def test_parquet_read_error_returns_404(self, client: TestClient) -> None:
        with patch("src.api.main.pads.dataset", side_effect=Exception("Parquet error")):
            assert client.get("/sessions/sess-abc-123").status_code == 404


# ── GET /alerts ───────────────────────────────────────────────────────────────

class TestGetAlerts:
    """Alerts endpoint proxies Elasticsearch and degrades gracefully."""

    def test_es_unavailable_returns_empty_list(self, client: TestClient) -> None:
        assert client.get("/alerts").json() == []

    def test_es_available_returns_alert_list(self, client: TestClient) -> None:
        es_mock = MagicMock()
        es_mock.search.return_value = {
            "hits": {"hits": [
                {"_source": {"alert_id": "a1", "is_anomaly": True}},
                {"_source": {"alert_id": "a2", "is_anomaly": False}},
            ]}
        }
        api_module._state["es"] = es_mock
        body = client.get("/alerts").json()
        assert len(body) == 2
        assert body[0]["alert_id"] == "a1"

    def test_es_search_failure_returns_empty_list(self, client: TestClient) -> None:
        es_mock = MagicMock()
        es_mock.search.side_effect = Exception("ES timeout")
        api_module._state["es"] = es_mock
        assert client.get("/alerts").json() == []

    def test_size_param_capped_at_500(self, client: TestClient) -> None:
        es_mock = MagicMock()
        es_mock.search.return_value = {"hits": {"hits": []}}
        api_module._state["es"] = es_mock
        client.get("/alerts?size=9999")
        _, kwargs = es_mock.search.call_args
        assert kwargs["size"] <= 500


# ── GET / — HTML dashboard ────────────────────────────────────────────────────

class TestDashboard:
    """Lightweight HTML alert dashboard served at GET /."""

    def test_returns_200(self, client: TestClient) -> None:
        assert client.get("/").status_code == 200

    def test_content_type_is_html(self, client: TestClient) -> None:
        assert "text/html" in client.get("/").headers["content-type"]

    def test_html_contains_dashboard_title(self, client: TestClient) -> None:
        assert "UBA Alert Dashboard" in client.get("/").text
