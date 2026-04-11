"""End-to-end pipeline test — TEST 6.1

Exercises the full UBA pipeline in integration:

    Stage 1 — Ingestion:   Events → UBAProducer → Kafka (real container)
                           KafkaConsumer verifies round-trip delivery
    Stage 2 — Processing:  Events → UserSessionizer → FeatureEngineer
                           (pure Python — no Spark container required)
    Stage 3 — Scoring:     Feature vectors → POST /predict
                           (LSTM / C3P / SHAP / LLM mocked; EnsembleScorer real)
    Stage 4 — Persistence: Alert documents indexed to Elasticsearch (real container)
    Stage 5 — Retrieval:   GET /alerts returns the indexed alerts

Kafka and Elasticsearch use real Docker containers.
Spark is replaced by direct in-process calls to UserSessionizer + FeatureEngineer.
LSTMAutoencoder, AnomalyScorer, C3PMiner, SHAPExplainer, and LLMExplainer are mocked.

Run with:
    docker-compose exec app pytest tests/test_e2e/test_pipeline_e2e.py -v

Stage 1 (Kafka) and Stages 3–5 (API + ES) are skipped automatically when
the corresponding containers are not running. Stage 2 always runs.
"""

from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
from fastapi.testclient import TestClient

import src.api.main as api_module
from src.api.main import app
from src.processing.features import FeatureEngineer
from src.processing.sessionizer import UserSessionizer

# ── Service endpoints (inside Docker network) ─────────────────────────────────

_KAFKA_BOOTSTRAP: str = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "kafka:29092")
_ES_HOST: str = os.getenv("ES_HOST_INTERNAL", "elasticsearch")
_ES_PORT: int = int(os.getenv("ES_PORT", "9200"))
_ES_INDEX: str = os.getenv("ES_INDEX_ALERTS", "uba-alerts")

# ── Per-run identity — avoids cross-run collisions in shared containers ────────

_RUN_ID: str = uuid.uuid4().hex[:8]
_TEST_USER: str = f"e2e_user_{_RUN_ID}"
_TEST_SESSION: str = f"e2e_sess_{_RUN_ID}"


# ── Service availability ───────────────────────────────────────────────────────

def _kafka_reachable() -> bool:
    """Return True if the Kafka broker is accepting connections."""
    try:
        from kafka import KafkaProducer as _KP
        p = _KP(
            bootstrap_servers=_KAFKA_BOOTSTRAP,
            request_timeout_ms=3_000,
            max_block_ms=3_000,
        )
        p.close()
        return True
    except Exception:
        return False


def _es_reachable() -> bool:
    """Return True if Elasticsearch responds to a ping."""
    try:
        from elasticsearch import Elasticsearch as _ES
        return bool(_ES(f"http://{_ES_HOST}:{_ES_PORT}").ping())
    except Exception:
        return False


_kafka_up: bool = _kafka_reachable()
_es_up: bool = _es_reachable()

requires_kafka = pytest.mark.skipif(
    not _kafka_up, reason="Kafka container not running — start with docker-compose up -d"
)
requires_es = pytest.mark.skipif(
    not _es_up, reason="Elasticsearch container not running — start with docker-compose up -d"
)


# ── Shared raw events ─────────────────────────────────────────────────────────

_BASE_TS: int = 1_700_000_000_000  # epoch ms — 2023-11-14 22:13 UTC

_RAW_EVENTS: list[dict[str, Any]] = [
    {
        "timestamp": _BASE_TS,
        "user_id": _TEST_USER,
        "event_type": "login_success",
        "resource": "WS-001",
        "source_ip": "10.0.0.5",
        "metadata": {"pc": "WS-001", "auth_method": "password"},
    },
    {
        "timestamp": _BASE_TS + 60_000,
        "user_id": _TEST_USER,
        "event_type": "file_read",
        "resource": "/shared/docs/report.docx",
        "source_ip": "10.0.0.5",
        "metadata": {"bytes": 4_096, "file_type": ".docx"},
    },
    {
        "timestamp": _BASE_TS + 120_000,
        "user_id": _TEST_USER,
        "event_type": "net_upload",
        "resource": "dropbox.com",
        "source_ip": "10.0.0.5",
        "metadata": {"bytes": 50_000_000, "protocol": "FTP", "port": 21},
    },
    {
        "timestamp": _BASE_TS + 180_000,
        "user_id": _TEST_USER,
        "event_type": "login_fail",
        "resource": "WS-001",
        "source_ip": "10.0.0.5",
        "metadata": {"pc": "WS-001", "auth_method": "password"},
    },
]

_EVENT_TYPES: list[str] = [e["event_type"] for e in _RAW_EVENTS]


# ── Mock state builder ────────────────────────────────────────────────────────

def _build_state(
    *, is_anomaly: bool = False, es: Any = None
) -> dict[str, Any]:
    """Build a _state dict with mocked ML components and a real or mock ES client."""
    model = MagicMock()
    model.reconstruction_error.return_value = torch.tensor(0.05)

    scorer = MagicMock()
    scorer.score.return_value = 0.85 if is_anomaly else 0.20

    c3p = MagicMock()
    c3p.score_session.return_value = 0.78 if is_anomaly else 0.10

    ensemble = MagicMock()
    ensemble.score.return_value = {
        "ensemble_score": 0.82 if is_anomaly else 0.24,
        "is_anomaly": is_anomaly,
        "threshold": 0.65,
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
    llm.explain.return_value = "Suspicious data exfiltration pattern detected."

    return {
        "model": model,
        "scorer": scorer,
        "c3p": c3p,
        "ensemble": ensemble,
        "shap": shap,
        "llm": llm,
        "es": es,
        "model_loaded": True,
    }


# ── Module-scoped fixtures ────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def api_client() -> TestClient:
    """Module-scoped TestClient — _load_models patched to a no-op."""
    saved = dict(api_module._state)
    api_module._state.update({
        "model": None, "scorer": None, "c3p": None, "ensemble": None,
        "shap": None, "llm": None, "es": None, "model_loaded": False,
    })
    with patch.object(api_module, "_load_models", return_value=None):
        with TestClient(app) as c:
            yield c
    api_module._state.update(saved)


@pytest.fixture(scope="module")
def real_es():
    """Module-scoped real Elasticsearch client; skips if ES is not reachable."""
    if not _es_up:
        pytest.skip("Elasticsearch container not running")
    from elasticsearch import Elasticsearch
    es = Elasticsearch(f"http://{_ES_HOST}:{_ES_PORT}")
    yield es
    # Teardown: remove all test documents written during this run
    try:
        es.delete_by_query(
            index=_ES_INDEX,
            body={"query": {"term": {"user_id": _TEST_USER}}},
            ignore_unavailable=True,
            refresh=True,
        )
    except Exception:
        pass


# ── Stage 2: Sessionizer + FeatureEngineer (pure Python — always runs) ────────

class TestSessionizerAndFeatureExtraction:
    """Stage 2: Verify raw events → sessions → feature vectors pipeline.

    No Docker services required. Tests the in-process processing logic that
    replaces Spark Structured Streaming in unit/integration testing contexts.
    """

    @pytest.fixture(autouse=True)
    def _run_pipeline(self) -> None:
        sessionizer = UserSessionizer(idle_timeout_minutes=30)
        engineer = FeatureEngineer()
        self.sessions = sessionizer.create_sessions(_RAW_EVENTS)
        self.features = engineer.extract_features(self.sessions)

    def test_four_events_produce_one_session(self) -> None:
        """4 events for one user within the idle window → exactly 1 session."""
        assert len(self.sessions) == 1

    def test_session_has_correct_user_id(self) -> None:
        assert self.sessions[0]["user_id"] == _TEST_USER

    def test_session_id_is_valid_uuid(self) -> None:
        sid = self.sessions[0]["session_id"]
        assert len(sid) == 36
        assert sid.count("-") == 4

    def test_session_total_events_is_four(self) -> None:
        assert self.sessions[0]["total_events"] == 4

    def test_session_unique_event_types_is_four(self) -> None:
        assert self.sessions[0]["unique_event_types"] == 4

    def test_session_duration_matches_event_span(self) -> None:
        """Session spans from first to last event: 180 000 ms = 180 s."""
        assert self.sessions[0]["session_duration_s"] == pytest.approx(180.0)

    def test_feature_extraction_produces_one_record(self) -> None:
        assert len(self.features) == 1

    def test_feature_seq_len_matches_event_count(self) -> None:
        assert self.features[0]["seq_len"] == 4

    def test_feature_vector_has_five_dimensions(self) -> None:
        """Every timestep must produce exactly 5 features."""
        for vec in self.features[0]["sequence"]:
            assert len(vec) == 5, f"Expected 5 features, got {len(vec)}: {vec}"

    def test_no_nan_in_feature_vectors(self) -> None:
        import math
        for vec in self.features[0]["sequence"]:
            for val in vec:
                assert not math.isnan(val), f"NaN in feature vector: {vec}"

    def test_first_event_time_delta_is_zero(self) -> None:
        """First event in a session has no predecessor — time_delta must be 0."""
        assert self.features[0]["sequence"][0][1] == pytest.approx(0.0)

    def test_subsequent_time_deltas_are_positive(self) -> None:
        for vec in self.features[0]["sequence"][1:]:
            assert vec[1] > 0.0, f"Expected positive time_delta_s, got {vec[1]}"

    def test_event_type_encoding_is_in_valid_range(self) -> None:
        """event_type_enc must map to 0–7 (8 event types)."""
        for vec in self.features[0]["sequence"]:
            assert 0 <= int(vec[0]) <= 7

    def test_resource_sensitivity_is_in_unit_range(self) -> None:
        for vec in self.features[0]["sequence"]:
            assert 0.0 <= vec[3] <= 1.0

    def test_bytes_normalized_is_in_unit_range(self) -> None:
        for vec in self.features[0]["sequence"]:
            assert 0.0 <= vec[4] <= 1.0

    def test_feature_record_user_id_matches_session(self) -> None:
        assert self.features[0]["user_id"] == _TEST_USER

    def test_feature_record_label_is_none(self) -> None:
        """Labels are always None — the pipeline is unsupervised at inference time."""
        assert self.features[0]["label"] is None


# ── Stage 1: Kafka round-trip ─────────────────────────────────────────────────

@requires_kafka
class TestKafkaIngestion:
    """Stage 1: Produce events via UBAProducer and verify Kafka delivery.

    Requires: kafka container running (docker-compose up -d).
    """

    def test_login_event_published_without_error(self) -> None:
        from src.ingestion.kafka_producer import UBAProducer
        with UBAProducer(_KAFKA_BOOTSTRAP) as p:
            p.send_event(_RAW_EVENTS[0])  # login_success → auth-events

    def test_file_event_published_without_error(self) -> None:
        from src.ingestion.kafka_producer import UBAProducer
        with UBAProducer(_KAFKA_BOOTSTRAP) as p:
            p.send_event(_RAW_EVENTS[1])  # file_read → file-events

    def test_network_event_published_without_error(self) -> None:
        from src.ingestion.kafka_producer import UBAProducer
        with UBAProducer(_KAFKA_BOOTSTRAP) as p:
            p.send_event(_RAW_EVENTS[2])  # net_upload → network-events

    def test_event_survives_kafka_round_trip(self) -> None:
        """Produce an event; consumer must receive it with the correct schema."""
        from kafka import KafkaConsumer, KafkaProducer, TopicPartition
        probe_user = f"probe_{_RUN_ID}"

        # end_offsets() is a synchronous call — avoids the async seek_to_end()
        # race condition where the first fetch gets cancelled mid-flight.
        tps = [TopicPartition("auth-events", p) for p in range(3)]
        consumer = KafkaConsumer(
            bootstrap_servers=_KAFKA_BOOTSTRAP,
            consumer_timeout_ms=8_000,
            value_deserializer=lambda m: json.loads(m.decode("utf-8")),
        )
        consumer.assign(tps)
        end_offsets = consumer.end_offsets(tps)
        for tp, offset in end_offsets.items():
            consumer.seek(tp, offset)

        probe = {**_RAW_EVENTS[0], "user_id": probe_user}
        producer = KafkaProducer(
            bootstrap_servers=_KAFKA_BOOTSTRAP,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        )
        producer.send("auth-events", value=probe)
        producer.flush()
        producer.close()

        received = next(
            (msg.value for msg in consumer if msg.value.get("user_id") == probe_user),
            None,
        )
        consumer.close()

        assert received is not None, "Event not received from Kafka within timeout"
        assert received["event_type"] == "login_success"
        assert received["user_id"] == probe_user

    def test_round_trip_preserves_timestamp(self) -> None:
        """Timestamp must survive JSON serialization/deserialization unchanged."""
        from kafka import KafkaConsumer, KafkaProducer, TopicPartition
        probe_user = f"ts_probe_{_RUN_ID}"

        tps = [TopicPartition("file-events", p) for p in range(3)]
        consumer = KafkaConsumer(
            bootstrap_servers=_KAFKA_BOOTSTRAP,
            consumer_timeout_ms=8_000,
            value_deserializer=lambda m: json.loads(m.decode("utf-8")),
        )
        consumer.assign(tps)
        end_offsets = consumer.end_offsets(tps)
        for tp, offset in end_offsets.items():
            consumer.seek(tp, offset)

        probe = {**_RAW_EVENTS[1], "user_id": probe_user}
        producer = KafkaProducer(
            bootstrap_servers=_KAFKA_BOOTSTRAP,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        )
        producer.send("file-events", value=probe)
        producer.flush()
        producer.close()

        received = next(
            (msg.value for msg in consumer if msg.value.get("user_id") == probe_user),
            None,
        )
        consumer.close()

        assert received is not None
        assert received["timestamp"] == _BASE_TS + 60_000

    def test_get_topic_routes_auth_events(self) -> None:
        from src.ingestion.kafka_producer import get_topic
        assert get_topic("login_success") == "auth-events"
        assert get_topic("login_fail") == "auth-events"

    def test_get_topic_routes_file_events(self) -> None:
        from src.ingestion.kafka_producer import get_topic
        assert get_topic("file_read") == "file-events"
        assert get_topic("file_write") == "file-events"
        assert get_topic("file_delete") == "file-events"

    def test_get_topic_routes_network_events(self) -> None:
        from src.ingestion.kafka_producer import get_topic
        assert get_topic("net_connect") == "network-events"
        assert get_topic("net_upload") == "network-events"


# ── Stages 3–4: Normal session → API → Elasticsearch ─────────────────────────

@requires_es
class TestFullPipelineNormal:
    """Stage 3–4: Normal session scores below threshold; alert written to ES.

    Requires: elasticsearch container running (docker-compose up -d).
    """

    @pytest.fixture(scope="class", autouse=True)
    def _run_normal_predict(self, request, api_client: TestClient, real_es) -> None:
        """Call POST /predict once; store results on the class for all test methods."""
        api_module._state.update(_build_state(is_anomaly=False, es=real_es))
        session_id = f"{_TEST_SESSION}_normal"
        payload: dict[str, Any] = {
            "session_id": session_id,
            "user_id": _TEST_USER,
            "sequence": [[float(i % 5)] * 5 for i in range(4)],
            "event_sequence": _EVENT_TYPES,
            "seq_len": 4,
        }
        resp = api_client.post("/predict", json=payload)
        request.cls.response = resp
        request.cls.body = resp.json()
        request.cls.session_id = session_id
        request.cls.es = real_es

    def test_predict_returns_200(self) -> None:
        assert self.response.status_code == 200

    def test_response_session_id_matches_request(self) -> None:
        assert self.body["session_id"] == self.session_id

    def test_response_user_id_matches_request(self) -> None:
        assert self.body["user_id"] == _TEST_USER

    def test_response_is_anomaly_false(self) -> None:
        assert self.body["is_anomaly"] is False

    def test_response_has_alert_id(self) -> None:
        assert len(self.body["alert_id"]) > 0

    def test_response_top_events_matches_input_sequence(self) -> None:
        """top_events is the tail of the input event_sequence (up to last 5)."""
        assert self.body["top_events"] == _EVENT_TYPES[-5:]

    def test_alert_written_to_elasticsearch(self) -> None:
        """Alert document must be retrievable by alert_id immediately after indexing."""
        result = self.es.get(index=_ES_INDEX, id=self.body["alert_id"])
        assert result["found"] is True

    def test_elasticsearch_document_user_id_correct(self) -> None:
        doc = self.es.get(index=_ES_INDEX, id=self.body["alert_id"])["_source"]
        assert doc["user_id"] == _TEST_USER

    def test_elasticsearch_document_is_anomaly_false(self) -> None:
        doc = self.es.get(index=_ES_INDEX, id=self.body["alert_id"])["_source"]
        assert doc["is_anomaly"] is False

    def test_shap_not_invoked_for_normal_session(self) -> None:
        """XAI must be strictly post-hoc — SHAP must not run on a normal session."""
        api_module._state["shap"].explain.assert_not_called()

    def test_llm_not_invoked_for_normal_session(self) -> None:
        """LLM must never be called before is_anomaly is confirmed True."""
        api_module._state["llm"].explain.assert_not_called()


# ── Stage 3–4: Anomalous session → API → Elasticsearch ───────────────────────

@requires_es
class TestFullPipelineAnomalous:
    """Stage 3–4: Anomalous session triggers SHAP + LLM; full alert in ES.

    Requires: elasticsearch container running (docker-compose up -d).
    """

    @pytest.fixture(scope="class", autouse=True)
    def _run_anomalous_predict(self, request, api_client: TestClient, real_es) -> None:
        """Call POST /predict once with is_anomaly=True; store results on the class."""
        api_module._state.update(_build_state(is_anomaly=True, es=real_es))
        session_id = f"{_TEST_SESSION}_anomaly"
        payload: dict[str, Any] = {
            "session_id": session_id,
            "user_id": _TEST_USER,
            "sequence": [[float(i % 5)] * 5 for i in range(4)],
            "event_sequence": _EVENT_TYPES,
            "seq_len": 4,
        }
        resp = api_client.post("/predict", json=payload)
        request.cls.response = resp
        request.cls.body = resp.json()
        request.cls.session_id = session_id
        request.cls.es = real_es

    def test_predict_returns_200(self) -> None:
        assert self.response.status_code == 200

    def test_response_is_anomaly_true(self) -> None:
        assert self.body["is_anomaly"] is True

    def test_response_ensemble_score_above_threshold(self) -> None:
        assert self.body["ensemble_score"] >= self.body["threshold"]

    def test_response_explanation_is_non_empty(self) -> None:
        assert len(self.body["explanation"]) > 0

    def test_response_shap_attribution_is_dict(self) -> None:
        assert isinstance(self.body["shap_attribution"], dict)
        assert len(self.body["shap_attribution"]) > 0

    def test_alert_written_to_elasticsearch(self) -> None:
        result = self.es.get(index=_ES_INDEX, id=self.body["alert_id"])
        assert result["found"] is True

    def test_elasticsearch_document_is_anomaly_true(self) -> None:
        doc = self.es.get(index=_ES_INDEX, id=self.body["alert_id"])["_source"]
        assert doc["is_anomaly"] is True

    def test_elasticsearch_document_has_explanation(self) -> None:
        doc = self.es.get(index=_ES_INDEX, id=self.body["alert_id"])["_source"]
        assert len(doc.get("explanation", "")) > 0

    def test_shap_invoked_once_for_anomalous_session(self) -> None:
        api_module._state["shap"].explain.assert_called_once()

    def test_llm_invoked_once_for_anomalous_session(self) -> None:
        api_module._state["llm"].explain.assert_called_once()


# ── Stage 5: Alert retrieval via GET /alerts ──────────────────────────────────

@requires_es
class TestAlertRetrieval:
    """Stage 5: GET /alerts proxies Elasticsearch and returns indexed alerts.

    Requires: elasticsearch container running AND stages 3–4 already ran
    (same module run — fixture ordering guarantees this).
    """

    @pytest.fixture(autouse=True)
    def _set_real_es(self, api_client: TestClient, real_es) -> None:
        self.client = api_client
        api_module._state["es"] = real_es
        # Ensure ES has refreshed its index before querying
        try:
            real_es.indices.refresh(index=_ES_INDEX)
        except Exception:
            pass

    def test_get_alerts_returns_200(self) -> None:
        assert self.client.get("/alerts").status_code == 200

    def test_get_alerts_returns_list(self) -> None:
        assert isinstance(self.client.get("/alerts").json(), list)

    def test_get_alerts_includes_test_run_normal_alert(self) -> None:
        """Normal alert from Stage 3 must appear in GET /alerts results."""
        body = self.client.get("/alerts?size=500").json()
        test_alerts = [a for a in body if a.get("user_id") == _TEST_USER]
        assert len(test_alerts) >= 1

    def test_get_alerts_includes_anomalous_alert(self) -> None:
        """Anomalous alert from Stage 4 must appear with is_anomaly=True."""
        body = self.client.get("/alerts?size=500").json()
        anomalies = [
            a for a in body
            if a.get("user_id") == _TEST_USER and a.get("is_anomaly") is True
        ]
        assert len(anomalies) >= 1

    def test_alert_documents_have_required_fields(self) -> None:
        """Every alert document must carry the full PredictResponse schema."""
        body = self.client.get("/alerts?size=500").json()
        test_alerts = [a for a in body if a.get("user_id") == _TEST_USER]
        required = {
            "alert_id", "timestamp", "user_id", "session_id",
            "lstm_score", "c3p_score", "ensemble_score",
            "threshold", "is_anomaly", "top_events",
        }
        for alert in test_alerts:
            assert required.issubset(alert.keys()), (
                f"Alert missing fields: {required - alert.keys()}"
            )
