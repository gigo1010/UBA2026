# docs/SCHEMAS.md — Data Schemas, Environment Variables, Kafka Topics

Read this file when writing any code that produces or consumes data.
These schemas are contracts between layers — never change a field name
without coordinating with all three developers.

---

## Kafka Event Schema (raw — all three topics)

```python
{
    "timestamp": int,        # Unix epoch milliseconds
    "user_id": str,          # pseudonymized e.g. "u_a3f9b2" — NEVER real username
    "event_type": str,       # one of the 8 types below
    "resource": str,         # file path, hostname, URL, or PC name
    "source_ip": str,        # IPv4 string or "unknown"
    "metadata": dict         # event-specific extras (bytes, process_name, pc, etc.)
}
```

**Valid event_type values (exactly these 8 — no others):**
`login_success` · `login_fail` · `file_read` · `file_write` · `file_delete` · `net_connect` · `net_upload` · `process_exec`

**No `label` field.** The raw event stream is unlabelled by design.

---

## Sessionized Event Schema

Two representations — in-memory (from `sessionizer.py`) and on-disk (Parquet written by `spark_pipeline.py`):

**In-memory dict** (output of `UserSessionizer.create_sessions()`):
```python
{
    "session_id": str,            # UUID4 — unique per session
    "user_id": str,               # pseudonymized
    "session_start": int,         # Unix epoch ms
    "session_end": int,           # Unix epoch ms
    "session_duration_s": float,
    "events": list[dict],         # ordered list of raw Kafka events in this session
    "total_events": int,
    "unique_event_types": int,
    "date": str                   # partition key — format: "YYYY-MM-DD"
}
```

**Parquet schema** (written by `spark_pipeline._write_sessions_parquet()`):
```python
{
    "session_id": str,
    "user_id": str,
    "session_start": int,
    "session_end": int,
    "session_duration_s": float,
    "total_events": int,
    "unique_event_types": int,
    "date": str,
    "events_json": str            # JSON-serialized event list — use json.loads() to recover list[dict]
}
```

**Note:** `events` (list) becomes `events_json` (JSON string) on disk. Code that reads sessions
from Parquet must call `json.loads(row["events_json"])` to recover the event list.
`FeatureEngineer.extract_features()` is called in-memory (before Parquet write) and receives
the `"events": list[dict]` form — it never reads `events_json` from disk.

**Parquet partition keys:** `date` + `user_id` — never change these, they
break Spark read predicates.

---

## Feature Vector Schema (Parquet — output of features.py, input to LSTM)

```python
{
    "session_id": str,
    "user_id": str,
    "sequence": list[list[float]],  # shape: [seq_len, 5]  FIXED — do not add dimensions
                                     # Feature index:
                                     # [0] event_type_encoded   int, label-encoded 0-7
                                     # [1] time_delta_s         float, seconds since prev event
                                     # [2] hour_of_day          int, 0-23
                                     # [3] resource_sensitivity float, 0.0-1.0
                                     # [4] bytes_normalized     float, 0.0-1.0
    "seq_len": int,                  # actual length before padding
    "label": int | None              # ALWAYS None during training and inference
                                     # Only populated in Phase 7 CERT evaluation
}
```

---

## Alert Schema (Elasticsearch index: `uba-alerts`)

```python
{
    "alert_id": str,          # UUID4
    "timestamp": str,         # ISO 8601 e.g. "2025-10-15T14:32:00Z"
    "user_id": str,           # pseudonymized
    "session_id": str,
    "lstm_score": float,      # reconstruction error normalized to [0, 1]
    "c3p_score": float,       # pattern anomaly score normalized to [0, 1]
    "ensemble_score": float,  # 0.6 * lstm_score + 0.4 * c3p_score
    "threshold": float,       # threshold used at decision time
    "is_anomaly": bool,       # ensemble_score >= threshold
    "top_events": list[str],  # last 5 event_type values in the session
    "explanation": str,       # natural language narrative from llm_explainer.py
    "shap_attribution": dict  # top-3 feature importances e.g. {"bytes_normalized": 0.42}
}
```

---

## Kafka Topics

| Topic | Producer | Consumer | Partitions | Replication |
|-------|----------|----------|------------|-------------|
| `auth-events` | log_generator.py / Filebeat | Spark | 3 | 1 (dev) |
| `file-events` | log_generator.py / Filebeat | Spark | 3 | 1 (dev) |
| `network-events` | log_generator.py / Filebeat | Spark | 3 | 1 (dev) |

Use replication factor 3 in any cloud deployment.
`auto.create.topics.enable = false` — topics are created by `scripts/kafka_setup.py` only.

---

## Environment Variables

> **NOTE:** CLAUDE.md is now the authoritative reference for all environment variables.
> This file may be incomplete. See CLAUDE.md "Environment Variables" section for the
> full list including: LSTM_NUM_LAYERS, LSTM_DROPOUT, LSTM_BIDIRECTIONAL, TRAIN_*,
> C3P_*, CTGAN_*, ANOMALY_NORMALIZATION, MLFLOW_EXPERIMENT_NAME, MLFLOW_RUN_PREFIX,
> DATA_RAW_NORMAL_PATH, DATA_RAW_ANOMALOUS_PATH.

All values read via `os.getenv()` — never hardcode.
Use `_INTERNAL` variants from inside containers, `_EXTERNAL` from host/tests.

```bash
# ── Kafka ──────────────────────────────────────────────────────────────────
KAFKA_BOOTSTRAP_SERVERS_INTERNAL=kafka:29092
KAFKA_BOOTSTRAP_SERVERS_EXTERNAL=localhost:9092

# ── Elasticsearch ───────────────────────────────────────────────────────────
ES_HOST_INTERNAL=elasticsearch
ES_HOST_EXTERNAL=localhost
ES_PORT=9200
ES_INDEX_ALERTS=uba-alerts

# ── Redis ───────────────────────────────────────────────────────────────────
REDIS_HOST_INTERNAL=redis
REDIS_HOST_EXTERNAL=localhost
REDIS_PORT=6379

# ── MLflow ──────────────────────────────────────────────────────────────────
MLFLOW_TRACKING_URI_INTERNAL=http://mlflow:5000
MLFLOW_TRACKING_URI_EXTERNAL=http://localhost:5000
MLFLOW_RUN_ID=CHANGE_ME          # fill in after Phase 4 training
MLFLOW_MODEL_NAME=lstm-autoencoder

# ── Ollama / LLM ────────────────────────────────────────────────────────────
OLLAMA_URL_INTERNAL=http://ollama:11434
OLLAMA_URL_EXTERNAL=http://localhost:11434
LLM_MODEL=mistral
LLM_TIMEOUT_SECONDS=10
LLM_FALLBACK_EXPLANATION=Anomalous behavioral pattern detected.

# ── Model config (FIXED) ────────────────────────────────────────────────────
LSTM_SEQUENCE_LENGTH=50
LSTM_FEATURE_DIM=5
LSTM_HIDDEN_DIM=64
LSTM_LATENT_DIM=32
ANOMALY_THRESHOLD=0.65
ENSEMBLE_LSTM_WEIGHT=0.6
ENSEMBLE_C3P_WEIGHT=0.4

# ── Session ─────────────────────────────────────────────────────────────────
SESSION_IDLE_TIMEOUT_MINUTES=30

# ── Data paths (Linux paths inside containers) ──────────────────────────────
DATA_RAW_PATH=/app/data/raw
DATA_SESSIONS_PATH=/app/data/sessions
CERT_DATA_PATH=/app/data/raw/cert
```

---

## CERT r4.2 Column Mapping

```
data/raw/cert/
├── logon.csv        → auth-events    cols: id, date, time, user, pc, activity
├── file.csv         → file-events    cols: id, date, time, user, pc, filename, activity
├── device.csv       → file-events    cols: id, date, time, user, pc, activity (USB)
├── http.csv         → network-events cols: id, date, time, user, pc, url, bytes
├── email.csv        → network-events cols: id, date, time, user, pc, to, cc, bcc, size
└── psychometric.csv → NOT ingested   personality scores — Phase 7 ground-truth only
```

**logon.csv → Kafka event mapping:**
```python
{
    "timestamp":  parse(date + time) → epoch ms,
    "user_id":    pseudonymize(user),
    "event_type": "login_success" if activity=="Logon" else "login_fail",
    "resource":   pc,
    "source_ip":  "unknown",
    "metadata":   {"pc": pc, "cert_id": id}
}
```

The CERT adapter in `log_generator.py` must produce identical JSON to the
synthetic generator — downstream layers must not know which source is active.