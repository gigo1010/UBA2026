# CLAUDE.md — Hybrid UBA Insider Threat Detection System

This file tells Claude Code everything it needs to know to work on this project.
Read this entire file before writing or editing any code.

---

## Project Overview

**What this is:** A real-time, hybrid User Behavior Analytics (UBA) pipeline for detecting
insider threats in enterprise environments. It combines:
- **LSTM-Autoencoder** — detects temporal anomalies in user behavior sequences
- **C3P (Contiguous Contextual Pattern mining)** — scores behavioral context and
  antecedent-behavior-consequence (ABC) patterns
- **CTGAN** — synthesizes minority-class (malicious) examples to balance training data
- **Ensemble scoring** — merges LSTM reconstruction error + C3P anomaly score into a
  unified alert
- **XAI Explanation layer** — SHAP feature attribution + local LLM (Ollama/Mistral 7B)
  generates human-readable alert narratives for SOC analysts (post-hoc, never in scoring path)

**Status:** Starting from scratch — empty repo. Build incrementally, phase by phase.

**Research context:** Academic project (ICT942 — Crown Institute of Higher Education).
Goal is a working, testable prototype. Code must be clean, modular, and reproducible.

**Target SLOs (guide implementation decisions):**
- Ensemble scoring latency ≤ 60 seconds (micro-batch)
- F1 ≥ 0.7 on held-out red-team scenarios
- False positive rate ≤ 5%
- Throughput target: >50,000 events/second (Kafka + Spark layer)

---

## CRITICAL: Windows + Docker Requirement

**All three developers are on Windows native (no WSL2).**

This has major consequences for how every component is built and run:

### Rule: Nothing runs natively. Everything runs in Docker.

Apache Spark does not work reliably on Windows without complex setup (Java, winutils.exe,
HADOOP_HOME, path separator issues). The solution is that ALL services — Kafka, Spark,
Elasticsearch, Redis, MLflow, Ollama — run as Docker containers via `docker-compose.yml`.

**What this means for every file you write:**

1. **Never write code that assumes a local Spark install.** All PySpark code runs inside
   the `spark` container. Scripts that use PySpark must be submitted via `docker exec` or
   `docker-compose run`, not called directly with `python script.py`.

2. **Never use Windows-style paths (`C:\Users\...` or backslashes).** All paths inside
   containers are Linux paths. Use forward slashes and `os.path.join()` everywhere.

3. **Never hardcode `localhost` for inter-service communication inside containers.**
   Services talk to each other by their Docker Compose service name:
   - Kafka broker → `kafka:9092` (inside containers) / `localhost:9092` (from host)
   - Elasticsearch → `elasticsearch:9200` (inside) / `localhost:9200` (host)
   - Redis → `redis:6379` (inside) / `localhost:6379` (host)
   - MLflow → `mlflow:5000` (inside) / `localhost:5000` (host)
   - Ollama → `ollama:11434` (inside containers) / `localhost:11434` (from host)
   Use env vars for all hostnames — never hardcode either form.

4. **Volume mounts use relative paths in docker-compose.yml** — this works on Windows
   with Docker Desktop. Example: `./data:/app/data` not `C:/Users/alex/data:/app/data`.

5. **Python dependencies are managed with `pip` + `requirements.txt`.** No conda, no
   Poetry. When adding a dependency, add it to `requirements.txt` and notify the team.

### How developers run things on Windows

```bash
# Start all services
docker-compose up -d

# Submit a Spark job (Guri's processing layer)
docker-compose exec spark python /app/src/processing/spark_pipeline.py

# Run the log simulator (Giovanni's ingestion layer)
docker-compose exec app python /app/scripts/log_generator.py --users 50 --duration 300

# Run tests (Giovanni — tests run in the app container, not host Python)
docker-compose exec app pytest tests/ -v

# Check logs for a specific service
docker-compose logs kafka
docker-compose logs spark
```

### PyCharm integration on Windows

Each developer opens the project in PyCharm. Configure the Python interpreter to use
the Docker Compose service (`app`) as the remote interpreter:
- Settings → Project → Python Interpreter → Add → Docker Compose → service: `app`
- This lets PyCharm run/debug code inside the container while editing locally.

---

## Team — Who Owns What

**Never edit files outside the owner's scope without an explicit instruction that names
the file.**

| Developer | Role | Owns |
|-----------|------|------|
| **Giovanni** | Team Leader · Infrastructure · Test Lead | `docker-compose.yml`, `config/`, `src/ingestion/`, `scripts/kafka_setup.py`, `scripts/log_generator.py`, `data/` layout, `Dockerfile`, `tests/` (all files), `pytest.ini` |
| **Guri** | Data Engineer · Processing & Features | `src/processing/` (all files), `scripts/processing/` |
| **Angelica** | ML Engineer · XAI | `src/models/` (all files incl. `llm_explainer.py`, `shap_explainer.py`), `src/api/`, `README.md` |

**Shared files** (coordinate in chat before touching):
- `requirements.txt` — add dependency + tell the team immediately
- `TEAM.md` — everyone updates their own task status
- `.env.example` — Giovanni maintains; **never commit `.env`**
- `CLAUDE.md` — only update with full team agreement

---

## Repository Structure

```
hybrid-uba-insider-threat/
├── CLAUDE.md                        ← you are here
├── Dockerfile                       ← Giovanni only (app container image)
├── docker-compose.yml               ← Giovanni only
├── requirements.txt                 ← coordinate before changing
├── .env.example                     ← Giovanni maintains; never commit .env
├── .gitignore
├── README.md                        ← Angelica only
├── TEAM.md                          ← everyone updates status
├── pytest.ini                       ← Giovanni only
│
├── config/                          ← Giovanni only
│   ├── filebeat.yml
│   ├── kafka/
│   │   └── topics.json
│   └── prometheus/
│       └── prometheus.yml
│
├── src/
│   ├── __init__.py
│   ├── ingestion/                   ← Giovanni only
│   │   ├── __init__.py
│   │   ├── kafka_producer.py        # sends events to Kafka topics
│   │   └── log_generator.py        # simulates auth/file/network events
│   │
│   ├── processing/                  ← Guri only
│   │   ├── __init__.py
│   │   ├── spark_pipeline.py        # reads Kafka → Spark Structured Streaming
│   │   ├── sessionizer.py           # UserSessionizer (30-min idle timeout)
│   │   └── features.py             # FeatureEngineer: time deltas, event encoding
│   │
│   ├── models/                      ← Angelica only
│   │   ├── __init__.py
│   │   ├── data_loader.py           # loads Parquet sessions → padded LSTM tensors
│   │   ├── lstm_autoencoder.py      # Encoder + Decoder in PyTorch
│   │   ├── trainer.py               # training loop, early stopping, MLflow logging
│   │   ├── anomaly_scorer.py        # reconstruction error → anomaly score [0,1]
│   │   ├── c3p_miner.py             # contiguous pattern mining, ABC scoring
│   │   ├── ctgan_augmenter.py       # CTGAN synthetic minority-class generation
│   │   ├── ensemble.py              # weighted merge of LSTM score + C3P score
│   │   ├── shap_explainer.py        # SHAP feature attribution → per-feature importance
│   │   └── llm_explainer.py        # Ollama client → natural language explanation
│   │
│   └── api/                         ← Angelica only
│       ├── __init__.py
│       └── main.py                  # FastAPI: POST /predict, GET /health
│
├── scripts/
│   ├── kafka_setup.py               ← Giovanni only
│   ├── log_generator.py             ← Giovanni only
│   └── processing/                  ← Guri only
│       └── data_quality.py
│
├── tests/                           ← Giovanni only
│   ├── __init__.py
│   ├── conftest.py                  # shared pytest fixtures
│   ├── test_ingestion/
│   │   ├── test_kafka_connection.py
│   │   └── test_log_generator.py
│   ├── test_processing/
│   │   ├── test_sessionization.py
│   │   └── test_feature_extraction.py
│   └── test_models/
│       ├── test_data_preparation.py
│       ├── test_model_architecture.py
│       ├── test_shap_explainer.py
│       └── test_llm_explainer.py
│
└── data/                            ← Giovanni manages; never commit data files
    ├── raw/                         # synthetic logs (Phase 1) or CERT files (Phase 4+)
    └── sessions/                    # Parquet output from sessionizer
```

---

## Dataset Strategy

Development uses two datasets in sequence:

### Phase 1–3: Synthetic data from Log Simulator
Giovanni's `log_generator.py` generates realistic events. The simulator must produce:
- **Normal sessions:** varied event types, realistic time patterns, working hours bias
- **Anomalous sessions:** off-hours activity, mass file access, unusual destinations
- **Anomaly rate:** configurable, default 5% of sessions

### Phase 4+: CERT Insider Threat Dataset r4.2
When switching to CERT data for validation, the files live in `data/raw/cert/`.
**Never commit CERT data files to git** — add `data/` to `.gitignore`.

CERT r4.2 files and their mapping to our Kafka topics:
```
data/raw/cert/
├── logon.csv        → auth-events   (user, date, time, pc, activity: Logon/Logoff)
├── file.csv         → file-events   (user, date, time, pc, filename, activity)
├── device.csv       → file-events   (USB connect/disconnect events)
├── http.csv         → network-events (user, date, time, pc, url, bytes)
├── email.csv        → network-events (user, date, time, pc, to, cc, bcc, size)
└── psychometric.csv → metadata only (user personality scores — NOT ingested into Kafka)
```

CERT CSV column mapping to our Kafka event schema:
```python
# CERT logon.csv row example:
# {id, date, time, user, pc, activity}  →  our schema:
{
    "timestamp": <parse date+time to epoch ms>,
    "user_id":   <pseudonymize 'user' field>,
    "event_type": "login_success" if activity=="Logon" else "login_fail",
    "resource":  <pc field>,
    "source_ip": "unknown",   # CERT does not include IPs
    "metadata":  {"pc": <pc>, "cert_id": <id>}
}
```

The `log_generator.py` CERT adapter (to be built by Giovanni in Phase 4) must produce
identical JSON schema to the synthetic generator — Spark and the model must not know
which source is active.

---

## Tech Stack

| Layer | Technology | Notes |
|-------|-----------|-------|
| Language | Python 3.10+ | Primary; PySpark uses Python API |
| Package manager | pip + requirements.txt | PyCharm default; no conda or Poetry |
| Streaming | Apache Kafka | Topics: `auth-events`, `file-events`, `network-events` |
| Processing | Apache Spark Structured Streaming | Runs in Docker only — never natively on Windows |
| Deep Learning | PyTorch | LSTM-Autoencoder (encoder + decoder architecture) |
| Pattern Mining | Python custom + pymining | C3P contiguous sequence miner |
| Synthetic Data | SDV / CTGAN | Minority-class augmentation |
| Storage | Parquet (local dev) / S3 (cloud) | Partitioned by `date` / `user_id` |
| Pattern Store | Redis | C3P pattern frequency store |
| Alerts | Elasticsearch + Kibana | Alert index + SOC dashboards |
| Model Registry | MLflow | Experiment tracking + model versioning |
| XAI | SHAP + Ollama (Mistral 7B local) | Post-hoc explanation only — never in scoring path |
| Monitoring | Prometheus + Grafana | Operational metrics |
| Infra | Docker Compose (dev) / Kubernetes (prod) | ALL services containerized — required on Windows |

---

## Key Data Schemas

These schemas are the contracts between layers. **Do not change field names without
coordinating with all three developers.** A field rename in one layer silently breaks
every downstream layer.

### Kafka Event (raw — all topics)
```python
{
    "timestamp": int,        # Unix epoch milliseconds
    "user_id": str,          # pseudonymized (e.g., "u_a3f9b2") — never real username
    "event_type": str,       # one of: "login_success" | "login_fail" | "file_read" |
                             #         "file_write" | "file_delete" | "net_connect" |
                             #         "net_upload" | "process_exec"
    "resource": str,         # file path, hostname, URL, or PC name
    "source_ip": str,        # IPv4 or "unknown"
    "metadata": dict         # event-specific extras (bytes, process_name, pc, etc.)
}
```

### Sessionized Event (Parquet — output of sessionizer.py)
```python
{
    "session_id": str,          # UUID4 string — unique per session
    "user_id": str,             # pseudonymized
    "session_start": int,       # Unix epoch ms
    "session_end": int,         # Unix epoch ms
    "session_duration_s": float,
    "events": list[dict],       # ordered list of raw Kafka events in this session
    "total_events": int,
    "unique_event_types": int,
    "date": str                 # partition key: "YYYY-MM-DD"
}
```

### Feature Vector (Parquet — output of features.py, input to LSTM)
```python
{
    "session_id": str,
    "user_id": str,
    "sequence": list[list[float]],  # shape: [seq_len, 5]
                                     # 5 features per timestep (FIXED — do not change):
                                     # [0] event_type_encoded  (int, label-encoded)
                                     # [1] time_delta_s        (float, seconds since prev event)
                                     # [2] hour_of_day         (int, 0–23)
                                     # [3] resource_sensitivity (float, 0.0–1.0)
                                     # [4] bytes_normalized    (float, 0.0–1.0)
    "seq_len": int,                  # actual length before padding
    "label": int | None             # 0=normal, 1=anomaly; None during inference
}
```

### Alert (Elasticsearch index: `uba-alerts`)
```python
{
    "alert_id": str,          # UUID4 string
    "timestamp": str,         # ISO 8601 (e.g., "2025-10-15T14:32:00Z")
    "user_id": str,           # pseudonymized
    "session_id": str,
    "lstm_score": float,      # reconstruction error, normalized to [0, 1]
    "c3p_score": float,       # pattern anomaly score, normalized to [0, 1]
    "ensemble_score": float,  # 0.6 * lstm_score + 0.4 * c3p_score
    "threshold": float,       # threshold value used at decision time
    "is_anomaly": bool,       # ensemble_score >= threshold
    "top_events": list[str],  # last 5 event_types in the session (sequence snippet)
    "explanation": str,       # natural language narrative from LLM explainer
    "shap_attribution": dict  # top-3 feature importances e.g. {"bytes_normalized": 0.42, ...}
}
```

---

## Kafka Topics

| Topic | Producer | Consumer | Partitions |
|-------|----------|----------|------------|
| `auth-events` | Log Simulator / Filebeat | Spark | 3 |
| `file-events` | Log Simulator / Filebeat | Spark | 3 |
| `network-events` | Log Simulator / Filebeat | Spark | 3 |

Replication factor: 1 (local dev). Use 3 in any cloud deployment.

---

## Environment Variables

All config lives in `.env` (never committed). Use `.env.example` as the template.
Code must read these via `os.getenv()` — never hardcode values.

```bash
# ── Kafka ──────────────────────────────────────────────
KAFKA_BOOTSTRAP_SERVERS_INTERNAL=kafka:9092      # inside Docker network
KAFKA_BOOTSTRAP_SERVERS_EXTERNAL=localhost:9092  # from host / tests

# ── Elasticsearch ──────────────────────────────────────
ES_HOST_INTERNAL=elasticsearch                   # inside Docker network
ES_HOST_EXTERNAL=localhost                       # from host / tests
ES_PORT=9200
ES_INDEX_ALERTS=uba-alerts

# ── Redis (C3P pattern store) ──────────────────────────
REDIS_HOST_INTERNAL=redis                        # inside Docker network
REDIS_HOST_EXTERNAL=localhost                    # from host / tests
REDIS_PORT=6379

# ── MLflow ─────────────────────────────────────────────
MLFLOW_TRACKING_URI_INTERNAL=http://mlflow:5000
MLFLOW_TRACKING_URI_EXTERNAL=http://localhost:5000

# ── Model / pipeline config ────────────────────────────
LSTM_SEQUENCE_LENGTH=50          # timesteps per input sequence
LSTM_FEATURE_DIM=5               # features per timestep — FIXED
LSTM_HIDDEN_DIM=64
LSTM_LATENT_DIM=32
ANOMALY_THRESHOLD=0.65           # ensemble_score >= this → is_anomaly=True
ENSEMBLE_LSTM_WEIGHT=0.6
ENSEMBLE_C3P_WEIGHT=0.4

# ── Session config ──────────────────────────────────────
SESSION_IDLE_TIMEOUT_MINUTES=30

# ── XAI / LLM explanation layer ────────────────────────
OLLAMA_URL_INTERNAL=http://ollama:11434      # inside Docker network
OLLAMA_URL_EXTERNAL=http://localhost:11434   # from host / tests
LLM_MODEL=mistral                            # model served by Ollama container
LLM_TIMEOUT_SECONDS=10                       # max wait for LLM response before fallback
LLM_FALLBACK_EXPLANATION=Anomalous behavioral pattern detected.

# ── Data paths (Linux paths — used inside containers) ──
DATA_RAW_PATH=/app/data/raw
DATA_SESSIONS_PATH=/app/data/sessions
CERT_DATA_PATH=/app/data/raw/cert
```

---

## Commands

All commands are run from the project root in a terminal (PowerShell or CMD on Windows,
or via PyCharm's built-in terminal).

### Infrastructure
```bash
# Start all services (Kafka, Spark, ES, Redis, MLflow, Prometheus, Grafana)
docker-compose up -d

# Stop all services
docker-compose down

# Restart a single service (e.g., after config change)
docker-compose restart kafka

# View logs for a service
docker-compose logs -f spark

# Pull the LLM model into the Ollama container (Giovanni — run once after first up)
docker-compose exec ollama ollama pull mistral

# Test the LLM explanation endpoint manually
docker-compose exec app python -c "from src.models.llm_explainer import generate_explanation; print(generate_explanation(['login_success','file_read','net_upload'], 0.87))"
```

### Running application code (always via docker exec)
```bash
# Create Kafka topics (Giovanni — run once after first docker-compose up)
docker-compose exec app python /app/scripts/kafka_setup.py

# Run the log simulator (Giovanni)
docker-compose exec app python /app/scripts/log_generator.py \
  --users 50 --duration 300 --anomaly-rate 0.05

# Submit Spark processing job (Guri)
docker-compose exec spark python /app/src/processing/spark_pipeline.py

# Start the FastAPI server (Angelica — API server)
docker-compose exec app uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
```

### Testing
```bash
# Run all tests
docker-compose exec app pytest tests/ -v

# Run tests for one layer
docker-compose exec app pytest tests/test_ingestion/ -v
docker-compose exec app pytest tests/test_processing/ -v
docker-compose exec app pytest tests/test_models/ -v

# Run a single test function
docker-compose exec app pytest tests/test_processing/test_sessionization.py::test_new_session_after_idle_timeout -v

# Run with coverage report
docker-compose exec app pytest tests/ --cov=src --cov-report=term-missing
```

### Code quality
```bash
docker-compose exec app black src/ tests/
docker-compose exec app flake8 src/ tests/ --max-line-length=100
docker-compose exec app isort src/ tests/
```

---

## Code Style Rules

Apply these to every file created or edited:

1. **Python 3.10+** — use `match/case`, `X | Y` union types where appropriate
2. **Type hints on every function signature** — no bare `Any` unless truly unavoidable
3. **Docstrings on every class and public method** — one-line summary + Args + Returns
4. **Line length: 100 characters max**
5. **Import order:** stdlib → third-party → internal (`src.*`) — one blank line between groups
6. **No magic numbers** — use named constants or read from env vars (see ENV VARS section)
7. **Logging, not print** — `logger = logging.getLogger(__name__)` at top of every module
8. **Never hardcode paths** — use `os.getenv()` or pass paths as arguments
9. **Never hardcode hostnames** — always use env vars; note the internal vs external split
10. **Catch specific exceptions** — never bare `except:`. Log the error before re-raising.
11. **Forward slashes in all paths** — `os.path.join()` or `pathlib.Path` — no backslashes

### Canonical function signature style
```python
import logging
from typing import Optional

logger = logging.getLogger(__name__)

def sessionize_events(
    events: list[dict],
    user_id: str,
    idle_timeout_minutes: int = 30
) -> list[dict]:
    """Group a flat list of events into user sessions by idle timeout.

    Args:
        events: Raw event dicts sorted by timestamp ascending.
        user_id: Pseudonymized user identifier.
        idle_timeout_minutes: Inactivity gap that triggers a new session.

    Returns:
        List of session dicts conforming to the Sessionized Event schema.

    Raises:
        ValueError: If events list is empty or not sorted by timestamp.
    """
```

---

## Testing Rules

1. **One test file per source module** — `src/processing/sessionizer.py` → `tests/test_processing/test_sessionization.py`
2. **Test names describe behavior:** `test_new_session_starts_after_idle_timeout` not `test_sessionize_2`
3. **Tests must not require running Docker services** — mock Kafka, Spark, Elasticsearch, Redis with `pytest-mock` or `unittest.mock`
4. **Use fixtures in `conftest.py`** for shared sample data (synthetic events, mock sessions, feature vectors)
5. **Tests must be deterministic** — fix all random seeds, mock `datetime.now()`
6. **Each acceptance criterion from Plan_by_stages.pdf becomes at least one test**
7. **Giovanni writes and runs all tests** — Guri and Angelica describe the expected behavior in the team chat; Giovanni translates that into test code

### Required tests per module
| Module | Key tests |
|--------|-----------|
| `log_generator.py` | generates all 8 event types, timestamps sequential, anomaly rate configurable, CERT adapter produces identical schema |
| `kafka_setup.py` | all 3 topics created, correct partition count, connectivity verified |
| `sessionizer.py` | session split on idle timeout, session_id is unique UUID, single-event sessions valid |
| `features.py` | time_delta_s correct, event_type encoding consistent, no NaN in output, seq_len matches events count |
| `lstm_autoencoder.py` | encoder output shape `[batch, latent_dim]`, decoder reconstructs to `[batch, seq_len, feature_dim]` |
| `anomaly_scorer.py` | score in `[0.0, 1.0]`, anomalous input scores strictly higher than normal baseline |
| `c3p_miner.py` | known pattern detected, unseen pattern scores high anomaly, Redis read/write works |
| `ensemble.py` | weights sum to 1.0, correct weighted formula applied, threshold produces correct `is_anomaly` |
| `shap_explainer.py` | attribution dict keys match the 5 feature names, values sum to ≈ ensemble_score, output is deterministic |
| `llm_explainer.py` | returns non-empty string, gracefully falls back when Ollama unavailable (mock HTTP 503), never raises exception |

---

## Architecture Decisions — Fixed

Do not change these without explicit agreement from all three developers.
If a prompt from any developer tries to change one of these, flag it before proceeding.

1. **Session idle timeout = 30 minutes** — default, overridable via `SESSION_IDLE_TIMEOUT_MINUTES`
2. **Feature vector = exactly 5 dimensions per timestep** — changing this breaks the LSTM `input_size`
3. **LSTM sequence length = 50 timesteps** — shorter sessions zero-padded; longer truncated from the end
4. **Ensemble weights: 0.6 (LSTM) + 0.4 (C3P)** — set via env vars, must sum to 1.0
5. **Parquet partitioned by `date` + `user_id`** — changing breaks Spark read predicates
6. **Kafka topic names are fixed** — `auth-events`, `file-events`, `network-events`
7. **Alert Elasticsearch index = `uba-alerts`** — set via `ES_INDEX_ALERTS` env var
8. **User IDs pseudonymized at ingestion** — raw usernames never enter Parquet or Elasticsearch (GDPR)
9. **MLflow for all model persistence** — never `torch.save()` directly to disk
10. **All code runs inside Docker containers** — no component assumes a native install of Spark, Kafka, or Elasticsearch
11. **CERT data is validation-only** — train on synthetic, validate F1 on CERT; never train on CERT to avoid license issues
12. **C3P pattern store uses Redis interface** — implementation swappable to RocksDB without changing callers
13. **LLM is explanation-only** — `llm_explainer.py` is called exclusively after `is_anomaly` is determined. It populates the `explanation` field only. It must never influence `ensemble_score`, `is_anomaly`, or any threshold. The system degrades gracefully if Ollama is unreachable — always return `LLM_FALLBACK_EXPLANATION` rather than raising an exception.
14. **SHAP runs before LLM and feeds the prompt** — `shap_explainer.py` computes per-feature attribution from the LSTM model output and passes the top-3 features (name + importance value) into the LLM prompt template. This grounds the natural language explanation in actual model behaviour (model-driven XAI), not just the raw event sequence.

---

## What Claude Code Must Never Do

- Edit files outside the assigned developer's ownership scope
- Delete or rename existing test files
- Change a schema field name (breaks inter-layer contracts)
- Use `print()` — always `logger.info()` / `logger.warning()` / `logger.error()`
- Hardcode `localhost`, `kafka:9092`, or any hostname — use env vars
- Use Windows-style paths or backslashes anywhere in source code
- Commit or reference `.env` — only `.env.example` is committed
- Add a dependency without adding it to `requirements.txt`
- Use `torch.save()` for model persistence — always use MLflow
- Skip type hints on any new function
- Write Spark code that assumes a native Windows Spark install
- Run `df.show()` or any blocking Spark action in production code paths (only in scripts)
- Generate CERT data ingestion code that stores raw usernames
- Route any inference through `llm_explainer.py` or `shap_explainer.py` before `is_anomaly` is set — XAI is strictly post-scoring
- Call the Ollama API without a timeout — always pass `LLM_TIMEOUT_SECONDS` and catch `requests.exceptions.Timeout`

---

## Full Data Flow (quick reference)

```
Windows Logs / CERT CSVs / Simulated Events
        │
        ▼
src/ingestion/log_generator.py   [Giovanni]
  → pseudonymizes user_id
  → produces JSON to Kafka topics (auth-events, file-events, network-events)
        │
        ▼  [Kafka buffer]
        │
        ▼
src/processing/spark_pipeline.py [Guri]   ← runs in Docker spark container
  → reads from all 3 Kafka topics
  → passes DataFrame to sessionizer
        │
        ▼
src/processing/sessionizer.py    [Guri]
  → groups events by user_id + 30-min idle timeout
  → assigns UUID session_id
  → writes Parquet to data/sessions/  (partitioned by date/user_id)
        │
        ▼
src/processing/features.py       [Guri]
  → loads sessions from Parquet
  → extracts 5-feature vector per event
  → writes feature Parquet (seq_len, label)
        │
        ▼
src/models/data_loader.py        [Angelica]
  → reads feature Parquet
  → pads/truncates to seq_len=50
  → returns PyTorch DataLoader
        │
        ▼
src/models/lstm_autoencoder.py   [Angelica]
  → Encoder: [batch, 50, 5] → [batch, 32]
  → Decoder: [batch, 32] → [batch, 50, 5]
  → reconstruction error = MSE(input, output)
        │
        ├──────────────────────────────────────────────┐
        ▼                                              ▼
src/models/anomaly_scorer.py     [Angelica]   src/models/c3p_miner.py  [Angelica]
  → normalizes reconstruction error              → mines contiguous patterns
  → lstm_score ∈ [0, 1]                         → ABC antecedent scoring
                                                → c3p_score ∈ [0, 1]
        │                                              │
        └────────────────┬─────────────────────────────┘
                         ▼
              src/models/ensemble.py          [Angelica]
                → ensemble_score = 0.6 * lstm_score + 0.4 * c3p_score
                → is_anomaly = ensemble_score >= threshold
                         │
                         ▼  [XAI explanation — ONLY after is_anomaly is set]
                         │
              src/models/shap_explainer.py     [Angelica]
                → computes SHAP values from LSTM model + input tensor
                → returns top-3 feature importances as dict
                         │
                         ▼  [attribution dict injected into LLM prompt]
                         │
              src/models/llm_explainer.py      [Angelica]
                → sends prompt to Ollama (Mistral 7B local container)
                → prompt includes: event_sequence, ensemble_score, shap_attribution
                → returns natural language explanation string
                → falls back to LLM_FALLBACK_EXPLANATION if Ollama unreachable
                         │
                         ▼
              Alert written to Elasticsearch index: uba-alerts
                → explanation field = LLM narrative
                → shap_attribution field = top-3 feature dict
                         │
                         ▼
              Kibana dashboards → SOC analyst triage
```

---

## requirements.txt Baseline

```
# Streaming
kafka-python==2.0.2
pyspark==3.5.0

# Deep Learning
torch==2.2.0
torchvision==0.17.0

# Synthetic data
sdv==1.10.0
ctgan==0.10.0

# Pattern mining
pymining==0.2

# Storage / search
elasticsearch==8.12.0
pyarrow==15.0.0
redis==5.0.0

# API
fastapi==0.110.0
uvicorn==0.29.0
pydantic==2.6.0

# XAI — explanation layer
shap==0.45.0
requests==2.31.0

# Experiment tracking
mlflow==2.11.0

# Monitoring
prometheus-client==0.20.0

# Testing
pytest==8.1.0
pytest-mock==3.14.0
pytest-cov==5.0.0

# Code quality
black==24.3.0
flake8==7.0.0
isort==5.13.2
```
