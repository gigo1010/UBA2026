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
    "label": int | None             # ALWAYS None during Phases 1–7 (unsupervised pipeline).
                                     # Set to 0 or 1 only in Phase 8 CERT validation,
                                     # where ground-truth insider flags are loaded from
                                     # CERT r4.2 metadata and merged in by the CERT adapter.
                                     # The autoencoder and ensemble NEVER see this field.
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

# ── API / Model serving ────────────────────────────────
MLFLOW_RUN_ID=                           # set this to the run_id printed by trainer.py
                                         # after a successful training run; required for
                                         # the FastAPI server to load the correct model.
                                         # API startup fails fast with clear error if unset.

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

---

## Build Phases

Build in this order to respect dependency chains. Never skip a phase.
Tests for each phase must pass before starting the next.

### Phase 1 — Infrastructure (Giovanni)
Files: `Dockerfile`, `docker-compose.yml`, `.env.example`, `config/kafka/topics.json`,
`config/filebeat.yml`, `config/prometheus/prometheus.yml`, `pytest.ini`

Goal: `docker-compose up -d` starts all services with no errors.
Acceptance: `docker-compose ps` shows every service as "Up (healthy)".

### Phase 2 — Ingestion (Giovanni)
Files: `src/ingestion/kafka_producer.py`, `src/ingestion/log_generator.py`,
`scripts/kafka_setup.py`, `scripts/log_generator.py`

Goal: Synthetic events flow from log generator into the correct Kafka topics.
Acceptance: `tests/test_ingestion/` all pass; events visible in Kafka.

### Phase 3 — Processing & Features (Guri)
Files: `src/processing/sessionizer.py`, `src/processing/features.py`,
`src/processing/spark_pipeline.py`, `scripts/processing/data_quality.py`

Goal: Kafka events → Parquet sessions → feature vectors, end-to-end.
Acceptance: `tests/test_processing/` all pass; Parquet files land in `data/sessions/`.

### Phase 4 — Model Training + Adversarial Validation (Angelica)
Files: `src/models/data_loader.py`, `src/models/lstm_autoencoder.py`,
`src/models/trainer.py`, `src/models/anomaly_scorer.py`, `src/models/ctgan_augmenter.py`

Goal: Train LSTM-Autoencoder on normal synthetic sessions (label=None, fully unsupervised).
Then use CTGAN to generate synthetic anomalous sessions and verify the trained model
scores them above threshold (adversarial validation). CTGAN output NEVER enters the
autoencoder training set.
Acceptance: `tests/test_models/test_model_architecture.py` and `test_data_preparation.py`
pass; MLflow UI shows a completed run; CTGAN-generated anomalous sessions score > 0.65.

### Phase 5 — Ensemble & Pattern Mining (Angelica)
Files: `src/models/c3p_miner.py`, `src/models/ensemble.py`

Goal: C3P patterns indexed in Redis; ensemble score computed per session.
Acceptance: Ensemble score ∈ [0, 1]; `is_anomaly` flag is correct per test scenarios.

### Phase 6 — XAI Layer (Angelica)
Files: `src/models/shap_explainer.py`, `src/models/llm_explainer.py`

Goal: Every anomaly alert gets a SHAP attribution dict and a natural-language explanation.
Acceptance: `tests/test_models/test_shap_explainer.py` and
`test_llm_explainer.py` pass; Ollama fallback tested with mock 503.

### Phase 7 — API (Angelica)
Files: `src/api/main.py`

Goal: FastAPI server exposes `/predict` and `/health` endpoints.
Acceptance: `POST /predict` with a synthetic session returns a valid Alert JSON.

### Phase 8 — CERT Validation (Giovanni + full team)
Files: additions to `src/ingestion/log_generator.py` (CERT adapter)

Goal: Replay CERT r4.2 data through the full pipeline; measure F1 ≥ 0.7.
Acceptance: Held-out red-team session F1 ≥ 0.7, FPR ≤ 5%.

---

## Per-File Implementation Blueprints

This section specifies **exactly** what to implement in every file.
Follow these specs literally — do not invent alternative designs.

---

### `Dockerfile` (Giovanni)

```dockerfile
FROM python:3.10-slim
WORKDIR /app

# System deps needed by some Python packages (e.g. pyarrow, shap)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential gcc && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY tests/ ./tests/
COPY scripts/ ./scripts/
COPY config/ ./config/

# PYTHONPATH must include /app so `from src.xxx import yyy` works
ENV PYTHONPATH=/app

CMD ["python", "-m", "pytest", "tests/", "-v"]
```

---

### `docker-compose.yml` (Giovanni)

Define the following services on a single bridge network named `uba-network`.
All service names become the DNS hostnames inside the network.

| Service | Image | Key env vars | Ports |
|---------|-------|-------------|-------|
| `zookeeper` | `confluentinc/cp-zookeeper:7.5.0` | `ZOOKEEPER_CLIENT_PORT=2181` | — |
| `kafka` | `confluentinc/cp-kafka:7.5.0` | `KAFKA_ZOOKEEPER_CONNECT=zookeeper:2181`, `KAFKA_ADVERTISED_LISTENERS=PLAINTEXT://kafka:9092,PLAINTEXT_HOST://localhost:9092`, `KAFKA_LISTENER_SECURITY_PROTOCOL_MAP=PLAINTEXT:PLAINTEXT,PLAINTEXT_HOST:PLAINTEXT`, `KAFKA_OFFSETS_TOPIC_REPLICATION_FACTOR=1` | `9092:9092` |
| `spark` | `bitnami/spark:3.5` | `SPARK_MODE=master` (or worker — use standalone mode with one master) | `8080:8080` (UI) |
| `elasticsearch` | `docker.elastic.co/elasticsearch/elasticsearch:8.12.0` | `discovery.type=single-node`, `xpack.security.enabled=false`, `ES_JAVA_OPTS=-Xms512m -Xmx512m` | `9200:9200` |
| `kibana` | `docker.elastic.co/kibana/kibana:8.12.0` | `ELASTICSEARCH_HOSTS=http://elasticsearch:9200` | `5601:5601` |
| `redis` | `redis:7.2-alpine` | — | `6379:6379` |
| `mlflow` | `python:3.10-slim` (with mlflow installed via entrypoint script) | — | `5000:5000` |
| `ollama` | `ollama/ollama:latest` | — | `11434:11434` |
| `app` | build from `./Dockerfile` | all vars from `.env` file via `env_file: .env` | `8000:8000` |
| `prometheus` | `prom/prometheus:latest` | — | `9090:9090` |
| `grafana` | `grafana/grafana:latest` | — | `3000:3000` |

MLflow service command:
```yaml
command: >
  bash -c "pip install mlflow && mlflow server
  --backend-store-uri /mlflow/mlruns
  --default-artifact-root /mlflow/artifacts
  --host 0.0.0.0 --port 5000"
```

Volume mounts (all relative paths):
- `app`: `./src:/app/src`, `./tests:/app/tests`, `./scripts:/app/scripts`, `./data:/app/data`
- `spark`: `./src:/app/src`, `./data:/app/data`
- `prometheus`: `./config/prometheus/prometheus.yml:/etc/prometheus/prometheus.yml`
- `mlflow`: `mlflow_data:/mlflow`

Health checks:
- `kafka`: `kafka-topics.sh --bootstrap-server localhost:9092 --list`
- `elasticsearch`: `curl -f http://localhost:9200/_cluster/health`
- `redis`: `redis-cli ping`

---

### `.env.example` (Giovanni)

Exact content — copy the Environment Variables section above verbatim, with placeholder
values for any secrets. No actual secrets. Add comments explaining each var.
Add `RUNNING_IN_DOCKER=true` so application code can detect the runtime context.

---

### `config/kafka/topics.json` (Giovanni)

```json
{
  "topics": [
    {"name": "auth-events",    "partitions": 3, "replication_factor": 1},
    {"name": "file-events",    "partitions": 3, "replication_factor": 1},
    {"name": "network-events", "partitions": 3, "replication_factor": 1}
  ]
}
```

---

### `config/prometheus/prometheus.yml` (Giovanni)

Scrape the `app` container's `/metrics` endpoint (exposed by `prometheus-client`) every 15s.
Also scrape `kafka` JMX exporter if available. At minimum:

```yaml
global:
  scrape_interval: 15s

scrape_configs:
  - job_name: 'uba-app'
    static_configs:
      - targets: ['app:8000']
    metrics_path: '/metrics'

  - job_name: 'prometheus'
    static_configs:
      - targets: ['localhost:9090']
```

---

### `config/filebeat.yml` (Giovanni) — PLACEHOLDER ONLY

This file exists to document the production intent (shipping Linux host logs to Kafka)
but is **not wired into docker-compose until Phase 4+**. On Windows native machines,
Filebeat runs inside a Linux container with no access to Windows Event Logs, so it
cannot collect real system logs in dev. The synthetic `log_generator.py` is the data
source for Phases 1–3.

Create the file with the following content — all inputs commented out:

```yaml
# filebeat.yml — PLACEHOLDER — NOT ACTIVE until Phase 4+
#
# Production intent: ship Linux audit/syslog events to Kafka topics.
# In dev (Phases 1-3), data comes from scripts/log_generator.py instead.
#
# filebeat.inputs:
#   - type: log
#     paths:
#       - /var/log/auth.log
#       - /var/log/syslog
#
# output.kafka:
#   hosts: ["kafka:9092"]
#   topic: "auth-events"
#   partition.round_robin:
#     reachable_only: false
```

---

### `pytest.ini` (Giovanni)

```ini
[pytest]
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
addopts = -v --tb=short
log_cli = true
log_cli_level = INFO
```

---

### `scripts/kafka_setup.py` (Giovanni)

Uses `kafka.admin.KafkaAdminClient` and `kafka.admin.NewTopic`.

Algorithm:
1. Read `config/kafka/topics.json` to get topic definitions.
2. Connect to `KAFKA_BOOTSTRAP_SERVERS_EXTERNAL` (since this script may run from host or
   from `app` container — use `KAFKA_BOOTSTRAP_SERVERS_INTERNAL` when `RUNNING_IN_DOCKER=true`).
3. List existing topics; skip creation for any already present (idempotent).
4. Create missing topics with correct partition count and replication factor.
5. Log success or skip for each topic.
6. Close admin client.

No argparse needed — it's a one-shot setup script.

---

### `src/ingestion/kafka_producer.py` (Giovanni)

```python
TOPIC_ROUTING: dict[str, str] = {
    "login_success": "auth-events",
    "login_fail":    "auth-events",
    "process_exec":  "auth-events",
    "file_read":     "file-events",
    "file_write":    "file-events",
    "file_delete":   "file-events",
    "net_connect":   "network-events",
    "net_upload":    "network-events",
}

class KafkaEventProducer:
    """Thin wrapper around KafkaProducer that routes events to the correct topic."""

    def __init__(self, bootstrap_servers: str) -> None:
        # value_serializer: json.dumps → bytes (UTF-8)

    def send_event(self, event: dict) -> None:
        """Route event dict to the correct Kafka topic based on event_type."""
        # Raises ValueError if event_type not in TOPIC_ROUTING

    def flush(self) -> None:
        """Flush all pending messages."""

    def close(self) -> None:
        """Close the underlying KafkaProducer."""
```

---

### `src/ingestion/log_generator.py` (Giovanni)

```python
# Module-level constants
EVENT_TYPES: list[str] = [
    "login_success", "login_fail", "file_read", "file_write",
    "file_delete", "net_connect", "net_upload", "process_exec"
]
WORKING_HOURS: tuple[int, int] = (8, 18)    # 08:00–18:00 inclusive
MAX_BYTES: int = 1_000_000_000               # normalization ceiling

class LogGenerator:
    """Generates synthetic user behavior event streams."""

    def __init__(self, num_users: int, anomaly_rate: float = 0.05, seed: int = 42) -> None:
        # Store params; seed random + numpy

    def _pseudonymize(self, username: str) -> str:
        """HMAC-SHA256 of username → 'u_' + first 6 hex chars. Deterministic per seed."""

    def _generate_normal_session(self, user_id: str, start_ts: int) -> list[dict]:
        """
        Normal session rules:
        - Start with login_success
        - 5–20 events chosen from all types with weights favouring file_read, net_connect
        - Timestamps: start_ts + cumulative random intervals (10–300 seconds each)
        - hour_of_day biased toward WORKING_HOURS
        - End with login_fail or another login_success (session boundary is handled externally)
        - bytes in metadata: 0 for auth events, 100–50000 for file events, 500–5000 for net
        - resource: realistic Unix paths for file events, IPv4 for net events
        """

    def _generate_anomalous_session(self, user_id: str, start_ts: int) -> list[dict]:
        """
        Anomalous session rules (insider threat indicators):
        - Start with login_success at off-hours (00:00–06:00)
        - 20–50 events heavily skewed toward file_read, file_delete, net_upload
        - Large byte values (50 MB–500 MB) in net_upload events
        - Resources include sensitive paths (/etc/passwd, /backup/, credentials)
        - Compressed time deltas (bulk operations: 1–5 seconds between events)
        """

    def run(self, duration_s: int, producer: "KafkaEventProducer") -> None:
        """
        Main loop:
        1. Build user pool (num_users pseudonymized IDs).
        2. At random intervals (Poisson process, mean 2s), pick a random user.
        3. Decide normal vs anomalous based on anomaly_rate.
        4. Generate the session event list.
        5. Send each event via producer.send_event(); flush every 100 events.
        6. Stop after duration_s seconds.
        Log total events sent and anomaly session count at end.
        """
```

---

### `scripts/log_generator.py` (Giovanni)

CLI entry point. Uses `argparse`:

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--users` | int | 50 | Number of simulated users |
| `--duration` | int | 300 | Simulation duration in seconds |
| `--anomaly-rate` | float | 0.05 | Fraction of sessions that are anomalous |
| `--seed` | int | 42 | Random seed for reproducibility |

Constructs `KafkaEventProducer` (reads bootstrap servers from env), constructs
`LogGenerator`, calls `.run()`. Handles `KeyboardInterrupt` gracefully (flush + close).

---

### `src/processing/sessionizer.py` (Guri)

```python
class UserSessionizer:
    """Groups a flat chronological event stream into sessions per user."""

    def __init__(self, idle_timeout_minutes: int = 30) -> None:
        self.idle_timeout_ms: int = idle_timeout_minutes * 60 * 1000

    def sessionize(self, events: list[dict], user_id: str) -> list[dict]:
        """
        Pure function (no Spark). Input events MUST be sorted by timestamp ascending.
        Algorithm:
        1. If events is empty, raise ValueError.
        2. Start first session at events[0].
        3. For each subsequent event: if gap from previous > idle_timeout_ms, close
           current session and start a new one.
        4. Each session gets:
           - session_id: str(uuid.uuid4())
           - user_id: passed in
           - session_start: first event timestamp
           - session_end: last event timestamp
           - session_duration_s: (session_end - session_start) / 1000.0
           - events: list of raw event dicts in this session
           - total_events: len(events)
           - unique_event_types: len({e["event_type"] for e in events})
           - date: datetime.utcfromtimestamp(session_start/1000).strftime("%Y-%m-%d")
        Returns list of session dicts.
        """

    def batch_sessionize(self, events_df: "pyspark.sql.DataFrame") -> "pyspark.sql.DataFrame":
        """
        Spark batch version. Called from spark_pipeline.py on each micro-batch.
        Approach: use Spark's groupBy("user_id"), then apply a pandas UDF (applyInPandas)
        that sorts events by timestamp and calls self.sessionize().
        Output schema matches Sessionized Event schema (events stored as JSON string,
        to be parsed downstream; or use ArrayType of StructType).
        Write result to DATA_SESSIONS_PATH as Parquet, partitioned by ["date", "user_id"].
        This method does NOT return a DataFrame — it writes directly to Parquet and returns None.
        """
```

---

### `src/processing/features.py` (Guri)

```python
# Fixed encoding — DO NOT CHANGE (breaks LSTM input_size)
EVENT_TYPE_ENCODING: dict[str, int] = {
    "login_success": 0, "login_fail": 1, "file_read":  2, "file_write": 3,
    "file_delete":   4, "net_connect": 5, "net_upload": 6, "process_exec": 7,
}
SENSITIVE_KEYWORDS: list[str] = [
    "passwd", "shadow", "credentials", "backup", "private_key", ".ssh",
    "database", "dump", "export", "/etc/", "/proc/"
]
MAX_BYTES: float = 1_000_000_000.0   # 1 GB normalization ceiling
FEATURE_DIM: int = 5                  # FIXED — must match LSTM input_size

class FeatureEngineer:
    """Transforms a Sessionized Event dict into a fixed-width Feature Vector."""

    def __init__(self, sequence_length: int = 50) -> None:
        self.sequence_length = sequence_length

    def _encode_event_type(self, event_type: str) -> int:
        """Return encoded int; return len(EVENT_TYPE_ENCODING) for unknown types."""

    def _resource_sensitivity(self, resource: str) -> float:
        """Return 1.0 if resource contains any SENSITIVE_KEYWORDS substring, else 0.0."""

    def _bytes_normalized(self, metadata: dict) -> float:
        """Extract 'bytes' from metadata dict; clamp to [0, MAX_BYTES]; divide by MAX_BYTES."""

    def extract_features(self, session: dict) -> dict:
        """
        Input: one Sessionized Event dict.
        Output: Feature Vector dict (see Key Data Schemas).
        Per-event feature extraction:
          - event_type_encoded: self._encode_event_type(event["event_type"])
          - time_delta_s: (event["timestamp"] - prev["timestamp"]) / 1000.0
                          Use 0.0 for the first event in the session.
          - hour_of_day: datetime.utcfromtimestamp(event["timestamp"] / 1000).hour
          - resource_sensitivity: self._resource_sensitivity(event["resource"])
          - bytes_normalized: self._bytes_normalized(event["metadata"])
        Sequence is truncated at seq_len from the END (keep most recent events).
        seq_len = min(len(events), self.sequence_length)
        label: pass through from session["label"] if present, else None.
        """
```

---

### `src/processing/spark_pipeline.py` (Guri)

```python
# Entry point when run as: docker-compose exec spark python /app/src/processing/spark_pipeline.py

def create_spark_session() -> SparkSession:
    """
    Build SparkSession with Kafka connector jar.
    Package: org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0
    Set spark.sql.shuffle.partitions=8 for local dev.
    """

def get_kafka_stream(spark: SparkSession) -> DataFrame:
    """
    Read from all 3 Kafka topics (comma-separated in .option("subscribe")).
    Bootstrap servers from env KAFKA_BOOTSTRAP_SERVERS_INTERNAL.
    startingOffsets="latest".
    Parse value column from bytes → JSON using from_json() with the Kafka Event schema.
    Add "topic" column to distinguish event sources.
    Return the streaming DataFrame.
    """

def process_batch(batch_df: DataFrame, epoch_id: int) -> None:
    """
    Callback for foreachBatch writer.
    1. Convert Spark DataFrame rows to list[dict].
    2. Group by user_id.
    3. For each user, call UserSessionizer().sessionize().
    4. For each session, call FeatureEngineer().extract_features().
    5. Write sessions Parquet to DATA_SESSIONS_PATH (partitioned by date/user_id).
    6. Write feature vectors Parquet to DATA_SESSIONS_PATH/features/ (same partitioning).
    Log batch size and session count.
    """

def main() -> None:
    spark = create_spark_session()
    stream_df = get_kafka_stream(spark)
    query = (stream_df.writeStream
        .foreachBatch(process_batch)
        .trigger(processingTime="30 seconds")
        .option("checkpointLocation", "/app/data/checkpoints")
        .start())
    query.awaitTermination()
```

---

### `scripts/processing/data_quality.py` (Guri)

Standalone script that reads Parquet from `DATA_SESSIONS_PATH` and prints a quality report:
- Row count, null count per column
- Distribution of session_duration_s (min, max, mean, p95)
- Distribution of total_events per session
- Fraction of sessions with label=1 (anomaly rate)
- Any Feature Vector rows where sequence contains NaN

No Spark needed — use `pyarrow.parquet` directly. Output as formatted log lines.

---

### `src/models/data_loader.py` (Angelica)

```python
import torch
from torch.utils.data import Dataset, DataLoader
import pyarrow.parquet as pq
import numpy as np

FEATURE_NAMES: list[str] = [
    "event_type_encoded", "time_delta_s", "hour_of_day",
    "resource_sensitivity", "bytes_normalized"
]

class SessionDataset(Dataset):
    """PyTorch Dataset over feature-vector Parquet files."""

    def __init__(
        self,
        parquet_path: str,
        sequence_length: int = 50,
        feature_dim: int = 5,
        label_filter: int | None = None   # None=all, 0=normal only, 1=anomaly only
    ) -> None:
        """
        Load Parquet into memory. Filter by label if label_filter is set.
        Store as list of (padded_sequence: np.ndarray[seq_len, feature_dim], label: int).
        Padding: zero-pad at the END to reach sequence_length.
        Truncation: keep the LAST sequence_length events (most recent behaviour).
        Label: -1 when session["label"] is None (inference mode).
        """

    def __len__(self) -> int: ...

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        """Returns (float32 tensor [seq_len, feature_dim], label int)."""

def get_dataloader(
    parquet_path: str,
    batch_size: int = 64,
    shuffle: bool = True,
    sequence_length: int = 50,
    feature_dim: int = 5,
    label_filter: int | None = None,
    num_workers: int = 0,    # 0 = main process only (safe for Docker on Windows)
) -> DataLoader:
    """Convenience factory that returns a configured DataLoader."""
```

---

### `src/models/lstm_autoencoder.py` (Angelica)

```python
import torch
import torch.nn as nn

class LSTMEncoder(nn.Module):
    """Maps input sequence [batch, seq_len, input_size] → latent vector [batch, latent_size]."""

    def __init__(
        self,
        input_size: int = 5,
        hidden_size: int = 64,
        latent_size: int = 32,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        # nn.LSTM(input_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        # nn.Linear(hidden_size, latent_size)
        # nn.Tanh() activation on latent projection

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Run LSTM; take hidden state of final layer at last timestep: output[:, -1, :]
        # Project to latent_size via linear + tanh
        # Returns [batch, latent_size]


class LSTMDecoder(nn.Module):
    """Maps latent vector [batch, latent_size] → reconstructed sequence [batch, seq_len, output_size]."""

    def __init__(
        self,
        latent_size: int = 32,
        hidden_size: int = 64,
        output_size: int = 5,
        seq_len: int = 50,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        # nn.Linear(latent_size, hidden_size)  ← project latent to hidden before LSTM
        # nn.LSTM(hidden_size, hidden_size, num_layers, batch_first=True, dropout=dropout)
        # nn.Linear(hidden_size, output_size)
        self.seq_len = seq_len

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # Project z → [batch, hidden_size], repeat seq_len times → [batch, seq_len, hidden_size]
        # Pass through LSTM → [batch, seq_len, hidden_size]
        # Project each timestep to output_size
        # Returns [batch, seq_len, output_size]


class LSTMAutoencoder(nn.Module):
    """Full autoencoder: encode then decode. Used for training and anomaly scoring."""

    def __init__(
        self,
        input_size: int = 5,
        hidden_size: int = 64,
        latent_size: int = 32,
        seq_len: int = 50,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        self.encoder = LSTMEncoder(...)
        self.decoder = LSTMDecoder(...)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns reconstruction [batch, seq_len, input_size]."""

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Returns latent [batch, latent_size]. Used by SHAP explainer."""

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """MSE per sample. Returns shape [batch] (mean over seq_len and feature_dim)."""
        # F.mse_loss(self.forward(x), x, reduction="none").mean(dim=[1, 2])
```

---

### `src/models/trainer.py` (Angelica)

```python
class AutoencoderTrainer:
    """Manages the LSTM-Autoencoder training loop with MLflow logging and early stopping."""

    def __init__(
        self,
        model: LSTMAutoencoder,
        train_loader: DataLoader,
        val_loader: DataLoader,
        mlflow_experiment: str = "uba-lstm-autoencoder",
        device: str = "cpu",
    ) -> None:
        # Set up MLflow tracking URI from env MLFLOW_TRACKING_URI_INTERNAL
        # or MLFLOW_TRACKING_URI_EXTERNAL depending on RUNNING_IN_DOCKER

    def train(
        self,
        epochs: int = 50,
        learning_rate: float = 1e-3,
        patience: int = 10,
    ) -> str:
        """
        Training contract:
        - Only use samples with label == 0 (normal) OR label == -1 from train_loader.
          Anomalous samples are excluded from autoencoder training so the model
          learns only normal behaviour patterns.
        - Optimizer: Adam(lr=learning_rate)
        - Loss: MSELoss (reconstruction)
        - Early stopping: track val_loss; if no improvement for `patience` epochs, stop.
        - MLflow run:
            - Log params: epochs, lr, patience, hidden_size, latent_size, seq_len
            - Log metrics per epoch: train_loss, val_loss
            - On best val_loss: mlflow.pytorch.log_model(model, "lstm_autoencoder")
        - Return: mlflow run_id string
        """
```

---

### `src/models/anomaly_scorer.py` (Angelica)

```python
class AnomalyScorer:
    """Normalizes LSTM reconstruction error to a [0, 1] anomaly score."""

    def __init__(
        self,
        model: LSTMAutoencoder,
        threshold_percentile: float = 95.0,
        device: str = "cpu",
    ) -> None:
        self.max_error: float | None = None   # set by fit_threshold()

    def fit_threshold(self, normal_loader: DataLoader) -> float:
        """
        Pass all normal-class batches through the model.
        Collect reconstruction errors (one per sample).
        Set self.max_error = np.percentile(errors, threshold_percentile).
        Return self.max_error.
        This must be called before score() — raises RuntimeError if not.
        """

    def score(self, x: torch.Tensor) -> list[float]:
        """
        Compute reconstruction_error for each sample in x.
        lstm_score[i] = min(error[i] / self.max_error, 1.0)
        Returns list of floats ∈ [0.0, 1.0].
        """

    @classmethod
    def load_from_mlflow(cls, run_id: str, device: str = "cpu") -> "AnomalyScorer":
        """Load model from MLflow artifact, instantiate scorer. max_error must be refitted."""
```

---

### `src/models/c3p_miner.py` (Angelica)

**C3P algorithm background:**
Contiguous Contextual Pattern (C3P) mining treats a user session as an ordered sequence
of event_type tokens. A *contiguous pattern* is any consecutive sub-sequence of length k
within that sequence. The **ABC (Antecedent-Behavior-Consequence)** framing scores each
event by the context of what preceded (A) and what followed (C) it in known-normal
sessions. Rare or never-before-seen ABC triples get high anomaly contribution.

```python
class C3PMiner:
    """
    Mines contiguous event-type patterns from session sequences and scores new
    sessions against the learned frequency distribution stored in Redis.
    """

    def __init__(
        self,
        redis_client: "redis.Redis",
        min_pattern_length: int = 2,
        max_pattern_length: int = 5,
        redis_key_prefix: str = "c3p:",
        total_sessions_key: str = "c3p:__total_sessions__",
    ) -> None: ...

    def _pattern_key(self, pattern: tuple[str, ...]) -> str:
        """Redis key: 'c3p:' + ':'.join(pattern)."""

    def extract_patterns(self, event_sequence: list[str]) -> list[tuple[str, ...]]:
        """
        All contiguous subsequences of length min_pattern_length..max_pattern_length.
        Example: ["A","B","C","D"], min=2, max=3 →
          ("A","B"), ("B","C"), ("C","D"), ("A","B","C"), ("B","C","D")
        """

    def fit(self, sessions: list[list[str]]) -> None:
        """
        For each session's event_type sequence, extract all patterns and increment
        their Redis counters (INCR command).
        Also INCR total_sessions_key by len(sessions).
        This method is additive — calling fit() again adds to existing counts.
        """

    def score_session(self, event_sequence: list[str]) -> float:
        """
        Algorithm:
        1. Extract all patterns from event_sequence.
        2. For each pattern, GET its count from Redis (0 if missing).
        3. total_sessions = GET total_sessions_key (default 1 to avoid div/0).
        4. frequency[p] = count[p] / total_sessions
        5. novelty[p] = 1.0 - min(frequency[p] / MAX_EXPECTED_FREQUENCY, 1.0)
           where MAX_EXPECTED_FREQUENCY = 1.0 (fully saturated pattern)
        6. c3p_score = mean(novelty) across all patterns extracted.
        7. If event_sequence has fewer than min_pattern_length events, return 0.5 (neutral).
        Returns float ∈ [0.0, 1.0].
        """
```

---

### `src/models/ctgan_augmenter.py` (Angelica)

```python
import pandas as pd
from sdv.single_table import CTGANSynthesizer
from sdv.metadata import SingleTableMetadata

FEATURE_COLUMNS: list[str] = [
    "event_type_encoded", "time_delta_s", "hour_of_day",
    "resource_sensitivity", "bytes_normalized"
]

class CTGANAugmenter:
    """
    Trains a CTGAN on the flat feature representation of anomalous sessions
    and generates synthetic minority-class samples for training data balancing.

    Usage flow:
    1. Flatten anomalous Feature Vectors (each timestep becomes one row).
    2. Call fit() to train CTGAN on those rows.
    3. Call augment_dataset() to add synthetic anomalous rows.
    4. Pass augmented dataset to trainer.
    """

    def __init__(self, epochs: int = 100, batch_size: int = 500) -> None:
        self._synthesizer: CTGANSynthesizer | None = None

    def fit(self, anomalous_features: pd.DataFrame) -> None:
        """
        Input: DataFrame with columns = FEATURE_COLUMNS, each row = one timestep
        from an anomalous session.
        Builds SingleTableMetadata (all columns numerical).
        Trains CTGANSynthesizer(epochs=self.epochs, batch_size=self.batch_size).
        Stores fitted synthesizer in self._synthesizer.
        """

    def generate(self, n_samples: int) -> pd.DataFrame:
        """
        Generate n_samples synthetic rows from the fitted CTGAN.
        Clamp generated values:
          - event_type_encoded: round to nearest int, clip to [0, 7]
          - time_delta_s: clip to [0, 3600]
          - hour_of_day: round to int, clip to [0, 23]
          - resource_sensitivity: clip to [0.0, 1.0]
          - bytes_normalized: clip to [0.0, 1.0]
        Returns DataFrame with FEATURE_COLUMNS.
        """

    def augment_dataset(
        self,
        normal_df: pd.DataFrame,
        anomalous_df: pd.DataFrame,
        target_anomaly_ratio: float = 0.20,
    ) -> pd.DataFrame:
        """
        Calculate how many synthetic anomalous rows are needed so that
        anomalous / (normal + anomalous) ≈ target_anomaly_ratio.
        Generate that many rows, concatenate, shuffle, return.
        If CTGAN not fitted, call self.fit(anomalous_df) first.
        """
```

---

### `src/models/ensemble.py` (Angelica)

```python
from dataclasses import dataclass

@dataclass
class EnsembleResult:
    lstm_score: float
    c3p_score: float
    ensemble_score: float
    threshold: float
    is_anomaly: bool


class EnsembleScorer:
    """Merges LSTM and C3P scores into a single ensemble decision."""

    def __init__(
        self,
        lstm_weight: float | None = None,
        c3p_weight: float | None = None,
        threshold: float | None = None,
    ) -> None:
        """
        Read weights and threshold from env vars if not provided:
          ENSEMBLE_LSTM_WEIGHT, ENSEMBLE_C3P_WEIGHT, ANOMALY_THRESHOLD
        Validate: abs(lstm_weight + c3p_weight - 1.0) < 1e-6 else raise ValueError.
        """

    def score(self, lstm_score: float, c3p_score: float) -> EnsembleResult:
        """
        ensemble_score = lstm_weight * lstm_score + c3p_weight * c3p_score
        is_anomaly = ensemble_score >= threshold
        Clamp both input scores to [0, 1] before computing.
        """
```

---

### `src/models/shap_explainer.py` (Angelica)

```python
import shap
import torch
import numpy as np

FEATURE_NAMES: list[str] = [
    "event_type_encoded", "time_delta_s", "hour_of_day",
    "resource_sensitivity", "bytes_normalized"
]

class SHAPExplainer:
    """
    Computes per-feature SHAP attributions for LSTM encoder output.
    Uses shap.GradientExplainer (compatible with PyTorch nn.Module).
    """

    def __init__(
        self,
        model: "LSTMAutoencoder",
        background_tensor: torch.Tensor,   # representative normal samples [n, seq_len, 5]
        device: str = "cpu",
        top_k: int = 3,
    ) -> None:
        # shap.GradientExplainer(model.encode, background_tensor)
        self.top_k = top_k

    def explain(self, input_tensor: torch.Tensor) -> dict[str, float]:
        """
        Compute SHAP values for input_tensor [1, seq_len, 5].
        Steps:
        1. explainer.shap_values(input_tensor) → shape [1, seq_len, 5]
        2. Average absolute SHAP values across timesteps → shape [5]
        3. Map index → FEATURE_NAMES
        4. Sort by abs(value) descending, return top_k as dict {name: float}
        Must be deterministic given the same input (GradientExplainer is deterministic).
        """
```

---

### `src/models/llm_explainer.py` (Angelica)

```python
import os
import json
import logging
import requests

logger = logging.getLogger(__name__)

# Prompt template — DO NOT change field order (SOC analysts read this)
_PROMPT_TEMPLATE = """You are a cybersecurity analyst assistant reviewing a user behavior alert.

Session details:
- Last 5 events: {event_sequence}
- Anomaly score: {ensemble_score:.2f} (threshold: {threshold:.2f})
- Top contributing features (SHAP): {shap_attribution}

In 2-3 sentences, explain why this behavioral pattern is suspicious and what insider threat \
scenario it may indicate. Be specific and concise."""


def generate_explanation(
    event_sequence: list[str],
    ensemble_score: float,
    shap_attribution: dict[str, float],
    threshold: float,
) -> str:
    """
    Send prompt to Ollama and return a natural-language explanation string.

    Never raises an exception — always returns a string.
    Fallback (LLM_FALLBACK_EXPLANATION env var) is returned on:
      - requests.exceptions.Timeout
      - requests.exceptions.ConnectionError
      - HTTP status != 200
      - JSON parse error in response
      - Any other unexpected exception (log it as ERROR)

    Ollama API: POST {OLLAMA_URL}/api/generate
    Body: {"model": LLM_MODEL, "prompt": str, "stream": false}
    Extract response["response"] from the JSON reply.
    Timeout: int(LLM_TIMEOUT_SECONDS)
    """
```

---

### `src/api/main.py` (Angelica)

```python
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uuid, datetime

app = FastAPI(title="UBA Insider Threat Detection API", version="1.0.0")

# ── Request / Response models ──────────────────────────────────────────────

class PredictRequest(BaseModel):
    session_id: str
    user_id: str
    sequence: list[list[float]]   # [[f0,f1,f2,f3,f4], ...] length=seq_len
    seq_len: int
    top_events: list[str]         # last ≤5 event_type strings for C3P and LLM prompt

class AlertResponse(BaseModel):
    alert_id: str
    timestamp: str                # ISO 8601
    user_id: str
    session_id: str
    lstm_score: float
    c3p_score: float
    ensemble_score: float
    threshold: float
    is_anomaly: bool
    top_events: list[str]
    explanation: str
    shap_attribution: dict[str, float]

# ── Startup: load models once ──────────────────────────────────────────────
# Use FastAPI lifespan (asynccontextmanager) or @app.on_event("startup")
# Load LSTMAutoencoder from MLflow (run_id from env var MLFLOW_RUN_ID).
# Instantiate AnomalyScorer, C3PMiner (with Redis client), EnsembleScorer, SHAPExplainer.
# Store in app.state so endpoint handlers can access.

# ── Endpoints ─────────────────────────────────────────────────────────────

@app.post("/predict", response_model=AlertResponse)
async def predict(request: PredictRequest) -> AlertResponse:
    """
    Pipeline (MUST follow this order — see Architecture Decisions #13, #14):
    1. Convert request.sequence to float32 Tensor [1, seq_len, 5].
    2. lstm_score = AnomalyScorer.score(tensor)[0]
    3. c3p_score = C3PMiner.score_session(request.top_events)
    4. result = EnsembleScorer.score(lstm_score, c3p_score)  ← is_anomaly set HERE
    5. If result.is_anomaly:
         shap_attribution = SHAPExplainer.explain(tensor)
         explanation = generate_explanation(top_events, ensemble_score, shap_attribution, threshold)
       Else:
         shap_attribution = {}
         explanation = ""
    6. Build AlertResponse; write to Elasticsearch index ES_INDEX_ALERTS.
    7. Return AlertResponse.
    """

@app.get("/health")
async def health() -> dict:
    """Returns {"status": "ok", "version": "1.0.0"}. No auth required."""

@app.get("/metrics")
async def metrics() -> str:
    """Expose Prometheus metrics via prometheus_client.generate_latest()."""
```

---

### `tests/conftest.py` (Giovanni)

```python
import pytest
import torch
import time
from unittest.mock import MagicMock

# ── Fixed constants used across test suites ────────────────────────────────
BASE_TS = 1_700_000_000_000   # 2023-11-14 ~22:13 UTC in ms
USER_ID = "u_a3f9b2"
SESSION_ID = "550e8400-e29b-41d4-a716-446655440000"

@pytest.fixture
def sample_events() -> list[dict]:
    """10 sequential raw Kafka events for user u_a3f9b2. Seed=42 implied by fixed values."""
    events = []
    types = ["login_success","file_read","file_read","net_connect",
             "file_write","file_read","net_upload","file_delete","net_connect","login_fail"]
    for i, etype in enumerate(types):
        events.append({
            "timestamp": BASE_TS + i * 60_000,    # 1 minute apart
            "user_id": USER_ID,
            "event_type": etype,
            "resource": f"/data/file_{i}.txt",
            "source_ip": "10.0.0.1",
            "metadata": {"bytes": i * 1000, "pc": "PC-001"},
        })
    return events

@pytest.fixture
def sample_session(sample_events) -> dict:
    """One Sessionized Event dict wrapping sample_events."""
    return {
        "session_id": SESSION_ID,
        "user_id": USER_ID,
        "session_start": BASE_TS,
        "session_end": BASE_TS + 9 * 60_000,
        "session_duration_s": 540.0,
        "events": sample_events,
        "total_events": 10,
        "unique_event_types": 6,
        "date": "2023-11-14",
        "label": 0,
    }

@pytest.fixture
def sample_feature_vector(sample_session) -> dict:
    """Feature Vector dict produced from sample_session."""
    seq = [[i, 60.0 if i > 0 else 0.0, 22, 0.0, min(i * 1000 / 1e9, 1.0)]
           for i in range(10)]
    return {
        "session_id": SESSION_ID,
        "user_id": USER_ID,
        "sequence": seq,
        "seq_len": 10,
        "label": 0,
    }

@pytest.fixture
def sample_tensor() -> torch.Tensor:
    """Zero-padded float32 tensor [1, 50, 5] with 10 real timesteps filled in."""
    t = torch.zeros(1, 50, 5, dtype=torch.float32)
    for i in range(10):
        t[0, i, 0] = float(i % 8)
        t[0, i, 1] = 0.0 if i == 0 else 60.0
        t[0, i, 2] = 22.0
    return t

@pytest.fixture
def mock_redis() -> MagicMock:
    """Mock redis.Redis with get/set/incr methods."""
    r = MagicMock()
    r.get.return_value = None
    r.incr.return_value = 1
    return r

@pytest.fixture
def mock_ollama_200(requests_mock) -> None:
    """Mock successful Ollama response."""
    ollama_url = "http://localhost:11434"
    requests_mock.post(
        f"{ollama_url}/api/generate",
        json={"response": "Suspicious off-hours bulk file deletion detected."},
    )

@pytest.fixture
def mock_ollama_503(requests_mock) -> None:
    """Mock Ollama service unavailable."""
    ollama_url = "http://localhost:11434"
    requests_mock.post(f"{ollama_url}/api/generate", status_code=503)
```

---

### Test files — key assertions (Giovanni writes these)

**`tests/test_ingestion/test_log_generator.py`**
- `test_generates_all_eight_event_types`: run generator for 60s with 10 users; assert all 8 event types appear.
- `test_timestamps_are_sequential_within_session`: for any generated session, assert timestamps strictly increasing.
- `test_anomaly_rate_within_tolerance`: generate 1000 sessions; assert anomaly fraction within ±2% of configured rate.
- `test_pseudonymized_user_id_format`: assert user_id matches regex `^u_[0-9a-f]{6}$`.

**`tests/test_ingestion/test_kafka_connection.py`**
- `test_producer_routes_login_to_auth_events`: mock KafkaProducer; assert `send()` called with topic="auth-events".
- `test_producer_routes_file_read_to_file_events`: same pattern for file-events.
- `test_producer_raises_on_unknown_event_type`: assert ValueError raised.

**`tests/test_processing/test_sessionization.py`**
- `test_session_split_on_idle_timeout`: inject two event clusters separated by >30 min; assert 2 sessions returned.
- `test_session_id_is_unique_uuid4`: generate 100 sessions; assert all session_ids unique and UUID4 format.
- `test_single_event_session_is_valid`: 1-event input → 1 session, duration=0.0.
- `test_empty_events_raises_value_error`: empty list → ValueError.

**`tests/test_processing/test_feature_extraction.py`**
- `test_time_delta_first_event_is_zero`: first event always has time_delta_s=0.0.
- `test_event_type_encoding_consistent`: same event_type always → same integer.
- `test_no_nan_in_output`: call extract_features on 100 random sessions; assert no NaN.
- `test_seq_len_matches_event_count_up_to_max`: sessions with 3 events → seq_len=3; with 60 events → seq_len=50.

**`tests/test_models/test_model_architecture.py`**
- `test_encoder_output_shape`: encoder(sample_tensor) → shape [1, 32].
- `test_decoder_output_shape`: decoder(latent) → shape [1, 50, 5].
- `test_autoencoder_roundtrip_shape`: autoencoder(sample_tensor) → shape [1, 50, 5].
- `test_reconstruction_error_shape`: reconstruction_error(sample_tensor) → shape [1].
- `test_reconstruction_error_is_nonnegative`: assert (error >= 0).all().

**`tests/test_models/test_shap_explainer.py`**
- `test_attribution_keys_match_feature_names`: assert output dict keys == FEATURE_NAMES subset.
- `test_output_is_deterministic`: call explain() twice with same input; assert same result.
- `test_top_k_limit_respected`: assert len(result) == top_k.

**`tests/test_models/test_llm_explainer.py`**
- `test_returns_nonempty_string_on_success` (uses `mock_ollama_200`): assert isinstance(result, str) and len > 0.
- `test_fallback_on_503` (uses `mock_ollama_503`): assert result == LLM_FALLBACK_EXPLANATION.
- `test_fallback_on_timeout`: mock requests to raise Timeout; assert result == fallback.
- `test_never_raises_exception`: mock all failure modes; assert no exception propagates.

---

## Comments and Clarifications for the Team

### On C3P vs. Standard Sequence Anomaly Detection
C3P is not an off-the-shelf algorithm in any Python library. The `pymining` package
provides general sequence mining utilities but not ABC-framed scoring. The implementation
in `c3p_miner.py` must be written from scratch using Redis as the pattern store.
The key insight: **a session is anomalous if it contains patterns rarely or never seen
in normal training sessions**. Redis stores (pattern → count) pairs; low-count patterns
score high. This is a tf-idf-style inverse-frequency approach applied to event subsequences.

### On CTGAN — Adversarial Validation (Phase 4) and Future Classifier (Phase 7+)
CTGAN cannot feed the autoencoder training set — the autoencoder must train on normal
data only or it loses its detection signal. CTGAN has two distinct roles:

**Phase 4 — Adversarial validation:**
After the autoencoder is trained, generate synthetic anomalous sessions with CTGAN and
run them through the full pipeline. Confirm that `ensemble_score` comes out high (above
threshold). This answers "does our model actually catch synthetic bad behaviour?" without
needing real malicious examples. `ctgan_augmenter.py` generates timestep-level rows
(5 features per row), which are assembled into sequences and scored. This is the ONLY
use of CTGAN in Phase 4.

**Phase 7+ — Supervised classifier (out of scope for current build):**
CTGAN-generated anomalous samples can later serve as minority-class training data for a
supplementary supervised classifier layered on top of the ensemble. Do not build this now.

### On SHAP with LSTM
`shap.GradientExplainer` works with PyTorch modules by computing gradients of the output
with respect to the input. We apply it to `model.encode` (not the full autoencoder),
because the latent representation is the bottleneck that captures behavioural deviation.
A background dataset of ~100 normal sessions must be passed at construction time. The
output SHAP values have shape [1, seq_len, 5]; averaging over seq_len collapses the
temporal dimension and gives per-feature global importance for that session.

### On the Spark–Sessionizer Integration
The `batch_sessionize` method in `sessionizer.py` uses Spark's `applyInPandas` API.
This requires defining a Pandas UDF output schema. The schema must match the
Sessionized Event schema. The `events` column is stored as a JSON string (not a
Parquet ArrayType) for simplicity in Phase 3 — this avoids complex nested-schema
issues with Spark 3.5 on the bitnami image. `features.py` must parse this JSON string
back to a list when loading sessions.

### On the Redis Pattern Store in Tests
All C3P tests must mock Redis using `mock_redis` fixture from conftest.py. Tests must
never connect to a live Redis instance. The C3PMiner constructor should accept a
`redis_client` argument (dependency injection) rather than building its own client
internally, to make this easy.

### On MLflow Model Loading in the API
`src/api/main.py` loads the LSTM model at startup via MLflow. The `MLFLOW_RUN_ID`
environment variable must be set before starting the API server. In development, this
is the run_id printed at the end of `trainer.py`'s `train()` method. The startup code
should fail fast with a clear error message if the env var is missing or the run_id is
invalid — this is a hard dependency.

### On Docker Networking for Windows
On Windows with Docker Desktop, the bridge network works correctly for container-to-
container communication. However, **host.docker.internal** is needed if a container
needs to reach the Windows host machine (rare in this project). Never use 127.0.0.1
inside a container to mean the host. If you need to reach the Windows host from inside
a container, use `host.docker.internal` as the hostname.

### Phase Dependency Summary
```
Phase 1 (Infra) → Phase 2 (Ingest) → Phase 3 (Process) → Phase 4 (Train)
                                                        → Phase 5 (Ensemble)  ← after Phase 4
                                                        → Phase 6 (XAI)       ← after Phase 4+5
                                                        → Phase 7 (API)       ← after Phase 4+5+6
                                                        → Phase 8 (CERT val)  ← after Phase 7
```
