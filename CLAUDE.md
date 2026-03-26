# CLAUDE.md — Hybrid UBA Insider Threat Detection System

This file tells Claude Code everything it needs to know to work on this project.
Read this entire file before writing or editing any code.

---

## Project Overview

**What this is:** A real-time, hybrid User Behavior Analytics (UBA) pipeline for detecting
insider threats in enterprise environments. It combines:
- **LSTM-Autoencoder** — detects temporal anomalies in user behavior sequences
- **C3P (Contiguous Contextual Pattern mining)** — scores behavioral context via
  contiguous trigram (ABC: Antecedent-Behavior-Consequence) pattern analysis
- **CTGAN** — adversarial validation only: verifies that synthetic/training data has good
  distributional coverage. Never used for training augmentation. Never called from trainer.py.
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
   - Kafka broker → `kafka:29092` (inside containers) / `localhost:9092` (from host)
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
docker-compose exec app python /app/scripts/log_generator.py synthetic --users 50 --duration 300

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
│   │   ├── c3p_miner.py             # contiguous trigram pattern mining, ABC scoring
│   │   ├── ctgan_augmenter.py       # CTGAN adversarial validation (NEVER training augmentation)
│   │   ├── ensemble.py              # weighted merge of LSTM score + C3P score
│   │   ├── shap_explainer.py        # SHAP feature attribution → per-feature importance
│   │   └── llm_explainer.py        # Ollama client → natural language explanation
│   │
│   └── api/                         ← Angelica only
│       ├── __init__.py
│       └── main.py                  # FastAPI: POST /predict, GET /health, GET /sessions/{id}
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
│   ├── test_models/
│   │   ├── test_data_preparation.py
│   │   ├── test_model_architecture.py
│   │   ├── test_anomaly_scorer.py
│   │   ├── test_c3p_miner.py
│   │   ├── test_ctgan_augmenter.py
│   │   ├── test_ensemble.py
│   │   ├── test_shap_explainer.py
│   │   └── test_llm_explainer.py
│   ├── test_api/                        ← Giovanni only
│   │   └── test_api.py                  # POST /predict, GET /health, GET /sessions/{id} (mocked model)
│   └── test_e2e/                        ← Giovanni only
│       └── test_pipeline_e2e.py         # full stack: Kafka → Spark → Model → API → alert
│
└── data/                            ← Giovanni manages; never commit data files
    ├── raw/
    │   ├── normal/              # normal synthetic sessions (training)
    │   └── anomalous/           # anomalous synthetic sessions (validation only)
    └── sessions/                # Parquet output from sessionizer
```

---

## Dataset Strategy

Development uses two datasets in sequence:

### Phase 1–3: Synthetic data from Log Simulator
Giovanni's `log_generator.py` generates realistic events. The simulator must produce:
- **Normal sessions:** varied event types, realistic time patterns, working hours bias
  → stored in `data/raw/normal/`
- **Anomalous sessions:** off-hours activity, mass file access, unusual destinations
  → stored in `data/raw/anomalous/` (used for validation, NEVER for training)
- **Anomaly rate:** configurable, default 5% of sessions

**CRITICAL: The LSTM-Autoencoder trains ONLY on normal data** (`data/raw/normal/`).
Anomalous data in `data/raw/anomalous/` is held out for validation (computing F1,
precision, recall). This is the standard autoencoder anomaly detection approach — the
model learns "what normal looks like" and flags deviations.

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

The `log_generator.py` CERT adapter (built in Task 1.3, already merged to master) produces
identical JSON schema to the synthetic generator — Spark and the model do not know
which source is active.

---

## Tech Stack

| Layer | Technology | Notes |
|-------|-----------|-------|
| Language | Python 3.10+ | Primary; PySpark uses Python API |
| Package manager | pip + requirements.txt | PyCharm default; no conda or Poetry |
| Streaming | Apache Kafka | Topics: `auth-events`, `file-events`, `network-events` |
| Processing | Apache Spark Structured Streaming | Runs in Docker only — never natively on Windows |
| Deep Learning | PyTorch | LSTM-Autoencoder (2-layer unidirectional, dropout 0.2) |
| Pattern Mining | Python custom + pymining | C3P contiguous trigram miner with Laplace-smoothed surprisal scoring |
| Synthetic Data | SDV / CTGAN | Adversarial validation only — never training augmentation |
| Storage | Parquet (local dev) / S3 (cloud) | Partitioned by `date` / `user_id` |
| Pattern Store | Redis | C3P trigram frequency store + percentile curves |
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

### Flattened Feature Vector (DataFrame — input/output of ctgan_augmenter.py)
```python
# Each session is flattened from [seq_len, 5] to [250] columns (50 timesteps × 5 features)
# Column naming convention: f_{timestep}_{feature_index}
# e.g., f_0_0 = timestep 0, event_type_encoded
#       f_0_1 = timestep 0, time_delta_s
#       f_49_4 = timestep 49, bytes_normalized
# Accompanying label column: "label" (0=normal, 1=anomaly)
# Used ONLY for CTGAN adversarial validation, never for training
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

**Internal port: `kafka:29092`** — this is the Docker internal listener.
**External port: `localhost:9092`** — this is the host-facing listener.
Never mix these up. Use env vars.

---

## Environment Variables

All config lives in `.env` (never committed). Use `.env.example` as the template.
Code must read these via `os.getenv()` — never hardcode values.

```bash
# ── Kafka ──────────────────────────────────────────────
KAFKA_BOOTSTRAP_SERVERS_INTERNAL=kafka:29092     # inside Docker network (internal listener)
KAFKA_BOOTSTRAP_SERVERS_EXTERNAL=localhost:9092  # from host / tests (external listener)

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

# ── LSTM model config ──────────────────────────────────
LSTM_SEQUENCE_LENGTH=50          # timesteps per input sequence
LSTM_FEATURE_DIM=5               # features per timestep — FIXED
LSTM_HIDDEN_DIM=64
LSTM_LATENT_DIM=32
LSTM_NUM_LAYERS=2                # stacked LSTM layers in encoder/decoder
LSTM_DROPOUT=0.2                 # dropout between LSTM layers
LSTM_BIDIRECTIONAL=false         # unidirectional — temporal order matters

# ── Training config ────────────────────────────────────
TRAIN_OPTIMIZER=adam
TRAIN_LEARNING_RATE=0.001
TRAIN_BATCH_SIZE=64
TRAIN_MAX_EPOCHS=100
TRAIN_EARLY_STOPPING_PATIENCE=10     # epochs without val loss improvement → stop
TRAIN_EARLY_STOPPING_METRIC=val_loss # monitor validation reconstruction loss (MSE)
TRAIN_VAL_SPLIT=0.2                  # 80% train / 20% validation (normal data only)
TRAIN_PADDING_VALUE=0.0              # value used to pad short sequences
MLFLOW_EXPERIMENT_NAME=lstm-autoencoder
MLFLOW_RUN_PREFIX=run                # runs named: run_{timestamp}

# ── Anomaly scoring config ─────────────────────────────
ANOMALY_THRESHOLD=0.65           # ensemble_score >= this → is_anomaly=True
ANOMALY_NORMALIZATION=percentile # method: percentile-based (stores curve from training)
ENSEMBLE_LSTM_WEIGHT=0.6
ENSEMBLE_C3P_WEIGHT=0.4

# ── C3P config ─────────────────────────────────────────
C3P_SMOOTHING_ALPHA=1.0         # Laplace smoothing for unseen trigrams
C3P_PATTERN_LENGTH=3            # trigram length (fixed at 3 for ABC patterns)
C3P_MEAN_WEIGHT=0.7             # weight for mean surprisal in session aggregation
C3P_MAX_WEIGHT=0.3              # weight for max surprisal in session aggregation

# ── CTGAN config (adversarial validation only) ─────────
CTGAN_EPOCHS=300                 # training epochs for CTGAN model
CTGAN_BATCH_SIZE=500             # batch size for CTGAN training
CTGAN_RANDOM_SEED=42             # reproducibility
CTGAN_VALIDATION_AUC_TARGET=0.5  # target AUC (model can't distinguish real vs synthetic)
CTGAN_VALIDATION_AUC_WARN=0.6   # AUC above this → log warning (poor synthetic quality)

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
DATA_RAW_NORMAL_PATH=/app/data/raw/normal
DATA_RAW_ANOMALOUS_PATH=/app/data/raw/anomalous
DATA_SESSIONS_PATH=/app/data/sessions
CERT_DATA_PATH=/app/data/raw/cert
```

---

## Component Specifications — Locked

These specifications define the exact behavior of each ML component. Claude Code must
implement exactly what is described here. Do not deviate without explicit team agreement.

### LSTM-Autoencoder (`lstm_autoencoder.py`)

| Parameter | Value | Source |
|-----------|-------|--------|
| Architecture | 2-layer stacked LSTM (encoder) + 2-layer stacked LSTM (decoder) | Fixed |
| Direction | Unidirectional | Fixed — temporal event order matters |
| Input shape | `[batch, 50, 5]` | `LSTM_SEQUENCE_LENGTH` × `LSTM_FEATURE_DIM` |
| Encoder output | `[batch, 32]` | `LSTM_LATENT_DIM` |
| Decoder output | `[batch, 50, 5]` | Reconstructed input |
| Hidden dim | 64 | `LSTM_HIDDEN_DIM` |
| Latent dim | 32 | `LSTM_LATENT_DIM` |
| Dropout | 0.2 between LSTM layers | `LSTM_DROPOUT` |
| Loss function | MSE (reconstruction error) | Fixed |
| Persistence | MLflow only — never `torch.save()` | Fixed |

### Data Loader (`data_loader.py`)

| Parameter | Value | Source |
|-----------|-------|--------|
| Input | Parquet feature vectors from `features.py` | Fixed |
| Output | Padded PyTorch tensors `[batch, 50, 5]` | Fixed |
| Padding value | 0.0 | `TRAIN_PADDING_VALUE` |
| Padding rule | Shorter sessions zero-padded to 50; longer truncated from end | Fixed |
| Train/val split | 80% train / 20% validation | `TRAIN_VAL_SPLIT` |
| Training data | Normal sessions ONLY (`data/raw/normal/`) | Fixed |
| Validation data | Normal (val split) + anomalous (`data/raw/anomalous/`) for F1 eval | Fixed |

### Trainer (`trainer.py`)

| Parameter | Value | Source |
|-----------|-------|--------|
| Optimizer | Adam | `TRAIN_OPTIMIZER` |
| Learning rate | 1e-3 | `TRAIN_LEARNING_RATE` |
| Batch size | 64 | `TRAIN_BATCH_SIZE` |
| Max epochs | 100 | `TRAIN_MAX_EPOCHS` |
| Early stopping patience | 10 epochs | `TRAIN_EARLY_STOPPING_PATIENCE` |
| Early stopping metric | Validation reconstruction loss (MSE) | `TRAIN_EARLY_STOPPING_METRIC` |
| MLflow experiment | `lstm-autoencoder` | `MLFLOW_EXPERIMENT_NAME` |
| MLflow run naming | `run_{timestamp}` | `MLFLOW_RUN_PREFIX` |

**Training pipeline order:**
1. Load normal feature Parquet from `data/raw/normal/`
2. Split 80% train / 20% validation (both normal-only)
3. Train LSTM-AE on normal training set — model learns to reconstruct normal behavior
4. Validate on normal validation set (early stopping monitors val MSE)
5. Log model + percentile curve to MLflow
6. Evaluate F1/precision/recall using held-out anomalous data from `data/raw/anomalous/`

**CRITICAL: trainer.py never imports or calls ctgan_augmenter.py.** The LSTM trains
exclusively on real normal data. CTGAN is a separate evaluation tool.

### Anomaly Scorer (`anomaly_scorer.py`)

| Parameter | Value | Source |
|-----------|-------|--------|
| Input | Per-session MSE reconstruction error from LSTM | Fixed |
| Output | `lstm_score` normalized to `[0.0, 1.0]` | Fixed |
| Normalization method | **Percentile-based** | `ANOMALY_NORMALIZATION` |

**Percentile normalization implementation:**
1. During training: compute reconstruction errors for ALL normal training sessions
2. Sort errors into a numpy array → this is the "percentile curve"
3. Store the percentile curve alongside the model in MLflow
4. At inference: `lstm_score = percentile_rank(new_error, stored_curve)`
   - `percentile_rank` = fraction of training errors that are ≤ `new_error`
   - Naturally produces `[0.0, 1.0]` range
5. Errors above the maximum training error get score 1.0

**Why percentile:** Maps directly to the FPR ≤ 5% SLO — the 95th percentile of normal
training errors becomes score ~0.95, making threshold tuning intuitive. Robust to outliers
unlike min-max; no hand-tuned scaling factor unlike sigmoid.

### C3P Miner (`c3p_miner.py`)

**What is a pattern:** A contiguous trigram (3-gram) of `event_type` values from the
ordered event sequence within a session. These are the ABC (Antecedent → Behavior →
Consequence) triplets.

**Example:** Session events `[login_success, file_read, file_read, net_upload, login_fail]`
produces trigrams:
- `(login_success, file_read, file_read)`
- `(file_read, file_read, net_upload)`
- `(file_read, net_upload, login_fail)`

**Why trigrams:** With 8 event types, possible trigrams = 8³ = 512 — manageable vocabulary.
Bigrams lose context; 4-grams get sparse quickly with limited training data.

**Training data: normal sessions only** — same principle as the LSTM. C3P builds its
frequency model from normal behavior patterns. Rare/unseen patterns at inference indicate
potential anomalies.

**Redis key schema:**
```
c3p:freq:{eventA}:{eventB}:{eventC}  →  integer (occurrence count)
c3p:total_count                       →  integer (sum of all trigram occurrences)
c3p:percentiles                       →  JSON string (sorted raw_c3p values from training)
```

**Scoring formula — per trigram:**
```
P(A,B,C) = (count(A,B,C) + α) / (total_count + α × V)
surprisal(A,B,C) = -log₂(P(A,B,C))
```
Where `α` = `C3P_SMOOTHING_ALPHA` (default 1.0, Laplace smoothing) and `V` = 512
(total possible trigrams = 8³).

**Session-level aggregation:**
```
raw_c3p = C3P_MEAN_WEIGHT × mean(surprisals) + C3P_MAX_WEIGHT × max(surprisals)
```
Default: `0.7 × mean + 0.3 × max`. The mean captures overall session unusualness; the
max captures the single most anomalous transition (an insider may have one suspicious
action buried in normal activity).

**Normalization to [0, 1]:** Percentile-based — same approach as anomaly_scorer.py for
consistency. During training, compute `raw_c3p` for all normal training sessions, store
sorted distribution in Redis under `c3p:percentiles`. At inference:
`c3p_score = percentile_rank(raw_c3p, stored_distribution)`.

**Edge case:** Sessions with fewer than 3 events produce no trigrams → return `c3p_score = 0.0`.

**Class interface:**
```python
class C3PMiner:
    def fit(self, sessions: list[list[str]]) -> None:
        """Build frequency model from normal training sessions.

        Args:
            sessions: List of sessions, each a list of event_type strings
                      in chronological order.

        Stores trigram frequencies and percentile curve in Redis.
        """

    def score_session(self, event_sequence: list[str]) -> float:
        """Score a single session's event sequence.

        Args:
            event_sequence: Ordered list of event_type strings for one session.

        Returns:
            c3p_score in [0.0, 1.0] (percentile-normalized).
            Returns 0.0 if fewer than 3 events (no trigrams possible).
        """

    def extract_trigrams(
        self, event_sequence: list[str]
    ) -> list[tuple[str, str, str]]:
        """Extract contiguous ABC trigrams from an event sequence.

        Args:
            event_sequence: Ordered list of event_type strings.

        Returns:
            List of (antecedent, behavior, consequence) tuples.
        """
```

### CTGAN Augmenter (`ctgan_augmenter.py`)

**Role: Adversarial validation ONLY.** CTGAN is never used for training augmentation.
It is never called from `trainer.py`. It is called from evaluation scripts only.

**What adversarial validation means:**
1. CTGAN learns the distribution of normal training feature vectors
2. It generates synthetic samples that *should* look like real normal data
3. A simple binary classifier is trained to distinguish real vs. synthetic
4. If the classifier achieves AUC ≈ 0.5, the training data has good distributional
   coverage — the classifier can't tell them apart
5. If AUC >> 0.5, there's a systematic gap in the training data that the LSTM might
   exploit (overfitting risk)

**Input/output format:** Operates on flattened feature vectors. Each session is flattened
from `[seq_len, 5]` to `[250]` columns (50 timesteps × 5 features). Column naming:
`f_{timestep}_{feature_index}` (e.g., `f_0_0`, `f_0_1`, ..., `f_49_4`).

**Class interface:**
```python
class CTGANAugmenter:
    def __init__(self) -> None:
        """Initialize with config from env vars."""

    def fit(self, feature_df: pd.DataFrame) -> None:
        """Fit CTGAN on normal training feature vectors (flattened).

        Args:
            feature_df: DataFrame [n_sessions, 250] (flattened normal features).
        """

    def sample(self, n_samples: int) -> pd.DataFrame:
        """Generate n synthetic samples matching the learned distribution.

        Args:
            n_samples: Number of synthetic samples to generate.

        Returns:
            DataFrame [n_samples, 250] matching training column schema.
        """

    def validate(
        self, real_df: pd.DataFrame, synthetic_df: pd.DataFrame
    ) -> float:
        """Adversarial validation: train classifier on real vs synthetic, return AUC.

        AUC ≈ 0.5 means synthetic is indistinguishable from real (good).
        AUC > CTGAN_VALIDATION_AUC_WARN triggers a log warning.

        Args:
            real_df: DataFrame of real feature vectors.
            synthetic_df: DataFrame of synthetic feature vectors (same schema).

        Returns:
            AUC score in [0.0, 1.0].
        """
```

**What CTGAN must never do:**
- Never be imported by `trainer.py`
- Never produce data that enters the LSTM training pipeline
- Never be called during inference
- Never influence `is_anomaly`, `ensemble_score`, or any threshold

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
docker-compose exec app python /app/scripts/log_generator.py synthetic \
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
| `log_generator.py` | generates all 8 event types, timestamps sequential, anomaly rate configurable, CERT adapter produces identical schema, normal/anomalous written to correct directories |
| `kafka_setup.py` | all 3 topics created, correct partition count, connectivity verified |
| `sessionizer.py` | session split on idle timeout, session_id is unique UUID, single-event sessions valid |
| `features.py` | time_delta_s correct, event_type encoding consistent, no NaN in output, seq_len matches events count |
| `lstm_autoencoder.py` | encoder output shape `[batch, latent_dim]`, decoder reconstructs to `[batch, seq_len, feature_dim]`, 2-layer architecture verified, dropout active during training |
| `data_loader.py` | padding to 50 timesteps with 0.0, truncation from end for long sessions, train/val split ratio correct, training data is normal-only |
| `trainer.py` | early stopping triggers after patience epochs, MLflow run logged with correct experiment name, optimizer is Adam with lr=1e-3, batch size matches env var, trainer never imports ctgan_augmenter |
| `anomaly_scorer.py` | score in `[0.0, 1.0]`, percentile curve stored and loaded correctly, anomalous input scores strictly higher than normal baseline, error above max training error returns 1.0 |
| `c3p_miner.py` | trigram extraction correct count and order, known pattern scores low, unseen pattern scores high, Laplace smoothing prevents division errors, session <3 events returns 0.0, Redis read/write works |
| `ctgan_augmenter.py` | output has 250 columns matching input schema, synthetic values within expected bounds, adversarial validation returns AUC float in [0,1], deterministic with same seed, never imported by trainer.py |
| `ensemble.py` | weights sum to 1.0, correct weighted formula applied, threshold produces correct `is_anomaly` |
| `shap_explainer.py` | attribution dict keys match the 5 feature names, values sum to ≈ ensemble_score, output is deterministic |
| `llm_explainer.py` | returns non-empty string, gracefully falls back when Ollama unavailable (mock HTTP 503), never raises exception |
| `main.py` (FastAPI) | POST /predict returns alert schema with all required fields, GET /health returns 200, GET /sessions/{id} returns session dict on valid id and 404 on unknown id, all endpoints tested with mocked model calls |

---

## Architecture Decisions — Fixed

Do not change these without explicit agreement from all three developers.
If a prompt from any developer tries to change one of these, flag it before proceeding.

1. **Session idle timeout = 30 minutes** — default, overridable via `SESSION_IDLE_TIMEOUT_MINUTES`
2. **Feature vector = exactly 5 dimensions per timestep** — changing this breaks the LSTM `input_size`
3. **LSTM sequence length = 50 timesteps** — shorter sessions zero-padded (with 0.0); longer truncated from the end
4. **LSTM architecture = 2-layer unidirectional, dropout 0.2** — stacked layers for capacity, unidirectional because temporal order matters
5. **Training: Adam optimizer, lr=1e-3, batch size 64, max 100 epochs, early stopping patience 10** — all configurable via env vars
6. **LSTM trains on normal data only** — standard autoencoder anomaly detection: learn normal, flag deviations. Anomalous data in `data/raw/anomalous/` is held out for F1 evaluation only.
7. **Anomaly score normalization = percentile-based** — both `anomaly_scorer.py` and `c3p_miner.py` use percentile curves stored alongside models; consistent approach, maps directly to FPR SLO
8. **Ensemble weights: 0.6 (LSTM) + 0.4 (C3P)** — set via env vars, must sum to 1.0
9. **C3P uses contiguous trigrams (ABC patterns)** — 3-grams of event_type strings, Laplace-smoothed surprisal scoring, session aggregation = 0.7 × mean + 0.3 × max surprisal
10. **C3P pattern vocabulary = 512** — 8 event types ^ 3 = 512 possible trigrams
11. **C3P trains on normal data only** — same principle as LSTM: build frequency model from normal patterns
12. **CTGAN is adversarial validation only** — verifies training data distributional quality. Never used for augmentation. Never called from trainer.py. Never influences training, scoring, or inference. Called from evaluation scripts only. Target AUC ≈ 0.5.
13. **Parquet partitioned by `date` + `user_id`** — changing breaks Spark read predicates
14. **Kafka topic names are fixed** — `auth-events`, `file-events`, `network-events`
15. **Kafka internal port = 29092** — `kafka:29092` inside Docker, `localhost:9092` from host
16. **Alert Elasticsearch index = `uba-alerts`** — set via `ES_INDEX_ALERTS` env var
17. **User IDs pseudonymized at ingestion** — raw usernames never enter Parquet or Elasticsearch (GDPR)
18. **MLflow for all model persistence** — never `torch.save()` directly to disk. Percentile curves stored as MLflow artifacts alongside models
19. **All code runs inside Docker containers** — no component assumes a native install of Spark, Kafka, or Elasticsearch
20. **CERT data is validation-only** — train on synthetic, validate F1 on CERT; never train on CERT to avoid license issues
21. **C3P pattern store uses Redis interface** — implementation swappable to RocksDB without changing callers
22. **LLM is explanation-only** — `llm_explainer.py` is called exclusively after `is_anomaly` is determined. It populates the `explanation` field only. It must never influence `ensemble_score`, `is_anomaly`, or any threshold. The system degrades gracefully if Ollama is unreachable — always return `LLM_FALLBACK_EXPLANATION` rather than raising an exception.
23. **SHAP runs before LLM and feeds the prompt** — `shap_explainer.py` computes per-feature attribution from the LSTM model output and passes the top-3 features (name + importance value) into the LLM prompt template. This grounds the natural language explanation in actual model behaviour (model-driven XAI), not just the raw event sequence.

---

## What Claude Code Must Never Do

- Edit files outside the assigned developer's ownership scope
- Delete or rename existing test files
- Change a schema field name (breaks inter-layer contracts)
- Use `print()` — always `logger.info()` / `logger.warning()` / `logger.error()`
- Hardcode `localhost`, `kafka:9092`, `kafka:29092`, or any hostname — use env vars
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
- Import or call `ctgan_augmenter.py` from `trainer.py` — CTGAN is adversarial validation only, never training augmentation
- Feed anomalous data from `data/raw/anomalous/` into LSTM training — anomalous data is for validation/evaluation only
- Change C3P pattern length from 3 (trigrams) — this is fixed to match the ABC framework
- Use min-max or sigmoid normalization for anomaly scores — always use percentile-based
- Use `kafka:9092` for internal Docker communication — the internal listener is `kafka:29092`

---

## Full Data Flow (quick reference)

```
Windows Logs / CERT CSVs / Simulated Events
        │
        ▼
src/ingestion/log_generator.py   [Giovanni]
  → pseudonymizes user_id
  → produces JSON to Kafka topics (auth-events, file-events, network-events)
  → normal sessions → data/raw/normal/
  → anomalous sessions → data/raw/anomalous/  (validation only, NEVER training)
        │
        ▼  [Kafka buffer — internal: kafka:29092, external: localhost:9092]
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
  → reads feature Parquet (NORMAL sessions only for training)
  → splits 80% train / 20% validation (both normal-only)
  → pads/truncates to seq_len=50 with padding value 0.0
  → returns PyTorch DataLoaders (train + val)
        │
        ▼
src/models/trainer.py            [Angelica]
  → trains LSTM-AE on NORMAL data only (Adam, lr=1e-3, batch=64)
  → validates on normal val set (early stopping: patience=10, monitors val MSE)
  → logs model + percentile curves to MLflow
  → NEVER imports or calls ctgan_augmenter.py
        │
        ▼
src/models/lstm_autoencoder.py   [Angelica]
  → Encoder: [batch, 50, 5] → LSTM(2 layers, hidden=64) → [batch, 32]
  → Decoder: [batch, 32] → LSTM(2 layers, hidden=64) → [batch, 50, 5]
  → reconstruction error = MSE(input, output)
        │
        ├──────────────────────────────────────────────┐
        ▼                                              ▼
src/models/anomaly_scorer.py     [Angelica]   src/models/c3p_miner.py  [Angelica]
  → percentile normalization of                  → extracts contiguous trigrams (ABC)
    reconstruction error                         → trained on NORMAL sessions only
  → lstm_score ∈ [0, 1]                         → Laplace-smoothed surprisal per trigram
                                                → session score = 0.7×mean + 0.3×max
                                                → percentile normalization
                                                → c3p_score ∈ [0, 1]
        │                                              │
        └────────────────┬─────────────────────────────┘
                         ▼
              src/models/ensemble.py          [Angelica]
                → ensemble_score = 0.6 * lstm_score + 0.4 * c3p_score
                → is_anomaly = ensemble_score >= threshold (0.65)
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


SEPARATE EVALUATION PATH (not in main pipeline):

src/models/ctgan_augmenter.py    [Angelica]
  → fits CTGAN on normal training feature vectors (flattened [n, 250])
  → generates synthetic samples
  → adversarial validation: trains classifier (real vs synthetic) → AUC
  → AUC ≈ 0.5 = good (data is representative)
  → AUC > 0.6 = warning (distributional gap detected)
  → NEVER feeds data into trainer.py or any training/inference path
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

# Synthetic data (adversarial validation only)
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

# Scientific / stats (C3P percentile curves, CTGAN validation, feature engineering)
numpy==1.26.4
pandas==2.2.1
scipy==1.12.0
scikit-learn==1.4.1

# Testing
pytest==8.1.0
pytest-mock==3.14.0
pytest-cov==5.0.0

# Code quality
black==24.3.0
flake8==7.0.0
isort==5.13.2
```
