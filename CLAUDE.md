# CLAUDE.md — Hybrid UBA Insider Threat Detection System

This file tells Claude Code everything it needs to know to work on this project.
Read this entire file before writing or editing any code.

**See also:**
- `docs/SCHEMAS.md` — all data schemas, Kafka topics, environment variables, CERT column mapping
- `docs/COMMANDS.md` — docker commands, code style rules, testing rules, requirements.txt
- `docs/PHASES.md` — dataset strategy, phase task assignments, required tests per module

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

**Status:** Working prototype — Phases 1–7 built. CERT r4.2 validation in progress (Stage 4 of 6 complete). See "CERT Validation Status" section below.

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
├── docs/                            ← supplementary reference (not code)
│   ├── COMMANDS.md                  # docker commands, code style, testing rules
│   ├── SCHEMAS.md                   # all data schemas, env vars, Kafka topics
│   └── PHASES.md                    # phase tasks, dataset strategy, test matrix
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
│   ├── test_api/
│   │   └── test_api.py
│   └── test_e2e/
│       └── test_pipeline_e2e.py
│
└── data/                            ← Giovanni manages; never commit data files
    ├── raw/
    │   ├── normal/              # normal synthetic sessions (training)
    │   └── anomalous/           # anomalous synthetic sessions (validation only)
    └── sessions/                # Parquet output from sessionizer
```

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
max captures the single most anomalous transition.

**Normalization:** Percentile-based — same approach as `anomaly_scorer.py`. Store sorted
distribution in Redis under `c3p:percentiles`. At inference:
`c3p_score = percentile_rank(raw_c3p, stored_distribution)`.

**Edge case:** Sessions with fewer than 3 events produce no trigrams → return `c3p_score = 0.0`.

**Class interface:**
```python
class C3PMiner:
    def fit(self, sessions: list[list[str]]) -> None:
        """Build frequency model from normal training sessions."""

    def score_session(self, event_sequence: list[str]) -> float:
        """Score a single session; returns c3p_score in [0.0, 1.0]."""

    def extract_trigrams(
        self, event_sequence: list[str]
    ) -> list[tuple[str, str, str]]:
        """Extract contiguous ABC trigrams from an event sequence."""
```

### CTGAN Augmenter (`ctgan_augmenter.py`)

**Role: Adversarial validation ONLY.** Never used for training augmentation.
Never called from `trainer.py`. Called from evaluation scripts only.

**Input/output format:** Flattened feature vectors — each session flattened from
`[seq_len, 5]` to `[250]` columns (50 timesteps × 5 features).
Column naming: `f_{timestep}_{feature_index}` (e.g., `f_0_0`, ..., `f_49_4`).

**Class interface:**
```python
class CTGANAugmenter:
    def __init__(self) -> None: ...
    def fit(self, feature_df: pd.DataFrame) -> None: ...
    def sample(self, n_samples: int) -> pd.DataFrame: ...
    def validate(self, real_df: pd.DataFrame, synthetic_df: pd.DataFrame) -> float: ...
```

`validate()` trains a binary classifier (real vs synthetic) and returns AUC.
AUC ≈ 0.5 = good. AUC > `CTGAN_VALIDATION_AUC_WARN` (0.6) → log warning.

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
12. **CTGAN is adversarial validation only** — verifies training data distributional quality. Never used for augmentation. Never called from trainer.py. Never influences training, scoring, or inference. Target AUC ≈ 0.5.
13. **Parquet partitioned by `date` + `user_id`** — changing breaks Spark read predicates
14. **Kafka topic names are fixed** — `auth-events`, `file-events`, `network-events`
15. **Kafka internal port = 29092** — `kafka:29092` inside Docker, `localhost:9092` from host
16. **Alert Elasticsearch index = `uba-alerts`** — set via `ES_INDEX_ALERTS` env var
17. **User IDs pseudonymized at ingestion** — raw usernames never enter Parquet or Elasticsearch (GDPR)
18. **MLflow for all model persistence** — never `torch.save()` directly to disk. Percentile curves stored as MLflow artifacts alongside models
19. **All code runs inside Docker containers** — no component assumes a native install of Spark, Kafka, or Elasticsearch
20. **CERT data is validation-only** — train on synthetic, validate F1 on CERT; never train on CERT to avoid license issues
21. **C3P pattern store uses Redis interface** — implementation swappable to RocksDB without changing callers
22. **LLM is explanation-only** — `llm_explainer.py` is called exclusively after `is_anomaly` is determined. Must never influence `ensemble_score`, `is_anomaly`, or any threshold. Always return `LLM_FALLBACK_EXPLANATION` rather than raising an exception.
23. **SHAP runs before LLM and feeds the prompt** — `shap_explainer.py` computes per-feature attribution and passes top-3 features into the LLM prompt template.
24. **Scoring mode defaults to dual-detector** — each detector has its own threshold; alert fires on OR logic. Legacy weighted ensemble is available via `SCORING_MODE=ensemble`.
25. **LSTM detects distributed anomalies** — sessions where the entire behavioral pattern deviates (automated attacks, scripts).
26. **C3P detects embedded anomalies** — sessions with sparse malicious events hidden in normal activity (insider threats).
27. **trigger_source is mandatory in alerts** — every alert must indicate which detector fired for SOC analyst triage.
28. **LSTM inference is configurable** — `LSTM_INFERENCE_ENABLED=false` skips the forward pass and sets `lstm_score=0.0`. The LSTM code, model, tests, and documentation remain in the project. Used when deploying for insider threat scenarios where C3P is the primary detector. Default is `true` for backward compatibility.
29. **C3P uses in-memory cache for scoring** — trigram frequencies are loaded from Redis into a Python dict at initialization via `load_to_memory()`. Redis remains the persistent store. Scoring uses the cache. This eliminates ~66M Redis round-trips during CERT evaluation.

---

## CERT Validation Status

Validating against the CERT r4.2 insider threat dataset. CERT data lives in
`data/raw/cert/` — never commit it; never use it for training.

### Stage 1 — Statistical Profiling (complete)
- Script: `scripts/analyze_cert_stats.py` → `docs/CERT_STATS.md` (container only)
- Key findings: `net_upload` = 53% of all CERT events; timing ratio (after-hours /
  business-hours) = 1.37; 197 unique trigrams observed in 300 normal users

### Stage 2 — Strict Event-Level Labeling (complete)
- Switched from window-based to strict event-level labeling using `answers/insiders.csv`
- Result: 1,528 true anomalous sessions (vs 7,529 with window-based false positives)

### Stage 3 — C3P Domain Adaptation (complete)
- C3P fitted on 300 normal CERT users; `c3p_cert:` Redis namespace
- C3P ROC-AUC = 0.705 ✓ — LSTM ROC-AUC = 0.452 ✗ (inverted; synthetic ≠ CERT distributions)
- Key insight: C3P generalises to CERT when domain-fitted; LSTM fails because
  `_NORMAL_WEIGHTS` in `log_generator.py` does not match CERT event distributions

### Stage 4 — C3P Optimization & Final Evaluation (complete, 2026-04-20)
- Weight sweep confirmed: `C3P_MEAN_WEIGHT=0.70`, `C3P_MAX_WEIGHT=0.30`
- In-memory cache (`load_to_memory()`) eliminates ~66M Redis round-trips
- Results: C3P ROC-AUC = **0.7118**, Recall@FPR≤5% = **0.3338** (+54% vs Stage 3),
  runtime = 6.8 min (6.8× faster). Output: `docs/CERT_FINAL_RESULTS.md`

### Stage 5 — Generator Redesign (next — Giovanni)
**Goal:** Redesign `_NORMAL_WEIGHTS` in `src/ingestion/log_generator.py` to match
CERT event distributions so the LSTM can generalise.

**Required changes (file: `src/ingestion/log_generator.py`):**

1. `_NORMAL_WEIGHTS` — fix event distribution to match CERT:
   ```python
   # Event       Current   → Target (CERT-aligned)
   # net_upload    0.05    → 0.53   ← root cause of LSTM failure
   # process_exec  0.06    → 0.01   ← CERT has no process monitoring logs
   # file_read     0.30    → 0.14
   # net_connect   0.15    → 0.07
   # file_write    0.20    → 0.10
   # login_success 0.20    → 0.10
   # login_fail    0.02    → 0.03
   # file_delete   0.02    → 0.02
   ```

2. After-hours timing bias in `_generate_normal_session` — CERT timing ratio = 1.37
   means ~58% of events occur outside 9am–5pm. Add time-of-day bias to session
   start timestamps.

**Success criterion:** After retraining LSTM on redesigned synthetic data,
LSTM ROC-AUC on CERT > 0.65.

### Stage 6 — Full Ensemble Re-Evaluation (pending)
- Retrain LSTM on CERT-aligned synthetic data, re-run `evaluate_cert_final.py`
- Target SLOs: ensemble ROC-AUC > 0.75, F1 ≥ 0.70 @ FPR ≤ 5%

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
