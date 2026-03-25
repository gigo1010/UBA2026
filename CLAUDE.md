CLAUDE.md — Hybrid UBA Insider Threat Detection System
Read this file in full before writing or editing any code.
For detailed schemas, env vars, and commands see the docs/ folder.

Project Overview
Real-time hybrid UBA pipeline for insider threat detection. Components:

LSTM-Autoencoder — temporal anomaly detection via reconstruction error
C3P — contiguous contextual pattern mining, ABC antecedent scoring
CTGAN — adversarial validation only (never in training pipeline)
Ensemble scoring — 0.6 × lstm_score + 0.4 × c3p_score → is_anomaly
XAI layer — SHAP attribution → LLM narrative (post-hoc, never in scoring path)

Academic project: ICT942, Crown Institute of Higher Education. Working prototype.
SLOs: latency ≤ 60s · F1 ≥ 0.7 · FPR ≤ 5% · throughput > 50k events/sec

CRITICAL: Windows + Docker
All three developers on Windows native. Nothing runs natively — everything
runs in Docker containers via docker-compose.yml.
Every file you write must follow these rules:

Never assume a local Spark install — all PySpark runs via docker exec
Never use backslashes or Windows paths — Linux paths only inside containers
Never hardcode hostnames — always use env vars (internal vs external split):

Kafka: kafka:29092 (internal) / localhost:9092 (host)
Elasticsearch: elasticsearch:9200 / localhost:9200
Redis: redis:6379 / localhost:6379
MLflow: http://mlflow:5000 / http://localhost:5000
Ollama: http://ollama:11434 / http://localhost:11434


Volume mounts use relative paths (./data:/app/data)
Dependencies go in requirements.txt — no conda, no Poetry


Team — Who Owns What
Never edit files outside your scope without an explicit instruction naming the file.
DeveloperRoleOwnsGiovanniTeam Leader · Infrastructure · Test Leaddocker-compose.yml, Dockerfile, config/, src/ingestion/, scripts/kafka_setup.py, scripts/log_generator.py, data/ layout, tests/ (all), pytest.iniGuriData Engineer · Processing & Featuressrc/processing/ (all), scripts/processing/AngelicaML Engineer · XAIsrc/models/ (all, incl. llm_explainer.py, shap_explainer.py), src/api/, README.md
Shared (coordinate before touching): requirements.txt, TEAM.md,
.env.example, CLAUDE.md, files in docs/

Repository Structure
hybrid-uba-insider-threat/
├── CLAUDE.md
├── Dockerfile                       ← Giovanni only
├── docker-compose.yml               ← Giovanni only
├── requirements.txt                 ← coordinate before changing
├── .env.example                     ← Giovanni; never commit .env
├── .gitignore
├── README.md                        ← Angelica only
├── TEAM.md                          ← everyone updates status
├── pytest.ini                       ← Giovanni only
│
├── docs/                            ← reference docs for Claude Code
│   ├── SCHEMAS.md                   ← all data schemas + env vars + Kafka topics
│   ├── PHASES.md                    ← phase tasks + dataset strategy + CERT mapping
│   └── COMMANDS.md                  ← all commands + code style + testing rules
│
├── config/                          ← Giovanni only
│   ├── filebeat.yml                 # placeholder — not active until Phase 4+
│   ├── kafka/topics.json
│   └── prometheus/prometheus.yml
│
├── src/
│   ├── ingestion/                   ← Giovanni only
│   │   ├── kafka_producer.py
│   │   └── log_generator.py
│   ├── processing/                  ← Guri only
│   │   ├── spark_pipeline.py
│   │   ├── sessionizer.py
│   │   └── features.py
│   ├── models/                      ← Angelica only
│   │   ├── data_loader.py
│   │   ├── lstm_autoencoder.py
│   │   ├── trainer.py
│   │   ├── anomaly_scorer.py
│   │   ├── c3p_miner.py
│   │   ├── ctgan_augmenter.py
│   │   ├── ensemble.py
│   │   ├── shap_explainer.py
│   │   └── llm_explainer.py
│   └── api/                         ← Angelica only
│       └── main.py
│
├── scripts/
│   ├── kafka_setup.py               ← Giovanni only
│   ├── log_generator.py             ← Giovanni only
│   └── processing/data_quality.py  ← Guri only
│
├── tests/                           ← Giovanni only
│   ├── conftest.py
│   ├── test_ingestion/
│   ├── test_processing/
│   └── test_models/
│
└── data/                            ← Giovanni manages; never commit
    ├── raw/normal/                  # training data (normal sessions only)
    ├── raw/anomalous/               # adversarial validation only
    ├── raw/cert/                    # CERT r4.2 files (Phase 7+)
    └── sessions/                   # Parquet output from sessionizer

Key Data Schemas (summary — full detail in docs/SCHEMAS.md)
Kafka Event — all topics:
timestamp(int ms) · user_id(str pseudonymized) · event_type(str) · resource(str) · source_ip(str) · metadata(dict)
No label field. Eight event types: login_success | login_fail | file_read | file_write | file_delete | net_connect | net_upload | process_exec
Feature Vector — input to LSTM. Shape [seq_len, 5]. Five features (FIXED):
[0] event_type_encoded · [1] time_delta_s · [2] hour_of_day · [3] resource_sensitivity · [4] bytes_normalized
label is always None during training and inference.
Alert — Elasticsearch index uba-alerts:
alert_id · timestamp · user_id · session_id · lstm_score · c3p_score · ensemble_score · threshold · is_anomaly · top_events · explanation · shap_attribution
For full schema field types and the Sessionized Event schema → see docs/SCHEMAS.md

Architecture Decisions — Fixed
Do not change without explicit agreement from all three developers.
Flag any prompt that tries to change one of these before proceeding.

Session idle timeout = 30 min — env var SESSION_IDLE_TIMEOUT_MINUTES
Feature vector = exactly 5 dims per timestep — changing breaks LSTM input_size
LSTM sequence length = 50 timesteps — shorter padded, longer truncated from end
Ensemble weights = 0.6 LSTM + 0.4 C3P — env vars, must sum to 1.0
Parquet partitioned by date + user_id — changing breaks Spark predicates
Kafka topic names fixed — auth-events, file-events, network-events
Alert ES index = uba-alerts — env var ES_INDEX_ALERTS
User IDs pseudonymized at ingestion — raw usernames never enter Parquet or ES
MLflow for all model persistence — never torch.save() directly to disk
All code runs in Docker — no native Spark, Kafka, or ES assumed
CERT data is validation-only — train on synthetic, validate F1 on CERT
C3P pattern store uses Redis interface — swappable to RocksDB without changing callers
LLM is explanation-only — called after is_anomaly is set; never influences scoring; always falls back to LLM_FALLBACK_EXPLANATION if Ollama unreachable
SHAP runs before LLM, feeds the prompt — top-3 feature importances injected into LLM prompt template
LSTM trains on normal sessions only — data/raw/normal/ only; label is None until Phase 7 CERT evaluation
CTGAN is not in the training pipeline — adversarial validation only in Phase 7; never called from trainer.py


What Claude Code Must Never Do

Edit files outside the assigned developer's ownership scope
Delete or rename existing test files
Change a schema field name (breaks inter-layer contracts)
Use print() — always logger.info/warning/error()
Hardcode any hostname — always use env vars
Use Windows-style paths or backslashes anywhere in source code
Commit or reference .env — only .env.example is committed
Add a dependency without adding it to requirements.txt
Use torch.save() — always use MLflow
Skip type hints on any new function
Write Spark code that assumes a native Windows install
Run df.show() or blocking Spark actions in production code paths
Store raw usernames anywhere in the pipeline
Call llm_explainer.py or shap_explainer.py before is_anomaly is set
Call Ollama without a timeout — always use LLM_TIMEOUT_SECONDS
Call ctgan_augmenter.py from trainer.py or any training/inference code
Put anomalous sessions into LSTM training data
Populate the label field during training or inference


Full Data Flow
log_generator.py [Giovanni]  →  Kafka (auth/file/network topics)
        ↓
spark_pipeline.py [Guri]     →  sessionizer.py  →  Parquet sessions
        ↓
features.py [Guri]           →  Parquet feature vectors [seq, 5]
        ↓
data_loader.py [Angelica]    →  padded tensors [batch, 50, 5]
        ↓
lstm_autoencoder.py          →  reconstruction error  →  lstm_score
c3p_miner.py                 →  pattern anomaly score →  c3p_score
        ↓
ensemble.py                  →  ensemble_score + is_anomaly
        ↓  [only after is_anomaly is set]
shap_explainer.py            →  top-3 feature attribution dict
llm_explainer.py             →  natural language explanation
        ↓
Elasticsearch uba-alerts index  →  Kibana  →  SOC analyst

Reference Documents
Read these when working on the relevant area:
DocumentRead when...docs/SCHEMAS.mdWriting any code that produces or consumes data (schemas, env vars, Kafka topics, CERT column mapping)docs/PHASES.mdStarting a new phase task, working on dataset ingestion, CTGAN, or CERT validationdocs/COMMANDS.mdChecking how to run something, code style rules, testing requirements, or requirements.txt