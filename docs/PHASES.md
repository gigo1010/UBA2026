# docs/PHASES.md — Phase Tasks, Dataset Strategy, CTGAN Decision

Read this when starting a new phase task, working on dataset ingestion,
CTGAN/adversarial validation, or CERT evaluation.

---

## Dataset Strategy

### Phases 1–3: Synthetic data only

`log_generator.py` is the sole data source. It writes to:
- `data/raw/normal/` — normal sessions (used for LSTM training)
- `data/raw/anomalous/` — anomalous sessions (adversarial validation only)

Default anomaly rate: 5% of sessions (configurable via `--anomaly-rate`).

### Label propagation — Option C confirmed (unsupervised)

The LSTM-Autoencoder is **unsupervised**. It trains on normal sessions only.
- `log_generator.py` does NOT embed labels in Kafka events
- `label` in Feature Vector is always `None` during training and inference
- Labels are merged post-hoc in Phase 7 from CERT ground-truth files only

### CTGAN role — adversarial validation only

CTGAN does **not** augment LSTM training data.

**Phase 4 (in scope):** `ctgan_augmenter.py` fits CTGAN on **normal** training feature
vectors (flattened `[n, 250]`), generates synthetic samples that should look like real
normal data, then trains a binary classifier (real vs. synthetic) to measure distributional
coverage. Target AUC ≈ 0.5 — the classifier cannot distinguish real from synthetic,
meaning the training data is representative. AUC > 0.6 triggers a warning.

`ctgan_augmenter.py` is called from evaluation scripts only — never from `trainer.py`.
CTGAN fits on NORMAL data only. It never generates anomalous sessions and never
influences training, scoring, or inference.

### Phase 7+: CERT r4.2 validation

CERT data lives in `data/raw/cert/`. Never commit it to git.
Train on synthetic, validate F1 on CERT. Never train on CERT.
See `docs/SCHEMAS.md` for the full column mapping.

**CERT adapter status:**
✅ DONE (Task 1.3) — CERT r4.2 adapter built and merged to master.
The adapter (`CertAdapter` class in `src/ingestion/log_generator.py`) produces
identical JSON schema to the synthetic generator. Spark and the model do not
know which source is active.

---

## Phase Task Assignments

### Phase 1 — Infrastructure & Ingestion (Weeks 1–2)  |  Giovanni

| Task | Branch |
|------|--------|
| 1.1 docker-compose.yml — all 12 services | dev1-infra-docker |
| 1.2 kafka_setup.py — create 3 topics | dev1-infra-kafka-setup |
| 1.3 log_generator.py — synthetic events | dev1-infra-log-simulator |
| 1.4 filebeat.yml — placeholder only | dev1-infra-filebeat |
| TEST 1.1 test_kafka_connection.py | dev1-tests-ingestion |
| TEST 1.2 test_log_generator.py | dev1-tests-ingestion |

### Phase 2 — Processing & Sessionization (Weeks 3–4)  |  Guri (code) + Giovanni (tests)

| Task | Owner | Branch |
|------|-------|--------|
| 2.1 spark_pipeline.py — Kafka → Spark Structured Streaming | Guri | dev2-processing-spark |
| 2.2 sessionizer.py — UserSessionizer, 30-min idle timeout | Guri | dev2-processing-sessionizer |
| 2.3 features.py — 5-feature extraction | Guri | dev2-processing-features |
| TEST 2.2 test_sessionization.py | Giovanni | dev1-tests-processing |
| TEST 2.3 test_feature_extraction.py | Giovanni | dev1-tests-processing |

### Phase 3 — Storage & Data Preparation (Week 5)  |  Giovanni + Guri

| Task | Owner | Branch |
|------|-------|--------|
| 3.1 Parquet layout partitioned by date/user_id | Giovanni | dev1-storage-parquet |
| 3.2 data_quality.py — DataQualityChecker | Guri | dev2-processing-quality |
| 3.3 End-to-end pipeline verification | Giovanni + Guri | each on own branch |

### Phase 4 — LSTM-Autoencoder + XAI (Weeks 6–7)  |  Angelica (code) + Giovanni (tests)

| Task | Owner | Branch |
|------|-------|--------|
| 4.1 data_loader.py — Parquet → padded tensors | Angelica | dev3-model-data-prep |
| 4.2 lstm_autoencoder.py — Encoder + Decoder | Angelica | dev3-model-lstm |
| 4.3 trainer.py — early stopping, MLflow logging | Angelica | dev3-model-training |
| 4.4 anomaly_scorer.py — MSE → score [0,1] | Angelica | dev3-model-scorer |
| 4.5 shap_explainer.py — per-feature attribution | Angelica | dev3-model-shap |
| 4.6 llm_explainer.py — Ollama client + fallback | Angelica | dev3-model-llm |
| TEST 4.1 test_data_preparation.py | Giovanni | dev1-tests-models |
| TEST 4.2 test_model_architecture.py | Giovanni | dev1-tests-models |
| TEST 4.5 test_shap_explainer.py | Giovanni | dev1-tests-models |
| TEST 4.6 test_llm_explainer.py (mock Ollama) | Giovanni | dev1-tests-models |
| TEST 4.7 test_anomaly_scorer.py | Giovanni | dev1-tests-models |
| TEST 4.8 test_c3p_miner.py | Giovanni | dev1-tests-models |
| TEST 4.9 test_ctgan_augmenter.py | Giovanni | dev1-tests-models |
| TEST 4.10 test_ensemble.py | Giovanni | dev1-tests-models |

### Phase 5 — API & Dashboard (Week 8)  |  Angelica

| Task | Branch |
|------|--------|
| 5.1 FastAPI main.py — POST /predict, GET /health, GET /sessions/{id} | dev3-api |
| 5.2 Basic HTML alert dashboard | dev3-api-dashboard |

### Phase 6 — Integration & E2E Tests (Week 9)  |  All team

| Task | Owner | Branch |
|------|-------|--------|
| 6.1 End-to-end test: Kafka → Spark → Model → API → alert | Giovanni leads | dev1-tests-e2e |
| 6.2 CERT dataset validation run | Giovanni + Angelica | dev1-tests-e2e |

### Phase 7 — Evaluation & Hardening (Week 10)  |  All team

| Task | Owner | Branch |
|------|-------|--------|
| 7.1 Performance tuning — Spark parallelism, Kafka partitions | Giovanni + Guri | respective |
| 7.2 Model evaluation — F1, precision, recall on CERT | Angelica + Giovanni | dev3-model-eval |
| 7.3 Final documentation + deployment guide | Angelica | dev3-docs |
| 7.4 XAI validation — explanation quality vs triage time | Angelica + Giovanni | dev3-model-eval |

---

## Required Tests Per Module

| Module | Key tests |
|--------|-----------|
| `log_generator.py` | all 8 event types, sequential timestamps, anomaly rate configurable, CERT adapter produces identical schema |
| `kafka_setup.py` | all 3 topics created, correct partition count, connectivity verified |
| `sessionizer.py` | idle timeout split, unique UUID session_id, single-event sessions valid |
| `features.py` | time_delta_s correct, consistent encoding, no NaN, seq_len matches events |
| `lstm_autoencoder.py` | encoder output `[batch, latent_dim]`, decoder reconstructs `[batch, seq_len, feature_dim]` |
| `anomaly_scorer.py` | score in [0,1], anomalous input scores higher than normal baseline |
| `c3p_miner.py` | known pattern detected, unseen pattern scores high, Redis read/write works |
| `ensemble.py` | weights sum 1.0, correct formula, threshold produces correct `is_anomaly` |
| `shap_explainer.py` | 5 feature keys present, deterministic output |
| `llm_explainer.py` | non-empty string returned, falls back on HTTP 503, never raises exception |