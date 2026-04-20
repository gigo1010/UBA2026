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

## CERT Validation Roadmap

Tracks progress validating the pipeline against CERT r4.2. Branch: `v2.0-cert-validation`.

| Stage | Description | Status | Key result |
|-------|-------------|--------|------------|
| 1 | Statistical profiling (`analyze_cert_stats.py`) | ✅ Done | net_upload=53%, timing_ratio=1.37, 197 normal trigrams |
| 2 | Strict event-level labeling | ✅ Done | 1,528 true anomalous sessions |
| 3 | C3P domain adaptation (fitted on 300 CERT normals) | ✅ Done | C3P AUC=0.705; LSTM AUC=0.452 (inverted) |
| 4 | C3P weight sweep + final evaluation | ✅ Done | AUC=0.7118, Recall@FPR5%=0.334, 6.8 min |
| 5 | Generator redesign — fix `_NORMAL_WEIGHTS` to match CERT | 🔲 Next | Target: LSTM AUC > 0.65 on CERT |
| 6 | Full ensemble re-evaluation after LSTM retraining | 🔲 Pending | Target: ensemble AUC > 0.75 |

### Stage 5 detail — what to change in `log_generator.py`

**Owner: Giovanni** (his file). Two changes needed:

**Change 1 — `_NORMAL_WEIGHTS` (lines 40–49):**
```
Event          Current  →  CERT-aligned target
net_upload      0.05   →   0.53   ← root cause of LSTM failure
process_exec    0.06   →   0.01   ← CERT has no process monitoring
file_read       0.30   →   0.14
net_connect     0.15   →   0.07
file_write      0.20   →   0.10
login_success   0.20   →   0.10
login_fail      0.02   →   0.03
file_delete     0.02   →   0.02
```

**Change 2 — after-hours timing bias in `_generate_normal_session`:**
CERT timing ratio = 1.37 → ~58% of events outside 9am–5pm.
Bias session start timestamps toward after-hours.

After Stage 5, retrain LSTM → run `scripts/evaluate_cert_final.py` → compare AUC.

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
| 3.1 Parquet directory scaffold — create `data/raw/normal/`, `data/raw/anomalous/`, `data/sessions/`; verify partition keys `date` + `user_id` match sessionizer output schema | Giovanni | dev1-storage-parquet |
| 3.2 data_quality.py — DataQualityChecker (`scripts/processing/data_quality.py`) | Guri | dev2-processing-quality |
| 3.3 End-to-end pipeline verification: log_generator → Kafka → Spark → sessionizer → Parquet | Giovanni | dev1-storage-parquet |
| 3.3 End-to-end pipeline verification (Spark side) | Guri | dev2-processing-quality |
| TEST 3.2 test_data_quality.py | Giovanni | dev1-tests-processing |

### Phase 4 — LSTM-Autoencoder + XAI (Weeks 6–7)  |  Angelica (code) + Giovanni (tests)

| Task | Owner | Branch |
|------|-------|--------|
| 4.1 data_loader.py — Parquet → padded tensors | Angelica | dev3-model-data-prep |
| 4.2 lstm_autoencoder.py — Encoder + Decoder | Angelica | dev3-model-lstm |
| 4.3 trainer.py — early stopping, MLflow logging | Angelica | dev3-model-training |
| 4.4 anomaly_scorer.py — MSE → score [0,1] | Angelica | dev3-model-scorer |
| 4.5 shap_explainer.py — per-feature attribution | Angelica | dev3-model-shap |
| 4.6 llm_explainer.py — Ollama client + fallback | Angelica | dev3-model-llm |
| 4.7 c3p_miner.py — contiguous trigram mining, Laplace surprisal, Redis store | Angelica | dev3-model-c3p |
| 4.8 ctgan_augmenter.py — adversarial validation (normal data only) | Angelica | dev3-model-ctgan |
| 4.9 ensemble.py — weighted score merge, is_anomaly threshold | Angelica | dev3-model-ensemble |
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
| 5.2 Lightweight HTML alert page served by FastAPI (dev/demo view — separate from Kibana SOC dashboard) | dev3-api-dashboard |
| TEST 5.1 test_api.py — POST /predict (mocked model), GET /health, GET /sessions/{id} | Giovanni | dev1-tests-api |

> **Note:** Kibana remains the production SOC dashboard; 5.2 is a lightweight FastAPI-served
> HTML page for dev and demo use only. `GET /sessions/{id}` is a read-only lookup — SOC analysts
> use it to drill into full session details (events, scores, timeline) from a Kibana alert.

### Phase 6 — Integration & E2E Tests (Week 9)  |  All team

| Task | Owner | Branch |
|------|-------|--------|
| 6.1 `tests/test_e2e/test_pipeline_e2e.py` — Kafka → Spark → Model → API → Elasticsearch alert (all mocked except Kafka+ES containers) | Giovanni | dev1-tests-e2e |
| 6.2 CERT dataset validation run — load CERT r4.2 CSVs, run full pipeline, measure F1/precision/recall | Giovanni + Angelica | dev1-tests-e2e |
| 6.3 Kibana index pattern setup for `uba-alerts` + Grafana dashboard import | Giovanni | dev1-infra-docker |

### Phase 7 — Evaluation & Hardening (Week 10)  |  All team

| Task | Owner | Branch |
|------|-------|--------|
| 7.1 Performance tuning — Kafka partition count, Spark parallelism (`spark.default.parallelism`) | Giovanni | dev1-infra-docker |
| 7.1 Performance tuning — Spark pipeline micro-batch interval, session window tuning | Guri | dev2-processing-spark |
| 7.2 Model evaluation — F1, precision, recall on CERT r4.2 held-out set; target F1 ≥ 0.7, FPR ≤ 5% | Angelica + Giovanni | dev3-model-eval |
| 7.3 Final documentation + deployment guide (README.md, docker-compose prod notes) | Angelica | dev3-docs |
| 7.4 XAI validation — for 20 sampled alerts: verify SHAP top feature matches human expectation; measure mean LLM explanation generation time; acceptance: all 20 explanations non-empty, mean time ≤ LLM_TIMEOUT_SECONDS | Angelica + Giovanni | dev3-model-eval |

---

## Required Tests Per Module

| Module | Key tests |
|--------|-----------|
| `log_generator.py` | all 8 event types, sequential timestamps, anomaly rate configurable, CERT adapter produces identical schema, normal/anomalous written to correct directories |
| `kafka_setup.py` | all 3 topics created, correct partition count, connectivity verified |
| `sessionizer.py` | idle timeout split, unique UUID session_id, single-event sessions valid |
| `features.py` | time_delta_s correct, consistent encoding, no NaN, seq_len matches events |
| `data_loader.py` | padding to 50 timesteps with 0.0, truncation from end for long sessions, train/val split ratio correct, training data is normal-only |
| `lstm_autoencoder.py` | encoder output `[batch, latent_dim]`, decoder reconstructs `[batch, seq_len, feature_dim]`, 2-layer architecture verified, dropout active during training |
| `trainer.py` | early stopping triggers after patience epochs, MLflow run logged with correct experiment name, optimizer is Adam with lr=1e-3, batch size matches env var, trainer never imports ctgan_augmenter |
| `anomaly_scorer.py` | score in [0,1], percentile curve stored and loaded correctly, anomalous input scores strictly higher than normal baseline, error above max training error returns 1.0 |
| `c3p_miner.py` | trigram extraction correct count and order, known pattern scores low, unseen pattern scores high, Laplace smoothing prevents division errors, session <3 events returns 0.0, Redis read/write works |
| `ctgan_augmenter.py` | output has 250 columns matching input schema, adversarial validation returns AUC float in [0,1], deterministic with same seed, never imported by trainer.py |
| `ensemble.py` | weights sum 1.0, correct formula, threshold produces correct `is_anomaly` |
| `shap_explainer.py` | attribution dict keys match the 5 feature names, values sum to ≈ ensemble_score, output is deterministic |
| `llm_explainer.py` | returns non-empty string, falls back when Ollama unavailable (mock HTTP 503), never raises exception |