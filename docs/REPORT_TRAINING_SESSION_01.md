# Training Session 01 — Report
**Date:** 2026-04-14 / 2026-04-15
**Project:** Hybrid UBA Insider Threat Detection (ICT942)
**Author:** Giovanni (Team Lead)

---

## 1. Overview

This report documents the first end-to-end training and evaluation run of the LSTM-Autoencoder component, covering all changes made to the pipeline, issues encountered, and their resolutions.

---

## 2. Changes Made to the Pipeline

### 2.1 New Scripts Created

#### `scripts/generate_clean_training_data.py`
Generates normal-only training data offline (no Kafka required).
- `anomaly_ratio = 0.0` (hardcoded — never changes)
- `seed = 42`
- Renames any existing NDJSON files in `data/raw/normal/` with suffix `_CONTAMINATED_DO_NOT_USE_FOR_TRAIN`
- Writes new NDJSON to `data/raw/normal/`
- Writes audit CSV to `data/train_normal_only.csv`

#### `scripts/generate_test_data.py`
Generates a mixed test dataset offline (no Kafka required).
- `anomaly_ratio = 0.20` (20% anomalous sessions)
- `seed = 99` (different from training seed — no data leakage)
- Writes `data/test_mixed.csv` with columns: `session_id`, `user_id`, `label` (0=normal / 1=anomaly), `event_count`, `events_json`

#### `scripts/evaluate.py`
Full evaluation pipeline for the trained LSTM-Autoencoder.
- Loads model and percentile curve from MLflow via `MLFLOW_RUN_ID`
- Loads anomaly threshold from `threshold.json` or falls back to `ANOMALY_THRESHOLD` (default 0.65)
- Featurizes sessions from `test_mixed.csv` using `FeatureEngineer`
- Computes reconstruction errors via LSTM
- Computes: Precision, Recall, F1, FPR, FNR, ROC-AUC, confusion matrix
- Saves plots as MLflow artifacts: `error_distribution.png`, `roc_curve.png`, `confusion_matrix.png`
- Exits with code 1 if SLOs are not met (F1 ≥ 0.70, FPR ≤ 0.05)

### 2.2 Modified Files

#### `src/models/trainer.py`
- Added `json` and `numpy` imports
- Added data provenance env vars: `TRAIN_DATA_TAG`, `TRAIN_DATA_SEED`, `TRAIN_DATA_ANOMALY_RATIO`
- Added `mlflow.set_tags()` to label each run with data provenance
- Added **Step 7**: after training, computes `mean`, `std`, `p95`, and `mean + 3σ` threshold from the percentile curve
- Logs threshold metrics to MLflow
- Saves `threshold.json` as MLflow artifact and to `/app/data/threshold.json`

#### `.env.example`
Added new environment variables:
```
TRAIN_DATA_TAG=normal_only
TRAIN_DATA_SEED=42
TRAIN_DATA_ANOMALY_RATIO=0.0
TRAIN_THRESHOLD_SIGMA=3.0
THRESHOLD_JSON_PATH=/app/data/threshold.json
TRAIN_NUM_SESSIONS=1000
TRAIN_NUM_USERS=50
TEST_NUM_SESSIONS=500
TEST_NUM_USERS=50
```

---

## 3. Issues Encountered and Resolutions

### Issue 1 — Trainer failed: PyArrow reading NDJSON as Parquet
**Error:**
```
pyarrow.lib.ArrowInvalid: Could not read schema from
'events_2026-04-07_CONTAMINATED_DO_NOT_USE_FOR_TRAIN.ndjson'.
Is this a 'parquet' file?
```
**Cause:** `trainer.py` defaulted to `DATA_RAW_NORMAL_PATH=/app/data/raw/normal/` which contains both NDJSON and Parquet files. PyArrow scanned the whole directory and failed on NDJSON files.

**Resolution:** Always call the trainer pointing explicitly at the `features/` subdirectory:
```bash
docker-compose exec app python -c \
  "from src.models.trainer import train; train(parquet_path='/app/data/raw/normal/features')"
```
Or set in `.env`:
```
DATA_RAW_NORMAL_PATH=/app/data/raw/normal/features
```

---

### Issue 2 — Docker Desktop 500 Internal Server Error
**Error:**
```
request returned 500 Internal Server Error for API route
http://%2F%2F.%2Fpipe%2FdockerDesktopLinuxEngine/v1.53/containers/json
```
**Cause:** Docker Desktop's Linux engine pipe dropped temporarily.

**Resolution:** Restart Docker Desktop from the system tray. All data is preserved (volumes are safe).

---

### Issue 3 — MLflow UI not accessible
**Error:** Browser could not reach `http://localhost:5000`

**Cause:** Containers stopped after Docker Desktop restart.

**Resolution:**
```bash
docker-compose up -d
```
Wait ~30 seconds, then open `http://localhost:5000`.

---

### Issue 4 — evaluate.py connecting to `localhost:5000` instead of `mlflow:5000`
**Error:**
```
ConnectionRefusedError: [Errno 111] Connection refused
HTTPConnectionPool(host='localhost', port=5000)
```
**Cause:** `evaluate.py` was checking `MLFLOW_TRACKING_URI_EXTERNAL` (set to `http://localhost:5000`) before `MLFLOW_TRACKING_URI_INTERNAL` (set to `http://mlflow:5000`). Inside the container, `localhost` does not reach the MLflow service.

**Resolution:** Fixed priority order in `evaluate.py`:
```python
# Correct — internal URI takes precedence when running inside container
_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI_INTERNAL",
    os.getenv("MLFLOW_TRACKING_URI_EXTERNAL", "http://localhost:5000"),
)
```

---

### Issue 5 — PowerShell env var syntax error
**Error:**
```
'MLFLOW_RUN_ID=...' is not recognized as the name of a cmdlet
```
**Cause:** Linux-style `KEY=VALUE command` syntax does not work in PowerShell.

**Resolution:** Use `-e` flag with `docker-compose exec`:
```powershell
docker-compose exec -e MLFLOW_RUN_ID=<run-id> app python scripts/evaluate.py
```

---

### Issue 6 — Threshold scale mismatch
**Problem:** `threshold.json` stores the raw MSE threshold (`mean + 3σ ≈ 47.78`). The anomaly scorer outputs normalized `[0, 1]` percentile scores. Comparing `score >= 47.78` against scores in `[0, 1]` means nothing is ever flagged as anomalous.

**Resolution:** `evaluate.py` now uses `ANOMALY_THRESHOLD` (default `0.65`) for classification of normalized scores. The raw MSE threshold in `threshold.json` is retained as a reference metric only.

---

### Issue 7 — evaluate.py output invisible in PowerShell
**Problem:** Python `logger.info()` output was invisible because MLflow's imports pre-configure the logging system before `logging.basicConfig()` runs. Additionally, tqdm progress bars using `\r` overwrote log lines in the terminal.

**Resolution:**
- Replaced all critical output in `evaluate.py` with `print(..., flush=True)`
- Use PowerShell `Out-File` to capture output:
```powershell
docker-compose exec -e MLFLOW_RUN_ID=<run-id> app python -u scripts/evaluate.py `
  2>&1 | Out-File -FilePath "evaluate_output.txt" -Encoding utf8
Get-Content evaluate_output.txt
```

---

## 4. Complete Run Order — Training Pipeline

Run all commands inside PowerShell from the project root (`C:\Users\Geo\Documents\UBA2026`).

### Step 1 — Generate clean training data
Renames contaminated NDJSON files and generates 1,000 normal-only sessions (seed=42, anomaly_ratio=0.0, no Kafka required):
```powershell
docker-compose exec app python scripts/generate_clean_training_data.py
```

### Step 2 — Convert NDJSON to Parquet
Sessionizes events and extracts 5-feature vectors:
```powershell
docker-compose exec app python scripts/prepare_training_data.py
```

### Step 3 — Train the LSTM-Autoencoder
Trains on normal-only Parquet, logs model + percentile curve + threshold.json to MLflow, tags run with `data=normal_only, seed=42, anomaly_ratio=0.0`:
```powershell
docker-compose exec app python -c "from src.models.trainer import train; train(parquet_path='/app/data/raw/normal/features')"
```
Note the MLflow run ID printed at the end — needed for evaluate.py.

### Step 4 — Generate test dataset
Generates 500 mixed sessions (seed=99, anomaly_ratio=0.20, no Kafka required):
```powershell
docker-compose exec app python scripts/generate_test_data.py
```

### Step 5 — Evaluate
Loads model from MLflow, featurizes test_mixed.csv, computes metrics, saves plots to MLflow:
```powershell
docker-compose exec -e MLFLOW_RUN_ID=<run-id> app python -u scripts/evaluate.py `
  2>&1 | Out-File -FilePath "evaluate_output.txt" -Encoding utf8
Get-Content evaluate_output.txt
```

---

## 5. First Evaluation Results (Run ID: 949e13b54ef34672bdc076b285551143)

### Dataset
| Split | Sessions | Normal | Anomalous |
|-------|----------|--------|-----------|
| Training | ~1,000 | 100% | 0% |
| Test | 500 | 386 (77.2%) | 114 (22.8%) |

### Metrics
| Metric | Value | Target | Status |
|--------|-------|--------|--------|
| Precision | 0.1874 | — | — |
| Recall | 0.7807 | — | — |
| F1-score | 0.3022 | ≥ 0.70 | ❌ FAIL |
| FPR | 1.0000 | ≤ 0.05 | ❌ FAIL |
| FNR | 0.2193 | — | — |
| ROC-AUC | 0.0000 | — | — |

### Confusion Matrix
```
              Predicted Normal   Predicted Anomaly
Actual Normal       0 (TN)           386 (FP)
Actual Anomaly     25 (FN)            89 (TP)
```

---

## 6. Root Cause Analysis — Poor Model Performance

### Finding: Scores are inverted (ROC-AUC = 0.0)
The model assigns **lower** reconstruction error (lower anomaly score) to anomalous sessions than to normal sessions. This is the opposite of the expected behavior.

### Why this happens
The anomalous session patterns generated by `LogGenerator` are highly repetitive:
- `bulk_access`: 20–50 consecutive `file_read` events
- `brute_force`: 5–15 consecutive `login_fail` events

Repetitive sequences are **easy for an LSTM to predict and reconstruct**, resulting in low MSE. Normal sessions have more varied, unpredictable event sequences that result in higher MSE.

Additionally, the test sessions (seed=99) were generated with slightly different timing characteristics than the training sessions (seed=42), making even normal test sessions appear unusual to the trained model.

### Additional contributing factors
- Training data volume may be insufficient (1,000 sessions)
- The model may need more training epochs before early stopping triggers
- The anomalous session generator may need more realistic (less mechanically repetitive) attack patterns

---

## 7. Next Steps

1. **Retrain** after verifying `generate_clean_training_data.py` ran and new Parquet was built
2. **Increase training sessions** — try `TRAIN_NUM_SESSIONS=5000`
3. **Review anomaly generation patterns** in `src/ingestion/log_generator.py` — add more variance to attack sequences so they are less predictable
4. **Tune the threshold** — try lower values (0.3–0.5) to see if discrimination improves
5. **Check MLflow UI** at `http://localhost:5000` — verify the `data=normal_only` tag appears on the new run, confirming clean data was used

---

*Report generated: 2026-04-15*
*Pipeline status: Evaluation complete — SLOs not yet met — retraining required*
