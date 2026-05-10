# Task: Align C3P Docker implementation with Colab v4 validated results

## Objective
Verify and fix `src/models/c3p_miner.py` so its algorithm exactly matches the
Colab v4 notebook that achieved AUC=0.8925, Recall=39.3%, FPR=3.41% on CERT r4.2.
Then update the threshold and create an evaluation script that reproduces the
Colab v4 classification report.

## Target metrics (acceptance criteria from Colab v4)
- AUC-ROC : 0.8925  (tolerance ±0.005, must be ≥ 0.8875)
- Recall  : 39.3%   (373 / 949 insiders, tolerance ±2%)
- FPR     : 3.41%   (must be ≤ 5.0% SLO)
- Youden J: 0.3589  (J = Recall − FPR)
- Threshold: T = 0.90  (Youden-optimal, W1: 0.7×mean + 0.3×max)
- Anomalous sessions: 949 of 1,472,971 (Fix 5 strict labeling)

## Step 1 — Audit c3p_miner.py

Read `src/models/c3p_miner.py` and verify EVERY parameter below.
Report any discrepancy as: "MISMATCH: <param> is <actual>, should be <expected>".

Required values:
- smoothing_alpha (Laplace)  : 1.0
- vocab_size                 : 512  (8^3 event types)
- pattern_length             : 3    (trigram)
- mean_weight                : 0.7
- max_weight                 : 0.3
- Aggregation formula        : raw = 0.7 × mean(surprisals) + 0.3 × max(surprisals)
- Surprisal formula          : −log2((count + alpha) / (total + alpha × vocab_size))
- Short session (<3 events)  : return 0.0
- Normalization              : percentile rank = searchsorted(curve, raw) / len(curve)
- Interface methods          : fit(), score_session(), extract_trigrams() — DO NOT CHANGE

## Step 2 — Fix any discrepancies

Apply the minimum changes needed to make c3p_miner.py match the spec above.
Do NOT change the public interface (fit, score_session, extract_trigrams).
Do NOT change Redis key names or connection logic.
Do NOT add or remove class methods beyond what is needed.

## Step 3 — Update threshold

Find where the C3P operating threshold is stored (likely `threshold.json` or
an env var like `C3P_THRESHOLD` or `ANOMALY_THRESHOLD`).

Set the C3P standalone threshold to 0.90.

If threshold.json exists, update it. If it is controlled by .env, update .env.example
and document the change. The ensemble ANOMALY_THRESHOLD (0.65) is separate — do NOT change it.

## Step 4 — Update or create scripts/evaluate_cert.py

Create or update `scripts/evaluate_cert.py` to produce a full classification report
from the already-scored `data/cert_final_scores.csv`.

The script must:
1. Load `data/cert_final_scores.csv` (columns: session_id, user_id, c3p_score, is_anomaly, label)
2. Sweep thresholds 0.10 to 0.99 in steps of 0.01
3. Find the Youden-optimal threshold within FPR ≤ 5%
4. At that threshold, print:
   a. sklearn classification_report(labels, predictions, target_names=["Normal","Anomalous"], digits=4)
   b. Confusion matrix: TP, TN, FP, FN
   c. AUC-ROC
   d. FPR
   e. Recall (= TP / (TP + FN))
   f. Youden J = Recall − FPR
   g. Threshold used
5. Print a PASS/FAIL verdict:
   - PASS if AUC ≥ 0.8875 AND FPR ≤ 0.039 AND Recall ≥ 0.37
   - FAIL otherwise, with which criterion failed
6. Exit with code 0 on PASS, code 1 on FAIL

Target output format (must match this structure):
```
============================================================
  C3P DOCKER EVALUATION — CERT r4.2
============================================================

  Dataset: 1,472,971 sessions | 949 anomalous (0.064%)
  Youden-optimal threshold: T=0.90  (FPR ≤ 5%)

  Classification Report:
                precision    recall  f1-score   support
  Normal         0.9994    0.9659    0.9824   1472022
  Anomalous      0.0074    0.3930    0.0145       949

  Confusion Matrix: TP=373  TN=1421799  FP=50223  FN=576

  AUC-ROC   : 0.8925
  Recall    : 0.3930  (373 of 949 insiders detected)
  FPR       : 0.0341  (3.41%)
  Youden J  : 0.3589

  VERDICT: PASS — AUC=0.8925 ≥ 0.8875 | FPR=3.41% ≤ 3.9% | Recall=39.3% ≥ 37%
============================================================
```

## Step 5 — Write / update unit tests

File: `tests/test_models/test_c3p_miner.py`

Write or verify ALL of these 8 tests exist and pass:

```python
def test_c3p_surprisal_formula()
    # After fit on 5+ sessions, known trigram surprisal < unseen trigram surprisal

def test_c3p_aggregation_weights()
    # raw_score == 0.7 * mean_surprisal + 0.3 * max_surprisal
    # NOT equal to pure mean (0.7*mean + 0.0*max) or pure max

def test_c3p_laplace_smoothing()
    # Score for unseen trigram is finite (not inf, not nan)
    # Because: (0 + 1.0) / (total + 1.0 * 512) > 0

def test_c3p_short_session()
    # score_session(["login_success", "file_read"]) == 0.0  (< 3 events)

def test_c3p_normalization_range()
    # 0.0 <= score <= 1.0 for any session after fit + build_percentile_curve

def test_c3p_vocab_512()
    # C3PMiner().vocab_size == 512

def test_c3p_alpha_1()
    # C3PMiner().alpha == 1.0  (or smoothing_alpha == 1.0)

def test_c3p_anomalous_scores_higher()
    # After fit on normal sessions, a session of all-net_upload scores higher
    # than a session matching the training distribution
    # (median anomalous > median normal, or at minimum mean anomalous > mean normal)
```

Use pytest-mock to mock Redis. Do not require Docker or live services.
All 8 tests must pass with: pytest tests/test_models/test_c3p_miner.py -v

## Step 6 — Run and verify

Run in this exact order:

```bash
# 1. Unit tests (no Docker needed)
pytest tests/test_models/test_c3p_miner.py -v

# 2. Integration evaluation (Docker must be running)
docker exec -e CERT_DATA_PATH=/app/data/raw/cert app python scripts/evaluate_cert.py
```

Report the full output of both commands.

If evaluate_cert.py returns FAIL:
- Check if the percentile curve in Redis was built from synthetic data (not CERT)
- If so, rebuild it: docker exec app python scripts/recalibrate_c3p.py
  (create this script if it doesn't exist — it loads CERT normal sessions,
   calls miner.fit() + miner.build_percentile_curve(), stores curve in Redis)
- Re-run evaluate_cert.py

## Constraints (DO NOT violate)

- DO NOT change: ENS_LSTM_W=0.6, ENS_C3P_W=0.4
- DO NOT change: SEQ_LEN=50, FEAT_DIM=5, HIDDEN=64, LATENT=32, N_LAYERS=2
- DO NOT change: DROPOUT=0.2, LR=1e-3, BATCH=64, GRAD_CLIP=1.0
- DO NOT import ctgan_augmenter in trainer.py or any training path
- DO NOT change the public interface of C3PMiner
- DO NOT retrain the LSTM as part of this task
- Sigmoid must remain on decoder output
- All features must remain normalized to [0,1]

## Success criteria

This task is complete when:
1. pytest tests/test_models/test_c3p_miner.py -v → 8 tests PASSED
2. docker exec app python scripts/evaluate_cert.py → VERDICT: PASS
3. AUC reported by evaluate_cert.py ≥ 0.8875
4. FPR reported ≤ 0.039
5. No locked values were changed
