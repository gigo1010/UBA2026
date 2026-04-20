# CERT r4.2 Dual-Detector Evaluation Results

**Generated:** 2026-04-19T08:31:37Z  
**MLFLOW_RUN_ID:** `fb9dd04129ad43c1af76899338f3d9ff`  
**Sessions scored:** 1472971  
**Users:** 1000 (70 insider users in ground truth)  
**Labels:** Broad per-user labels from `insiders.csv` (strict session-level labels not available — run `scripts/cleanup_cert_labels.py` to generate them) → inline strict labeling active via 7323 CERT scenario event IDs (session_id matching unavailable: UUIDs are random)  
**Label granularity:** user-level (broad)  

---

## Task 3.1 — Threshold Scan

Swept thresholds 0.10 – 0.95 (step 0.05) for each channel independently.  **Optimal** = max F1 subject to FPR ≤ 5%; falls back to min-FPR row if no threshold qualifies.

| Channel | ROC-AUC |
|---|---|
| LSTM | 0.3448 |
| C3P  | 0.7109 |

### LSTM Threshold Table

| Threshold | TP | FP | FN | TN | Precision | Recall | F1 | FPR | Note |
|---|---|---|---|---|---|---|---|---|---|
| 0.10 | 1090 | 1358174 | 462 | 113245 | 0.0008 | 0.7023 | 0.0016 | 0.9230 |  |
| 0.15 | 978 | 1280123 | 574 | 191296 | 0.0008 | 0.6302 | 0.0015 | 0.8700 |  |
| 0.20 | 873 | 1200406 | 679 | 271013 | 0.0007 | 0.5625 | 0.0015 | 0.8158 |  |
| 0.25 | 790 | 1141611 | 762 | 329808 | 0.0007 | 0.5090 | 0.0014 | 0.7759 |  |
| 0.30 | 744 | 1104796 | 808 | 366623 | 0.0007 | 0.4794 | 0.0013 | 0.7508 |  |
| 0.35 | 705 | 1073651 | 847 | 397768 | 0.0007 | 0.4543 | 0.0013 | 0.7297 |  |
| 0.40 | 453 | 839836 | 1099 | 631583 | 0.0005 | 0.2919 | 0.0011 | 0.5708 |  |
| 0.45 | 381 | 640198 | 1171 | 831221 | 0.0006 | 0.2455 | 0.0012 | 0.4351 |  |
| 0.50 | 346 | 526409 | 1206 | 945010 | 0.0007 | 0.2229 | 0.0013 | 0.3578 |  |
| 0.55 | 278 | 208285 | 1274 | 1263134 | 0.0013 | 0.1791 | 0.0026 | 0.1416 |  |
| 0.60 | 234 | 178683 | 1318 | 1292736 | 0.0013 | 0.1508 | 0.0026 | 0.1214 |  |
| 0.65 | 206 | 151886 | 1346 | 1319533 | 0.0014 | 0.1327 | 0.0027 | 0.1032 |  |
| 0.70 | 161 | 108164 | 1391 | 1363255 | 0.0015 | 0.1037 | 0.0029 | 0.0735 |  |
| 0.75 | 125 | 74281 | 1427 | 1397138 | 0.0017 | 0.0805 | 0.0033 | 0.0505 |  |
| 0.80 | 38 | 28805 | 1514 | 1442614 | 0.0013 | 0.0245 | 0.0025 | 0.0196 | **optimal** |
| 0.85 | 0 | 0 | 1552 | 1471419 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |  |
| 0.90 | 0 | 0 | 1552 | 1471419 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |  |
| 0.95 | 0 | 0 | 1552 | 1471419 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |  |

**Optimal LSTM threshold: T=0.80** — F1=0.0025  Precision=0.0013  Recall=0.0245  FPR=0.0196

### C3P Threshold Table

| Threshold | TP | FP | FN | TN | Precision | Recall | F1 | FPR | Note |
|---|---|---|---|---|---|---|---|---|---|
| 0.10 | 953 | 468083 | 599 | 1003336 | 0.0020 | 0.6140 | 0.0041 | 0.3181 |  |
| 0.15 | 953 | 468083 | 599 | 1003336 | 0.0020 | 0.6140 | 0.0041 | 0.3181 |  |
| 0.20 | 953 | 468083 | 599 | 1003336 | 0.0020 | 0.6140 | 0.0041 | 0.3181 |  |
| 0.25 | 953 | 468083 | 599 | 1003336 | 0.0020 | 0.6140 | 0.0041 | 0.3181 |  |
| 0.30 | 953 | 468083 | 599 | 1003336 | 0.0020 | 0.6140 | 0.0041 | 0.3181 |  |
| 0.35 | 953 | 468083 | 599 | 1003336 | 0.0020 | 0.6140 | 0.0041 | 0.3181 |  |
| 0.40 | 921 | 305921 | 631 | 1165498 | 0.0030 | 0.5934 | 0.0060 | 0.2079 |  |
| 0.45 | 921 | 305921 | 631 | 1165498 | 0.0030 | 0.5934 | 0.0060 | 0.2079 |  |
| 0.50 | 908 | 239056 | 644 | 1232363 | 0.0038 | 0.5851 | 0.0075 | 0.1625 |  |
| 0.55 | 904 | 218747 | 648 | 1252672 | 0.0041 | 0.5825 | 0.0082 | 0.1487 |  |
| 0.60 | 899 | 196713 | 653 | 1274706 | 0.0045 | 0.5793 | 0.0090 | 0.1337 |  |
| 0.65 | 893 | 169678 | 659 | 1301741 | 0.0052 | 0.5754 | 0.0104 | 0.1153 |  |
| 0.70 | 823 | 146185 | 729 | 1325234 | 0.0056 | 0.5303 | 0.0111 | 0.0993 |  |
| 0.75 | 777 | 130421 | 775 | 1340998 | 0.0059 | 0.5006 | 0.0117 | 0.0886 |  |
| 0.80 | 737 | 106905 | 815 | 1364514 | 0.0068 | 0.4749 | 0.0135 | 0.0727 |  |
| 0.85 | 562 | 75041 | 990 | 1396378 | 0.0074 | 0.3621 | 0.0146 | 0.0510 |  |
| 0.90 | 335 | 50262 | 1217 | 1421157 | 0.0066 | 0.2159 | 0.0128 | 0.0342 | **optimal** |
| 0.95 | 158 | 25995 | 1394 | 1445424 | 0.0060 | 0.1018 | 0.0114 | 0.0177 |  |

**Optimal C3P threshold: T=0.90** — F1=0.0128  Precision=0.0066  Recall=0.2159  FPR=0.0342

### Conclusions

- LSTM ROC-AUC=0.3448 is **below 0.5**, indicating anti-correlation with insider threats on CERT r4.2.  MSE averages reconstruction error over all 50 timesteps, diluting the sparse malicious events embedded in insider sessions.  T_lstm will be set to **1.0 (disabled)** in Tasks 3.2 and beyond.
- C3P ROC-AUC=0.7109 at T=0.90 is the dominant detection signal.  FPR ≤ 5% constraint satisfied at the optimal C3P threshold.

---

## Task 3.2 — Dual-Mode Combined

Thresholds used: **T_lstm=1.00**  **T_c3p=0.90**  
*(LSTM AUC=0.3448 < 0.5 → T_lstm set to 1.0; LSTM effectively disabled)*  
Logic: `is_anomaly = lstm_score ≥ T_lstm OR c3p_score ≥ T_c3p`

### Confusion Matrix

| | Predicted Positive | Predicted Negative |
|---|---|---|
| **Actual Positive** | TP = 335 | FN = 1217 |
| **Actual Negative** | FP = 50262 | TN = 1421157 |

| Metric | Value |
|---|---|
| F1 | 0.0128 |
| Precision | 0.0066 |
| Recall | 0.2159 |
| FPR | 0.0342 |

### trigger_source Distribution

| trigger_source | Count | % of Alerts |
|---|---|---|
| lstm | 0 | 0.0% |
| c3p | 50597 | 100.0% |
| both | 0 | 0.0% |
| *(no alert)* | 1422374 | — |
| **Total alerts** | **50597** | |

### Conclusions

- Dominant trigger source: `c3p` (50597 alerts, 100.0%).
- Combined dual-detector: F1=0.0128  FPR=0.0342.

---

## Task 3.3 — Mode Comparison

| Config | Threshold(s) | ROC-AUC | F1 | Precision | Recall | FPR |
|---|---|---|---|---|---|---|
| A — C3P only | T_c3p=0.90 | 0.7109 | 0.0128 | 0.0066 | 0.2159 | 0.0342 |
| B — LSTM only | T_lstm=0.80 | 0.3448 | 0.0025 | 0.0013 | 0.0245 | 0.0196 |
| C — Ensemble 60/40 | T_ens=0.70 | 0.5978 | 0.0078 | 0.0040 | 0.1360 | 0.0355 |
| D — Dual OR (both active) | T_lstm=0.80, T_c3p=0.90 | 0.6587 | 0.0092 | 0.0047 | 0.2307 | 0.0515 |
| E — Dual OR (T_lstm=1.0) | T_lstm=1.00, T_c3p=0.90 | 0.7109 | 0.0128 | 0.0066 | 0.2159 | 0.0342 |

### Conclusions

- **Best F1:** A — C3P only → F1=0.0128
- **Best ROC-AUC:** A — C3P only → AUC=0.7109
- C3P alone (0.0128) outperforms ensemble (0.0078), confirming that LSTM's inverted signal contaminates weighted averaging.

---

## Task 3.4 — Trigger Source Analysis

True positive alerts (from Task 3.2): **335**

| trigger_source | TP Count |
|---|---|
| c3p | 335 |

*No LSTM-unique true positives — all TPs were caught by C3P.*

### Conclusions

- LSTM provided no unique true positives.  C3P dominates insider detection on CERT r4.2.
- C3P contributed to 335/335 (100.0%) of true positives.

---

## Task 3.5 — Score Distributions

### LSTM Score Statistics

| Group | Count | Mean | Median | Std | P25 | P75 | P95 | Min | Max |
|---|---|---|---|---|---|---|---|---|---|
| Normal | 1471419.0000 | 0.4079 | 0.4267 | 0.1869 | 0.3006 | 0.5124 | 0.7500 | 0.0000 | 0.8264 |
| Anomalous | 1552.0000 | 0.3032 | 0.2619 | 0.2458 | 0.0723 | 0.4414 | 0.7738 | 0.0000 | 0.8264 |

**Separation ratio** (mean_anomalous / mean_normal): **0.7433×**

### C3P Score Statistics

| Group | Count | Mean | Median | Std | P25 | P75 | P95 | Min | Max |
|---|---|---|---|---|---|---|---|---|---|
| Normal | 1471419.0000 | 0.1831 | 0.0000 | 0.2943 | 0.0000 | 0.3537 | 0.8529 | 0.0000 | 1.0000 |
| Anomalous | 1552.0000 | 0.5149 | 0.7572 | 0.4218 | 0.0000 | 0.8824 | 0.9674 | 0.0000 | 0.9988 |

**Separation ratio** (mean_anomalous / mean_normal): **2.8113×**

Raw scores saved to `data/cert_dual_scores.csv` for plotting.

### Conclusions

- C3P has better class separation (2.8113×) than LSTM (0.7433×).
- At least one detector shows poor separation (ratio ≤ 1.0); scores overlap.

---

## Overall Summary

| Finding | Value |
|---|---|
| LSTM ROC-AUC | 0.3448 |
| C3P ROC-AUC | 0.7109 |
| T_lstm (Task 3.1 optimal) | 0.80 |
| T_lstm (effective, Tasks 3.2+) | 1.00 |
| T_c3p (optimal) | 0.90 |
| Dual-mode F1 | 0.0128 |
| Dual-mode FPR | 0.0342 |
| Best config (F1) | A — C3P only (0.0128) |
| LSTM-unique TPs | 0 |
| LSTM score separation | 0.7433× |
| C3P score separation | 2.8113× |

### Recommendations

1. **Recommended config:** A — C3P only — F1=0.0128  FPR=0.0342.
2. **Disable LSTM** (T_lstm=1.0) for CERT-domain insider threat detection.  MSE-based scoring is anti-correlated with sparse insider events.  LSTM remains valid for detecting automated/scripted attacks (distributed anomalies).
3. **C3P at T=0.90** is the primary engine for insider-threat detection on CERT r4.2 (ROC-AUC=0.7109).
