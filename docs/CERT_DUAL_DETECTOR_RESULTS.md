# CERT r4.2 Dual-Detector Evaluation Results

**Generated:** 2026-05-09T04:23:05Z  
**MLFLOW_RUN_ID:** `ec4038764b034bbcb58ae4632ca0a227`  
**Sessions scored:** 1472971  
**Users:** 1000 (70 insider users in ground truth)  
**Labels:** Fix 5 strict combination — exfiltration + data-access overlap within CERT activity window (Colab v4 aligned, evaluate_cert_final.py methodology)  
**Label granularity:** session-level (strict)  

---

## Task 3.1 — Threshold Scan

Swept thresholds 0.10 – 0.95 (step 0.05) for each channel independently.  **Optimal** = max F1 subject to FPR ≤ 5%; falls back to min-FPR row if no threshold qualifies.

| Channel | ROC-AUC |
|---|---|
| LSTM | 0.2101 |
| C3P  | 0.8925 |

### LSTM Threshold Table

| Threshold | TP | FP | FN | TN | Precision | Recall | F1 | FPR | Note |
|---|---|---|---|---|---|---|---|---|---|
| 0.10 | 933 | 1457893 | 16 | 14129 | 0.0006 | 0.9831 | 0.0013 | 0.9904 |  |
| 0.15 | 885 | 1442320 | 64 | 29702 | 0.0006 | 0.9326 | 0.0012 | 0.9798 |  |
| 0.20 | 835 | 1425237 | 114 | 46785 | 0.0006 | 0.8799 | 0.0012 | 0.9682 |  |
| 0.25 | 747 | 1382060 | 202 | 89962 | 0.0005 | 0.7871 | 0.0011 | 0.9389 |  |
| 0.30 | 680 | 1347676 | 269 | 124346 | 0.0005 | 0.7165 | 0.0010 | 0.9155 |  |
| 0.35 | 607 | 1316459 | 342 | 155563 | 0.0005 | 0.6396 | 0.0009 | 0.8943 |  |
| 0.40 | 544 | 1281045 | 405 | 190977 | 0.0004 | 0.5732 | 0.0008 | 0.8703 |  |
| 0.45 | 485 | 1242661 | 464 | 229361 | 0.0004 | 0.5111 | 0.0008 | 0.8442 |  |
| 0.50 | 437 | 1206147 | 512 | 265875 | 0.0004 | 0.4605 | 0.0007 | 0.8194 |  |
| 0.55 | 370 | 1182115 | 579 | 289907 | 0.0003 | 0.3899 | 0.0006 | 0.8031 |  |
| 0.60 | 329 | 1164693 | 620 | 307329 | 0.0003 | 0.3467 | 0.0006 | 0.7912 |  |
| 0.65 | 257 | 1138271 | 692 | 333751 | 0.0002 | 0.2708 | 0.0005 | 0.7733 |  |
| 0.70 | 215 | 1095292 | 734 | 376730 | 0.0002 | 0.2266 | 0.0004 | 0.7441 |  |
| 0.75 | 149 | 1048949 | 800 | 423073 | 0.0001 | 0.1570 | 0.0003 | 0.7126 |  |
| 0.80 | 120 | 1031726 | 829 | 440296 | 0.0001 | 0.1264 | 0.0002 | 0.7009 |  |
| 0.85 | 78 | 441648 | 871 | 1030374 | 0.0002 | 0.0822 | 0.0004 | 0.3000 |  |
| 0.90 | 17 | 23359 | 932 | 1448663 | 0.0007 | 0.0179 | 0.0014 | 0.0159 | **optimal** |
| 0.95 | 12 | 16922 | 937 | 1455100 | 0.0007 | 0.0126 | 0.0013 | 0.0115 |  |

**Optimal LSTM threshold: T=0.90** — F1=0.0014  Precision=0.0007  Recall=0.0179  FPR=0.0159

### C3P Threshold Table

| Threshold | TP | FP | FN | TN | Precision | Recall | F1 | FPR | Note |
|---|---|---|---|---|---|---|---|---|---|
| 0.10 | 859 | 467949 | 90 | 1004073 | 0.0018 | 0.9052 | 0.0037 | 0.3179 |  |
| 0.15 | 859 | 467949 | 90 | 1004073 | 0.0018 | 0.9052 | 0.0037 | 0.3179 |  |
| 0.20 | 859 | 467949 | 90 | 1004073 | 0.0018 | 0.9052 | 0.0037 | 0.3179 |  |
| 0.25 | 859 | 467949 | 90 | 1004073 | 0.0018 | 0.9052 | 0.0037 | 0.3179 |  |
| 0.30 | 859 | 467949 | 90 | 1004073 | 0.0018 | 0.9052 | 0.0037 | 0.3179 |  |
| 0.35 | 859 | 313774 | 90 | 1158248 | 0.0027 | 0.9052 | 0.0054 | 0.2132 |  |
| 0.40 | 859 | 313774 | 90 | 1158248 | 0.0027 | 0.9052 | 0.0054 | 0.2132 |  |
| 0.45 | 859 | 258132 | 90 | 1213890 | 0.0033 | 0.9052 | 0.0066 | 0.1754 |  |
| 0.50 | 859 | 236383 | 90 | 1235639 | 0.0036 | 0.9052 | 0.0072 | 0.1606 |  |
| 0.55 | 859 | 218580 | 90 | 1253442 | 0.0039 | 0.9052 | 0.0078 | 0.1485 |  |
| 0.60 | 842 | 191453 | 107 | 1280569 | 0.0044 | 0.8872 | 0.0087 | 0.1301 |  |
| 0.65 | 794 | 164614 | 155 | 1307408 | 0.0048 | 0.8367 | 0.0095 | 0.1118 |  |
| 0.70 | 721 | 145643 | 228 | 1326379 | 0.0049 | 0.7597 | 0.0098 | 0.0989 |  |
| 0.75 | 683 | 117126 | 266 | 1354896 | 0.0058 | 0.7197 | 0.0115 | 0.0796 |  |
| 0.80 | 609 | 93883 | 340 | 1378139 | 0.0064 | 0.6417 | 0.0128 | 0.0638 |  |
| 0.85 | 506 | 71042 | 443 | 1400980 | 0.0071 | 0.5332 | 0.0140 | 0.0483 | **optimal** |
| 0.90 | 348 | 46843 | 601 | 1425179 | 0.0074 | 0.3667 | 0.0145 | 0.0318 |  |
| 0.95 | 75 | 23422 | 874 | 1448600 | 0.0032 | 0.0790 | 0.0061 | 0.0159 |  |

**Optimal C3P threshold: T=0.85** — F1=0.0140  Precision=0.0071  Recall=0.5332  FPR=0.0483

### Conclusions

- LSTM ROC-AUC=0.2101 is **below 0.5**, indicating anti-correlation with insider threats on CERT r4.2.  MSE averages reconstruction error over all 50 timesteps, diluting the sparse malicious events embedded in insider sessions.  T_lstm will be set to **1.0 (disabled)** in Tasks 3.2 and beyond.
- C3P ROC-AUC=0.8925 at T=0.85 is the dominant detection signal.  FPR ≤ 5% constraint satisfied at the optimal C3P threshold.

---

## Task 3.2 — Dual-Mode Combined

Thresholds used: **T_lstm=1.00**  **T_c3p=0.85**  
*(LSTM AUC=0.2101 < 0.5 → T_lstm set to 1.0; LSTM effectively disabled)*  
Logic: `is_anomaly = lstm_score ≥ T_lstm OR c3p_score ≥ T_c3p`

### Confusion Matrix

| | Predicted Positive | Predicted Negative |
|---|---|---|
| **Actual Positive** | TP = 506 | FN = 443 |
| **Actual Negative** | FP = 71719 | TN = 1400303 |

| Metric | Value |
|---|---|
| F1 | 0.0138 |
| Precision | 0.0070 |
| Recall | 0.5332 |
| FPR | 0.0487 |

### trigger_source Distribution

| trigger_source | Count | % of Alerts |
|---|---|---|
| lstm | 677 | 0.9% |
| c3p | 71336 | 98.8% |
| both | 212 | 0.3% |
| *(no alert)* | 1400746 | — |
| **Total alerts** | **72225** | |

### Conclusions

- Dominant trigger source: `c3p` (71336 alerts, 98.8%).
- Combined dual-detector: F1=0.0138  FPR=0.0487.

---

## Task 3.3 — Mode Comparison

| Config | Threshold(s) | ROC-AUC | F1 | Precision | Recall | FPR |
|---|---|---|---|---|---|---|
| A — C3P only | T_c3p=0.85 | 0.8925 | 0.0140 | 0.0071 | 0.5332 | 0.0483 |
| B — LSTM only | T_lstm=0.90 | 0.2101 | 0.0014 | 0.0007 | 0.0179 | 0.0159 |
| C — Ensemble 60/40 | T_ens=0.75 | 0.6713 | 0.0051 | 0.0026 | 0.1781 | 0.0444 |
| D — Dual OR (both active) | T_lstm=0.90, T_c3p=0.85 | 0.6504 | 0.0113 | 0.0057 | 0.5364 | 0.0604 |
| E — Dual OR (T_lstm=1.0) | T_lstm=1.00, T_c3p=0.85 | 0.8925 | 0.0140 | 0.0071 | 0.5332 | 0.0483 |

### Conclusions

- **Best F1:** A — C3P only → F1=0.0140
- **Best ROC-AUC:** A — C3P only → AUC=0.8925
- C3P alone (0.0140) outperforms ensemble (0.0051), confirming that LSTM's inverted signal contaminates weighted averaging.

---

## Task 3.4 — Trigger Source Analysis

True positive alerts (from Task 3.2): **506**

| trigger_source | TP Count |
|---|---|
| c3p | 506 |

*No LSTM-unique true positives — all TPs were caught by C3P.*

### Conclusions

- LSTM provided no unique true positives.  C3P dominates insider detection on CERT r4.2.
- C3P contributed to 506/506 (100.0%) of true positives.

---

## Task 3.5 — Score Distributions

### LSTM Score Statistics

| Group | Count | Mean | Median | Std | P25 | P75 | P95 | Min | Max |
|---|---|---|---|---|---|---|---|---|---|
| Normal | 1472022.0000 | 0.7332 | 0.8291 | 0.2177 | 0.6924 | 0.8557 | 0.8949 | 0.0203 | 1.0000 |
| Anomalous | 949.0000 | 0.4808 | 0.4608 | 0.2373 | 0.2747 | 0.6861 | 0.8696 | 0.0430 | 0.9937 |

**Separation ratio** (mean_anomalous / mean_normal): **0.6557×**

### C3P Score Statistics

| Group | Count | Mean | Median | Std | P25 | P75 | P95 | Min | Max |
|---|---|---|---|---|---|---|---|---|---|
| Normal | 1472022.0000 | 0.1791 | 0.0000 | 0.2901 | 0.0000 | 0.3301 | 0.8429 | 0.0000 | 1.0000 |
| Anomalous | 949.0000 | 0.7637 | 0.8784 | 0.2679 | 0.7086 | 0.9264 | 0.9652 | 0.0000 | 0.9958 |

**Separation ratio** (mean_anomalous / mean_normal): **4.2637×**

Raw scores saved to `data/cert_dual_scores.csv` for plotting.

### Conclusions

- C3P has better class separation (4.2637×) than LSTM (0.6557×).
- At least one detector shows poor separation (ratio ≤ 1.0); scores overlap.

---

## Overall Summary

| Finding | Value |
|---|---|
| LSTM ROC-AUC | 0.2101 |
| C3P ROC-AUC | 0.8925 |
| T_lstm (Task 3.1 optimal) | 0.90 |
| T_lstm (effective, Tasks 3.2+) | 1.00 |
| T_c3p (optimal) | 0.85 |
| Dual-mode F1 | 0.0138 |
| Dual-mode FPR | 0.0487 |
| Best config (F1) | A — C3P only (0.0140) |
| LSTM-unique TPs | 0 |
| LSTM score separation | 0.6557× |
| C3P score separation | 4.2637× |

### Recommendations

1. **Recommended config:** A — C3P only — F1=0.0140  FPR=0.0483.
2. **Disable LSTM** (T_lstm=1.0) for CERT-domain insider threat detection.  MSE-based scoring is anti-correlated with sparse insider events.  LSTM remains valid for detecting automated/scripted attacks (distributed anomalies).
3. **C3P at T=0.85** is the primary engine for insider-threat detection on CERT r4.2 (ROC-AUC=0.8925).
