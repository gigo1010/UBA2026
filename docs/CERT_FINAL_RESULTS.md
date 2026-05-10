# CERT r4.2 Final C3P Evaluation Results — Stage 5 (Fix 5 Labeling)

**Generated:** 2026-05-07T10:03:58Z  
**Scoring mode:** C3P standalone (LSTM disabled)  
**Labeling:** Fix 5 strict combination (exfiltration + access required)  
**C3P weights:** mean=0.70, max=0.30  
**Threshold selection:** Youden's J statistic (J = Recall − FPR)  
**Sessions scored:** 1,472,971 (normal=1,472,022, anomalous=949)  
**FPR budget:** ≤5%  

---

## Performance Summary

| Metric | Value |
|---|---|
| ROC-AUC | **0.8925** |
| Youden-optimal threshold | 0.85 |
| Youden's J at optimal T | 0.4849 |
| Precision at optimal T | 0.0071 |
| Recall at optimal T | **0.5332** |
| FPR at optimal T | 0.0483 |
| TP / FP / FN / TN | 506 / 71,042 / 443 / 1,400,980 |
| Runtime | 7.9 min |
| Peak RSS | 0.00 GB |

## Stage 4 → Stage 5 Comparison

| Metric | Stage 4 (event-level labels) | Stage 5 (Fix 5 labels) | Delta |
|---|---|---|---|
| Anomalous sessions | 1,522 | 949 | -573 |
| ROC-AUC | 0.7118 | 0.8925 | ▲0.1807 |
| Recall at FPR ≤ 5% | 0.3338 | 0.5332 | ▲0.1994 |
| Threshold selection | F1-optimal | Youden's J | — |
| Labeling | Event-level IDs | Fix 5 combination | — |

## Threshold Sweep (Youden's J)

| Threshold | Precision | Recall | F1 | FPR | Youden J |
|---|---|---|---|---|---|
| 0.10 | 0.0018 | 0.9052 | 0.0037 | 0.3179 | 0.5873 |
| 0.20 | 0.0018 | 0.9052 | 0.0037 | 0.3179 | 0.5873 |
| 0.40 | 0.0025 | 0.9052 | 0.0050 | 0.2301 | 0.6751 |
| 0.55 | 0.0039 | 0.9052 | 0.0078 | 0.1485 | 0.7566 |
| 0.80 | 0.0064 | 0.6417 | 0.0128 | 0.0638 | 0.5779 |
| 0.85 **←** | 0.0071 | 0.5332 | 0.0140 | 0.0483 | 0.4849 |

## Configuration Used

```
C3P_MEAN_WEIGHT=0.70
C3P_MAX_WEIGHT=0.30
ANOMALY_THRESHOLD_C3P=0.90
SCORING_MODE=dual
LSTM_INFERENCE_ENABLED=false
CERT_HTTP_MAX_ROWS=5000000
CERT_HTTP_MAX_PER_USER=500
LABELING=fix5_strict_combination
```
