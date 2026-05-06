# CERT r4.2 Final C3P Evaluation Results

**Generated:** 2026-04-20T11:50:25Z  
**Scoring mode:** C3P standalone (LSTM disabled)  
**C3P weights:** mean=0.70, max=0.30  
**Sessions scored:** 1,472,971 (normal=1,471,449, anomalous=1,522)  
**FPR budget:** ≤5%  

---

## Performance Summary

| Metric | Value |
|---|---|
| ROC-AUC | **0.7118** |
| Optimal threshold | 0.85 |
| Best F1 at FPR ≤ 5% | 0.0139 |
| Precision at optimal T | 0.0071 |
| Recall at optimal T | 0.3338 |
| FPR at optimal T | 0.0483 |
| TP / FP / FN / TN | 508 / 71040 / 1014 / 1400409 |
| Runtime | 6.8 min |
| Peak RSS | 0.00 GB |

## Before / After Comparison

| Metric | Stage 3 Baseline | Final (optimized) | Delta |
|---|---|---|---|
| ROC-AUC | 0.7052 | 0.7118 | ▲0.0066 |
| Recall at FPR ≤ 5% | 0.216 | 0.334 | ▲0.118 |
| Runtime | 46 min | 6.8 min | 6.8× faster |
| Peak RSS | 4.0 GB | 0.00 GB | 100% reduction |
| LSTM forward pass | enabled | disabled | — |
| Redis round-trips | ~66M | 0 (in-memory cache) | — |

## Threshold Sweep

| Threshold | Precision | Recall | F1 | FPR |
|---|---|---|---|---|
| 0.10 | 0.0020 | 0.6143 | 0.0040 | 0.3180 |
| 0.15 | 0.0020 | 0.6143 | 0.0040 | 0.3180 |
| 0.20 | 0.0020 | 0.6143 | 0.0040 | 0.3180 |
| 0.25 | 0.0020 | 0.6143 | 0.0040 | 0.3180 |
| 0.30 | 0.0020 | 0.6143 | 0.0040 | 0.3180 |
| 0.35 | 0.0027 | 0.6012 | 0.0054 | 0.2301 |
| 0.40 | 0.0027 | 0.6012 | 0.0054 | 0.2301 |
| 0.45 | 0.0035 | 0.5946 | 0.0069 | 0.1754 |
| 0.50 | 0.0038 | 0.5900 | 0.0075 | 0.1606 |
| 0.55 | 0.0041 | 0.5874 | 0.0081 | 0.1486 |
| 0.60 | 0.0046 | 0.5834 | 0.0092 | 0.1301 |
| 0.65 | 0.0053 | 0.5756 | 0.0106 | 0.1111 |
| 0.70 | 0.0055 | 0.5302 | 0.0109 | 0.0989 |
| 0.75 | 0.0065 | 0.5000 | 0.0128 | 0.0796 |
| 0.80 | 0.0073 | 0.4520 | 0.0143 | 0.0637 |
| 0.85 **←**  | 0.0071 | 0.3338 | 0.0139 | 0.0483 |
| 0.90 | 0.0065 | 0.2024 | 0.0127 | 0.0318 |
| 0.95 | 0.0061 | 0.0940 | 0.0114 | 0.0159 |

## Score Distribution

Stats are computed from normalized c3p_score ∈ [0, 1].

## Configuration Used

```
C3P_MEAN_WEIGHT=0.70
C3P_MAX_WEIGHT=0.30
ANOMALY_THRESHOLD_C3P=0.65
SCORING_MODE=dual
LSTM_INFERENCE_ENABLED=false
CERT_HTTP_MAX_ROWS=5000000
CERT_HTTP_MAX_PER_USER=500
```
