# C3P Weight Sweep Results

**Generated:** 2026-04-20T07:18:08Z  
**Sessions scored:** 1472971 (normal=1471449, anomalous=1522)  
**FPR budget:** ≤5%  

---

## Results Table

| Config | W_mean | W_max | ROC-AUC | Best_F1 | Best_T | FPR | Recall |
|---|---|---|---|---|---|---|---|
| W1 (current) | 0.70 | 0.30 | 0.7119 | 0.0142 | 0.95 | 0.0500 | 0.3522 |
| W2 | 0.60 | 0.40 | 0.7111 | 0.0132 | 0.95 | 0.0532 | 0.3489 |
| W3 | 0.50 | 0.50 | 0.7102 | 0.0114 | 0.95 | 0.0500 | 0.2819 |
| W4 | 0.40 | 0.60 | 0.7093 | 0.0110 | 0.95 | 0.0503 | 0.2746 |
| W5 | 0.30 | 0.70 | 0.7083 | 0.0104 | 0.95 | 0.0500 | 0.2582 |
| W6 | 0.20 | 0.80 | 0.7070 | 0.0103 | 0.95 | 0.0500 | 0.2543 |
| W7 (pure max) | 0.00 | 1.00 | 0.7042 | 0.0105 | 0.95 | 0.0507 | 0.2635 |

## Optimal Configuration

**Config:** W1 (current)  
**W_mean:** 0.70  **W_max:** 0.30  
**ROC-AUC:** 0.7119  
**Best F1 at FPR ≤ 5%:** 0.0142  
**Optimal threshold:** 0.95  

## Recommendation

The current 0.7/0.3 ratio is already optimal — no change to `C3P_MEAN_WEIGHT` or `C3P_MAX_WEIGHT` needed.
