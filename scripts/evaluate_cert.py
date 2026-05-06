"""Evaluate C3P Docker results against Colab v4 acceptance criteria.

Reads already-scored data/cert_final_scores.csv — no CERT data re-processing.
Sweeps thresholds 0.10–0.99, finds the Youden-optimal threshold within FPR ≤ 5%,
prints a full sklearn classification report and a PASS/FAIL verdict.

Acceptance criteria (Colab v4):
    AUC-ROC  ≥ 0.8875
    FPR      ≤ 0.039   (3.9%)
    Recall   ≥ 0.37    (37%)

Run:
    python scripts/evaluate_cert.py
    python scripts/evaluate_cert.py --scores data/cert_final_scores.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
)

_PASS_AUC: float = 0.8875
_PASS_FPR: float = 0.039
_PASS_RECALL: float = 0.37


def _load(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        print(f"ERROR: scores file not found: {path}", flush=True)
        sys.exit(1)
    df = pd.read_csv(path, dtype={"c3p_score": float, "label": int})
    required = {"c3p_score", "label"}
    missing = required - set(df.columns)
    if missing:
        print(f"ERROR: missing columns in scores file: {missing}", flush=True)
        sys.exit(1)
    return df


def _youden_threshold(
    scores: np.ndarray, labels: np.ndarray
) -> tuple[float, float, float, float, float]:
    """Return (threshold, recall, fpr, f1, youden_j) for the Youden-optimal
    threshold (max J = Recall − FPR) within FPR ≤ 5%."""
    best = {"t": 0.0, "recall": 0.0, "fpr": 1.0, "f1": 0.0, "j": -1.0}
    thresholds = [round(t / 100, 2) for t in range(10, 100)]

    for t in thresholds:
        preds = (scores >= t).astype(int)
        tp = int(((preds == 1) & (labels == 1)).sum())
        fp = int(((preds == 1) & (labels == 0)).sum())
        fn = int(((preds == 0) & (labels == 1)).sum())
        tn = int(((preds == 0) & (labels == 0)).sum())
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = 2 * prec * recall / (prec + recall) if (prec + recall) > 0 else 0.0
        j = recall - fpr
        if fpr <= 0.05 and j > best["j"]:
            best = {"t": t, "recall": recall, "fpr": fpr, "f1": f1, "j": j}

    return best["t"], best["recall"], best["fpr"], best["f1"], best["j"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scores",
        default=os.path.join("data", "cert_final_scores.csv"),
    )
    args = parser.parse_args()

    df = _load(args.scores)
    scores = df["c3p_score"].to_numpy()
    labels = df["label"].to_numpy()

    n_total = len(labels)
    n_pos = int(labels.sum())
    n_neg = n_total - n_pos

    auc = roc_auc_score(labels, scores)
    threshold, recall, fpr, f1, youden_j = _youden_threshold(scores, labels)

    preds = (scores >= threshold).astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())

    sep = "=" * 60
    print(f"\n{sep}")
    print("  C3P DOCKER EVALUATION — CERT r4.2")
    print(sep)
    print(f"\n  Dataset: {n_total:,} sessions | {n_pos:,} anomalous ({n_pos/n_total*100:.3f}%)")
    print(f"  Youden-optimal threshold: T={threshold:.2f}  (FPR ≤ 5%)")
    print("\n  Classification Report:")
    report = classification_report(
        labels,
        preds,
        target_names=["Normal", "Anomalous"],
        digits=4,
        zero_division=0,
    )
    for line in report.splitlines():
        print(f"  {line}")
    print(f"\n  Confusion Matrix: TP={tp:,}  TN={tn:,}  FP={fp:,}  FN={fn:,}")
    print(f"\n  AUC-ROC   : {auc:.4f}")
    print(f"  Recall    : {recall:.4f}  ({tp:,} of {n_pos:,} insiders detected)")
    print(f"  FPR       : {fpr:.4f}  ({fpr*100:.2f}%)")
    print(f"  Youden J  : {youden_j:.4f}")

    pass_auc = auc >= _PASS_AUC
    pass_fpr = fpr <= _PASS_FPR
    pass_recall = recall >= _PASS_RECALL
    overall = pass_auc and pass_fpr and pass_recall

    print()
    if overall:
        print(
            f"  VERDICT: PASS — "
            f"AUC={auc:.4f} ≥ {_PASS_AUC} | "
            f"FPR={fpr*100:.2f}% ≤ {_PASS_FPR*100:.1f}% | "
            f"Recall={recall*100:.1f}% ≥ {_PASS_RECALL*100:.0f}%"
        )
    else:
        failures = []
        if not pass_auc:
            failures.append(f"AUC={auc:.4f} < {_PASS_AUC}")
        if not pass_fpr:
            failures.append(f"FPR={fpr*100:.2f}% > {_PASS_FPR*100:.1f}%")
        if not pass_recall:
            failures.append(f"Recall={recall*100:.1f}% < {_PASS_RECALL*100:.0f}%")
        print(f"  VERDICT: FAIL — {' | '.join(failures)}")
        print()
        print("  NOTE: If AUC is below target, the percentile curve in Redis may have")
        print("  been built from synthetic data instead of CERT normal sessions.")
        print("  Rebuild with: docker exec app python scripts/recalibrate_c3p.py")

    print(sep)
    sys.exit(0 if overall else 1)


if __name__ == "__main__":
    main()
