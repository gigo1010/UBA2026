"""Generate a full sklearn classification report from cert_final_scores.csv.

Uses the Stage 4 scores already on disk — no CERT data re-processing needed.
Prints reports at three thresholds:
  - 0.65 (default ANOMALY_THRESHOLD_C3P)
  - 0.85 (Stage 4 optimal @ FPR ≤ 5%)
  - best F1 over entire sweep (no FPR constraint)

Also prints ROC-AUC, PR-AUC, and per-class statistics.

Run:
  python scripts/cert_classification_report.py
  python scripts/cert_classification_report.py --scores data/cert_final_scores.csv
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)


def _load(path: str) -> pd.DataFrame:
    print(f"Loading {path} …", flush=True)
    df = pd.read_csv(path, dtype={"c3p_score": float, "label": int})
    print(
        f"Loaded {len(df):,} sessions — "
        f"normal={int((df['label'] == 0).sum()):,}  "
        f"anomalous={int((df['label'] == 1).sum()):,}",
        flush=True,
    )
    return df


def _report_at_threshold(scores: np.ndarray, labels: np.ndarray, threshold: float, tag: str) -> None:
    preds = (scores >= threshold).astype(int)
    print(f"\n{'='*68}")
    print(f"  Classification Report @ threshold={threshold:.2f}  [{tag}]")
    print(f"{'='*68}")
    print(classification_report(
        labels, preds,
        target_names=["Normal (0)", "Anomalous (1)"],
        digits=4,
        zero_division=0,
    ))
    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    print(f"Confusion Matrix:")
    print(f"              Pred Normal  Pred Anomalous")
    print(f"  True Normal     {tn:>8,}       {fp:>8,}")
    print(f"  True Anomalous  {fn:>8,}       {tp:>8,}")
    print(f"\n  FPR = {fpr:.4f}  ({fp:,} false positives / {fp+tn:,} normal sessions)")
    print(f"  FNR = {fn/(fn+tp):.4f}  ({fn:,} false negatives / {fn+tp:,} anomalous sessions)")


def _sweep(scores: np.ndarray, labels: np.ndarray) -> dict:
    thresholds = [round(0.05 * i, 2) for i in range(2, 20)]
    best_f1 = {"threshold": 0.0, "f1": 0.0, "fpr": 1.0}
    best_fpr5 = {"threshold": 0.0, "f1": 0.0, "fpr": 1.0, "recall": 0.0}

    print(f"\n{'='*68}")
    print("  Threshold Sweep")
    print(f"{'='*68}")
    header = f"{'T':>5} {'Prec':>7} {'Recall':>7} {'F1':>7} {'FPR':>7} {'TP':>7} {'FP':>8} {'FN':>7}"
    print(header)
    print("-" * 68)

    for t in thresholds:
        preds = (scores >= t).astype(int)
        tp = int(((preds == 1) & (labels == 1)).sum())
        fp = int(((preds == 1) & (labels == 0)).sum())
        fn = int(((preds == 0) & (labels == 1)).sum())
        tn = int(((preds == 0) & (labels == 0)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        fpr  = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        marker = ""
        if f1 > best_f1["f1"]:
            best_f1 = {"threshold": t, "f1": f1, "fpr": fpr, "prec": prec, "rec": rec}
            marker = " ← best F1"
        if fpr <= 0.05 and f1 > best_fpr5["f1"]:
            best_fpr5 = {"threshold": t, "f1": f1, "fpr": fpr, "recall": rec, "prec": prec}
        print(
            f"{t:>5.2f} {prec:>7.4f} {rec:>7.4f} {f1:>7.4f} {fpr:>7.4f} "
            f"{tp:>7,} {fp:>8,} {fn:>7,}{marker}"
        )

    return {"best_f1": best_f1, "best_fpr5": best_fpr5}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--scores",
        default=os.path.join("data", "cert_final_scores.csv"),
        help="Path to cert_final_scores.csv",
    )
    args = parser.parse_args()

    df = _load(args.scores)
    scores = df["c3p_score"].to_numpy()
    labels = df["label"].to_numpy()

    n_pos = int(labels.sum())
    n_neg = int((labels == 0).sum())
    imbalance_ratio = n_neg / n_pos if n_pos > 0 else float("inf")
    print(f"\nClass imbalance: {n_neg:,} normal : {n_pos:,} anomalous ({imbalance_ratio:.0f}:1)")
    print(f"Positive rate  : {n_pos / len(labels) * 100:.3f}%")

    print(f"\n{'='*68}")
    print("  ROC-AUC & PR-AUC")
    print(f"{'='*68}")
    roc_auc = roc_auc_score(labels, scores)
    pr_auc  = average_precision_score(labels, scores)
    print(f"  ROC-AUC : {roc_auc:.4f}")
    print(f"  PR-AUC  : {pr_auc:.4f}  (note: heavily penalized by extreme imbalance)")

    # Report at three fixed thresholds
    _report_at_threshold(scores, labels, 0.65, "default ANOMALY_THRESHOLD_C3P")
    _report_at_threshold(scores, labels, 0.85, "Stage 4 optimal @ FPR ≤ 5%")

    # Full sweep + find best thresholds
    sweep_result = _sweep(scores, labels)

    best_f1 = sweep_result["best_f1"]
    best_fpr5 = sweep_result["best_fpr5"]

    if best_f1["threshold"] not in (0.65, 0.85):
        _report_at_threshold(scores, labels, best_f1["threshold"], "best F1 (no FPR constraint)")

    print(f"\n{'='*68}")
    print("  Summary")
    print(f"{'='*68}")
    print(f"  ROC-AUC                       : {roc_auc:.4f}")
    print(f"  PR-AUC                        : {pr_auc:.4f}")
    print(f"  Best F1 (any threshold)       : {best_f1['f1']:.4f}  @ T={best_f1['threshold']:.2f}  FPR={best_f1['fpr']:.4f}")
    if best_fpr5["threshold"] > 0:
        print(
            f"  Best F1 @ FPR ≤ 5%           : {best_fpr5['f1']:.4f}  @ T={best_fpr5['threshold']:.2f}  "
            f"Recall={best_fpr5['recall']:.4f}  FPR={best_fpr5['fpr']:.4f}"
        )
    else:
        print("  Best F1 @ FPR ≤ 5%           : no threshold satisfies FPR ≤ 5%")
    print()
    print("  NOTE: Low F1 is expected with 1,000:1 class imbalance.")
    print("  ROC-AUC (0.71) and Recall @ FPR≤5% (0.33) are the primary metrics here.")
    print()


if __name__ == "__main__":
    main()
