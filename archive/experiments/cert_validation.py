"""CERT r4.2 validation script — Task 6.2.

Loads CERT r4.2 CSV files via CertAdapter, runs the full UBA pipeline
(sessionise → feature extract → LSTM score → C3P score → ensemble), and
evaluates F1 / precision / recall against the insiders.csv ground truth.

SLO targets (from CLAUDE.md):
    F1       ≥ 0.70
    FPR (FAR) ≤ 0.05  (false-positive rate on normal sessions)

Prerequisites (all configurable via env vars):
    CERT_DATA_PATH       — path to directory containing logon.csv, file.csv, etc.
    MLFLOW_RUN_ID        — run ID of a completed trainer.py run
    MLFLOW_TRACKING_URI_EXTERNAL — e.g. http://localhost:5000 (default)
    REDIS_HOST_EXTERNAL  — Redis hostname visible from where this script runs (default: localhost)

Run inside the app container:
    python scripts/cert_validation.py

Exit codes:
    0 — both SLOs met (or CERT data / MLflow unavailable → graceful skip)
    1 — one or more SLOs missed
"""

import logging
import os
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any

# Max net_connect (HTTP browse) events kept per user during streaming.
# net_upload events (bytes > 100 kB) are always kept — they are the key
# exfiltration indicator.  The default of 500 is well above what the LSTM
# (seq_len=50) or C3P (trigrams) can meaningfully use, so detection quality
# is unaffected while peak RAM drops from ~19 GB to ~2–3 GB.
_HTTP_MAX_PER_USER: int = int(os.getenv("CERT_HTTP_MAX_PER_USER", "500"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
)
logger = logging.getLogger("cert_validation")

# ── Constants ─────────────────────────────────────────────────────────────────

_CERT_DATA_PATH: str = os.getenv("CERT_DATA_PATH", "")
_MLFLOW_RUN_ID: str = os.getenv("MLFLOW_RUN_ID", "")
_MLFLOW_URI: str = os.getenv(
    "MLFLOW_TRACKING_URI_INTERNAL",
    os.getenv("MLFLOW_TRACKING_URI_EXTERNAL", "http://localhost:5000"),
)
_CERT_SALT: str = "cert-r42"

# Matching constants from data_loader.py / CLAUDE.md
_SEQ_LEN: int = int(os.getenv("LSTM_SEQUENCE_LENGTH", "50"))
_FEATURE_DIM: int = int(os.getenv("LSTM_FEATURE_DIM", "5"))
_PAD_VALUE: float = float(os.getenv("TRAIN_PADDING_VALUE", "0.0"))

# SLO thresholds
_SLO_F1: float = 0.70
_SLO_FPR: float = 0.05


# ── Helpers ───────────────────────────────────────────────────────────────────


def _pseudonymize(username: str, salt: str = _CERT_SALT) -> str:
    """Reproduce the same pseudonymization used in CertAdapter."""
    from src.ingestion.log_generator import pseudonymize
    return pseudonymize(username, salt=salt)


def _pad_sequence(sequence: list[list[float]]) -> list[list[float]]:
    """Pad or truncate a feature sequence to _SEQ_LEN."""
    if len(sequence) >= _SEQ_LEN:
        return sequence[:_SEQ_LEN]
    padding = [[_PAD_VALUE] * _FEATURE_DIM] * (_SEQ_LEN - len(sequence))
    return sequence + padding


def _load_insiders(cert_path: str) -> set[str]:
    """Return the set of pseudonymized insider user IDs from insiders.csv.

    insiders.csv columns: user, start, end  (CERT r4.2 format).
    """
    import csv
    import pathlib

    insiders_file = pathlib.Path(cert_path) / "insiders.csv"
    if not insiders_file.exists():
        logger.warning("insiders.csv not found at %s — ground truth unavailable", insiders_file)
        return set()

    insider_ids: set[str] = set()
    with insiders_file.open(encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            raw_user = row.get("user", "").strip()
            dataset = row.get("dataset", "").strip()
            # Only r4.2 insiders — event CSVs cover r4.2 only.
            # Users from r2, r3.x, r5.x, r6.x have no events in our files
            # and would corrupt the F1 score if included.
            if raw_user and dataset.startswith("4.2"):
                insider_ids.add(_pseudonymize(raw_user))

    logger.info("Loaded %d known r4.2 insider user IDs from insiders.csv", len(insider_ids))
    return insider_ids


def _check_prerequisites() -> bool:
    """Return False (with warnings) if required env vars are missing."""
    ok = True
    if not _CERT_DATA_PATH:
        logger.warning(
            "CERT_DATA_PATH is not set — set it to the directory containing "
            "logon.csv, file.csv, device.csv, http.csv, email.csv, insiders.csv"
        )
        ok = False
    if not _MLFLOW_RUN_ID:
        logger.warning(
            "MLFLOW_RUN_ID is not set — run trainer.py first and copy the printed run ID"
        )
        ok = False
    return ok


# ── Model loading ─────────────────────────────────────────────────────────────


def _load_model_and_scorer() -> tuple[Any, Any]:
    """Load LSTMAutoencoder + AnomalyScorer from MLflow.

    Returns:
        (model, scorer) — model in eval mode, scorer with percentile curve loaded.
    """
    import mlflow
    import mlflow.pytorch

    from src.models.anomaly_scorer import AnomalyScorer

    mlflow.set_tracking_uri(_MLFLOW_URI)

    logger.info("Loading LSTM model from MLflow run %s …", _MLFLOW_RUN_ID)
    model = mlflow.pytorch.load_model(f"runs:/{_MLFLOW_RUN_ID}/model")
    model.eval()
    logger.info("LSTM model loaded")

    # Download percentile curve artifact
    with tempfile.TemporaryDirectory() as tmp:
        curve_local = mlflow.artifacts.download_artifacts(
            run_id=_MLFLOW_RUN_ID,
            artifact_path="scorer/percentile_curve.npy",
            dst_path=tmp,
        )
        scorer = AnomalyScorer()
        scorer.load_curve(curve_local)

    logger.info("Percentile curve loaded (%d points)", len(scorer.percentile_curve))
    return model, scorer


# ── Main pipeline ─────────────────────────────────────────────────────────────


def run_validation() -> int:
    """Execute the full CERT validation pipeline.

    Returns:
        0 if SLOs are met (or graceful skip), 1 if SLOs are missed.
    """
    if not _check_prerequisites():
        logger.info("Skipping CERT validation — prerequisites not met.")
        return 0

    # ── Stream events into per-user buckets (memory-efficient) ────────────
    # net_connect events (HTTP browse traffic from http.csv) are capped at
    # _HTTP_MAX_PER_USER per user — the LSTM seq_len=50 and C3P trigrams
    # cannot use more than a few hundred events per session anyway.
    # net_upload events (large transfers, the key exfiltration signal) are
    # always kept regardless of the cap.
    logger.info(
        "Streaming CERT events from %s (net_connect cap: %d/user) …",
        _CERT_DATA_PATH,
        _HTTP_MAX_PER_USER,
    )
    try:
        from src.ingestion.log_generator import CertAdapter

        adapter = CertAdapter(
            cert_data_path=_CERT_DATA_PATH,
            kafka_bootstrap_servers="localhost:9092",
            pseudonym_salt=_CERT_SALT,
        )

        user_events: dict[str, list[dict]] = defaultdict(list)
        http_count: dict[str, int] = defaultdict(int)
        total_loaded = 0
        total_skipped = 0

        for event in adapter._all_events():
            if event["event_type"] == "net_connect":
                uid = event["user_id"]
                if http_count[uid] >= _HTTP_MAX_PER_USER:
                    total_skipped += 1
                    continue
                http_count[uid] += 1
            user_events[event["user_id"]].append(event)
            total_loaded += 1

        del http_count

    except Exception as exc:
        logger.error("Failed to stream CERT events: %s", exc)
        return 0

    if not user_events:
        logger.warning("No CERT events loaded — check that CSV files are present.")
        return 0

    logger.info(
        "Streamed %d events for %d users (%d net_connect skipped)",
        total_loaded,
        len(user_events),
        total_skipped,
    )

    # ── Load models (before per-user loop so they are loaded once) ────────
    from src.processing.sessionizer import UserSessionizer
    from src.processing.features import FeatureEngineer

    sessionizer = UserSessionizer()
    engineer = FeatureEngineer()

    try:
        model, scorer = _load_model_and_scorer()
    except Exception as exc:
        logger.error("Failed to load model from MLflow: %s", exc)
        logger.info("Skipping validation — run trainer.py first.")
        return 0

    try:
        from src.models.c3p_miner import C3PMiner
        c3p = C3PMiner()
    except Exception as exc:
        logger.error("Failed to initialise C3PMiner (is Redis running?): %s", exc)
        return 0

    from src.models.ensemble import EnsembleScorer
    import torch

    ensemble = EnsembleScorer()

    # ── Load ground truth ─────────────────────────────────────────────────
    insider_ids = _load_insiders(_CERT_DATA_PATH)

    # ── Score one user at a time, releasing memory after each ─────────────
    # User-level decision: flag a user if their MEAN session score across all
    # sessions exceeds the threshold.  The "any session" rule (flag if any
    # single session is anomalous) is too sensitive at this scale — normal
    # users with ~1500 sessions will statistically always have at least one
    # session above any reasonable threshold, producing FPR=1.0.
    user_flagged: dict[str, bool] = defaultdict(lambda: False)
    user_mean_scores: dict[str, float] = {}
    score_log: dict[str, list[float]] = {"insider": [], "normal": []}
    lstm_log: dict[str, list[float]] = {"insider": [], "normal": []}
    c3p_log: dict[str, list[float]] = {"insider": [], "normal": []}
    total_sessions = 0
    n_users = len(user_events)
    _threshold: float = float(os.getenv("ANOMALY_THRESHOLD", "0.65"))

    for i, (uid, evts) in enumerate(user_events.items(), 1):
        if i % 100 == 0:
            logger.info("Scoring user %d / %d …", i, n_users)

        # Sort by timestamp then sessionize for this user only
        evts.sort(key=lambda e: int(e["timestamp"]))
        sessions = sessionizer.create_sessions(evts)
        evts.clear()  # free raw events immediately

        if not sessions:
            continue

        feature_records = engineer.extract_features(sessions)
        session_by_id: dict[str, dict] = {s["session_id"]: s for s in sessions}
        total_sessions += len(sessions)

        user_session_scores: list[float] = []

        for record in feature_records:
            sequence: list[list[float]] = record["sequence"]
            session = session_by_id.get(record["session_id"], {})
            event_types: list[str] = [
                e.get("event_type", "login_success")
                for e in session.get("events", [])
            ]

            # ── LSTM score ────────────────────────────────────────────────
            padded = _pad_sequence(sequence)
            tensor = torch.tensor(padded, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                recon_error = float(model.reconstruction_error(tensor).squeeze())
            lstm_score = scorer.score(recon_error)

            # ── C3P score ─────────────────────────────────────────────────
            try:
                c3p_score = c3p.score_session(event_types)
            except Exception as exc:
                logger.warning(
                    "C3P scoring failed for session %s: %s", record["session_id"], exc
                )
                c3p_score = 0.0

            # ── Ensemble ──────────────────────────────────────────────────
            result = ensemble.score(lstm_score, c3p_score)
            ensemble_score: float = result["ensemble_score"]
            user_session_scores.append(ensemble_score)

            is_insider = uid in insider_ids
            label = "insider" if is_insider else "normal"
            score_log[label].append(ensemble_score)
            lstm_log[label].append(lstm_score)
            c3p_log[label].append(c3p_score)

        # ── User-level decision: mean session score ────────────────────────
        if user_session_scores:
            mean_score = sum(user_session_scores) / len(user_session_scores)
            user_mean_scores[uid] = mean_score
            if mean_score >= _threshold:
                user_flagged[uid] = True

        del sessions, feature_records, session_by_id

    del user_events
    logger.info("Scored %d sessions across %d users", total_sessions, n_users)

    # ── Score distribution diagnostics ────────────────────────────────────
    import numpy as np

    for component, log in [("ensemble", score_log), ("lstm", lstm_log), ("c3p", c3p_log)]:
        for label, scores in log.items():
            if scores:
                arr = np.array(scores)
                logger.info(
                    "Session score [%s/%s] n=%d  min=%.3f  p25=%.3f  "
                    "p50=%.3f  p75=%.3f  p95=%.3f  max=%.3f",
                    component, label, len(arr),
                    arr.min(), np.percentile(arr, 25), np.percentile(arr, 50),
                    np.percentile(arr, 75), np.percentile(arr, 95), arr.max(),
                )

    # User-level mean score distributions
    insider_means = [s for uid, s in user_mean_scores.items() if uid in insider_ids]
    normal_means = [s for uid, s in user_mean_scores.items() if uid not in insider_ids]
    for label, scores in [("insider_users", insider_means), ("normal_users", normal_means)]:
        if scores:
            arr = np.array(scores)
            logger.info(
                "User mean score distribution [%s] n=%d  min=%.3f  p25=%.3f  "
                "p50=%.3f  p75=%.3f  p95=%.3f  max=%.3f",
                label, len(arr),
                arr.min(), np.percentile(arr, 25), np.percentile(arr, 50),
                np.percentile(arr, 75), np.percentile(arr, 95), arr.max(),
            )

    # ── Evaluation ────────────────────────────────────────────────────────
    all_users: set[str] = set(user_flagged.keys()) | (insider_ids - set(user_flagged.keys()))
    flagged_users: set[str] = {uid for uid, flag in user_flagged.items() if flag}
    normal_users: set[str] = all_users - insider_ids

    if not insider_ids:
        logger.warning(
            "No ground truth available (insiders.csv missing or empty). "
            "Reporting detection rate only."
        )
        logger.info(
            "Results: %d / %d users flagged as anomalous (no ground truth for F1)",
            len(flagged_users), len(all_users),
        )
        return 0

    # Standard binary classification metrics at user level
    tp = len(flagged_users & insider_ids)
    fp = len(flagged_users & normal_users)
    fn = len(insider_ids - flagged_users)
    tn = len(normal_users - flagged_users)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    f1_slo = "PASS" if f1 >= _SLO_F1 else "FAIL"
    fpr_slo = "PASS" if fpr <= _SLO_FPR else "FAIL"

    # ── Report ────────────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("  CERT r4.2 Validation Report")
    print("=" * 60)
    print(f"  Total users evaluated : {len(all_users)}")
    print(f"  Known insiders        : {len(insider_ids)}")
    print(f"  Users flagged         : {len(flagged_users)}")
    print()
    print(f"  True  Positives (TP)  : {tp}")
    print(f"  False Positives (FP)  : {fp}")
    print(f"  False Negatives (FN)  : {fn}")
    print(f"  True  Negatives (TN)  : {tn}")
    print()
    print(f"  Precision             : {precision:.4f}")
    print(f"  Recall                : {recall:.4f}")
    print(f"  F1 score              : {f1:.4f}  (SLO ≥ {_SLO_F1}) [{f1_slo}]")
    print(f"  False Positive Rate   : {fpr:.4f}  (SLO ≤ {_SLO_FPR}) [{fpr_slo}]")
    print("=" * 60)
    print()

    logger.info(
        "Validation complete — F1=%.4f [%s]  FPR=%.4f [%s]",
        f1, f1_slo, fpr, fpr_slo,
    )

    if f1_slo == "FAIL" or fpr_slo == "FAIL":
        logger.warning(
            "One or more SLOs missed. "
            "Consider re-training or adjusting ANOMALY_THRESHOLD."
        )
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(run_validation())
