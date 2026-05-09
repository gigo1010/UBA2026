"""evaluate_synthetic.py — Classification report for LSTM and C3P on synthetic data.

Generates sessions in memory from LogGenerator (no Kafka required), scores each
session with both detectors, and prints sklearn classification reports + ROC-AUC.

Run inside the app container:
    docker-compose exec app python3 scripts/evaluate_synthetic.py

Environment variables:
    EVAL_N_NORMAL      Normal sessions to generate      (default: 300)
    EVAL_N_ANOMALOUS   Anomalous sessions to generate   (default: 300)
    EVAL_RNG_SEED      Random seed for reproducibility  (default: 42)
    MLFLOW_RUN_ID      MLflow run with trained LSTM model
    ANOMALY_THRESHOLD_LSTM   LSTM decision threshold    (default: 0.80)
    ANOMALY_THRESHOLD_C3P    C3P decision threshold     (default: 0.90)
"""

from __future__ import annotations

import logging
import os
import sys
import time

import mlflow
import mlflow.artifacts
import mlflow.pytorch
import numpy as np
import torch
from sklearn.metrics import classification_report, roc_auc_score

sys.path.insert(0, "/app")

from src.ingestion.log_generator import LogGenerator
from src.models.anomaly_scorer import AnomalyScorer
from src.models.c3p_miner import C3PMiner
from src.processing.features import FeatureEngineer
from src.processing.sessionizer import UserSessionizer

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("evaluate_synthetic")

# ── Config ────────────────────────────────────────────────────────────────────
_N_NORMAL: int = int(os.getenv("EVAL_N_NORMAL", "300"))
_N_ANOMALOUS: int = int(os.getenv("EVAL_N_ANOMALOUS", "300"))
_RNG_SEED: int = int(os.getenv("EVAL_RNG_SEED", "42"))
_MLFLOW_URI: str = os.getenv("MLFLOW_TRACKING_URI_INTERNAL", "http://mlflow:5000")
_MLFLOW_RUN_ID: str = os.getenv("MLFLOW_RUN_ID", "")
_T_LSTM: float = float(os.getenv("ANOMALY_THRESHOLD_LSTM", "0.80"))
_T_C3P: float = float(os.getenv("ANOMALY_THRESHOLD_C3P", "0.90"))
_SEQ_LEN: int = int(os.getenv("LSTM_SEQUENCE_LENGTH", "50"))
_FEATURE_DIM: int = int(os.getenv("LSTM_FEATURE_DIM", "5"))
_DEVICE: str = os.getenv("TORCH_DEVICE", "cpu")


# ── Session generation ────────────────────────────────────────────────────────

def _generate_sessions(
    n_normal: int,
    n_anomalous: int,
    seed: int,
) -> tuple[list[dict], list[int]]:
    """Generate synthetic sessions in memory without Kafka.

    Uses LogGenerator's internal session builders directly, so no Kafka
    connection or NDJSON file I/O is required.

    Args:
        n_normal:    Number of normal sessions to generate.
        n_anomalous: Number of anomalous sessions to generate.
        seed:        RNG seed for reproducibility.

    Returns:
        Tuple of (sessions, labels) where sessions are UserSessionizer output
        dicts and labels are 0 (normal) or 1 (anomalous).
    """
    # Instantiate generator without Kafka — we will call internal methods only.
    # bootstrap_servers and data_raw_path are required by __init__ but unused here.
    gen = LogGenerator(
        num_users=max(n_normal + n_anomalous, 1),
        duration_seconds=1,
        anomaly_rate=0.0,
        kafka_bootstrap_servers="localhost:9092",
        data_raw_path="/app/data/raw",
        rng_seed=seed,
    )

    sessionizer = UserSessionizer()
    engineer = FeatureEngineer()

    sessions: list[dict] = []
    labels: list[int] = []

    base_ms = int(time.time() * 1000)

    print(f"  Generating {n_normal} normal sessions …", flush=True)
    for i in range(n_normal):
        events = gen._generate_normal_session(
            gen._user_ids[i % len(gen._user_ids)],
            base_ms + i * 3_600_000,
        )
        sess_list = sessionizer.create_sessions(events)
        feat_list = engineer.extract_features(sess_list)
        for s, f in zip(sess_list, feat_list):
            # Attach feature sequence and event_sequence to the session dict
            s["sequence"] = f["sequence"]
            s["seq_len"] = f["seq_len"]
            s["event_sequence"] = [e["event_type"] for e in s.get("events", [])]
            sessions.append(s)
            labels.append(0)

    print(f"  Generating {n_anomalous} anomalous sessions …", flush=True)
    for i in range(n_anomalous):
        events = gen._generate_anomalous_session(
            gen._user_ids[i % len(gen._user_ids)],
            base_ms + (n_normal + i) * 3_600_000,
        )
        sess_list = sessionizer.create_sessions(events)
        feat_list = engineer.extract_features(sess_list)
        for s, f in zip(sess_list, feat_list):
            s["sequence"] = f["sequence"]
            s["seq_len"] = f["seq_len"]
            s["event_sequence"] = [e["event_type"] for e in s.get("events", [])]
            sessions.append(s)
            labels.append(1)

    return sessions, labels


# ── LSTM scoring ──────────────────────────────────────────────────────────────

def _load_lstm() -> tuple:
    """Load LSTM model and AnomalyScorer from MLflow.

    Returns:
        Tuple of (LSTMAutoencoder, AnomalyScorer).

    Raises:
        SystemExit: If MLFLOW_RUN_ID is not set or artifacts are missing.
    """
    if not _MLFLOW_RUN_ID:
        print("ERROR: MLFLOW_RUN_ID is not set in the environment.")
        sys.exit(1)

    mlflow.set_tracking_uri(_MLFLOW_URI)
    print(f"  Loading LSTM from MLflow run {_MLFLOW_RUN_ID[:8]}… ", end="", flush=True)

    model = mlflow.pytorch.load_model(
        f"runs:/{_MLFLOW_RUN_ID}/model",
        map_location=_DEVICE,
    )
    model.eval()

    curve_dir = mlflow.artifacts.download_artifacts(
        f"runs:/{_MLFLOW_RUN_ID}/scorer"
    )
    scorer = AnomalyScorer()
    scorer.load_curve(os.path.join(curve_dir, "percentile_curve.npy"))
    print("OK", flush=True)
    return model, scorer


def _score_lstm(
    sessions: list[dict],
    model,
    scorer: AnomalyScorer,
) -> list[float]:
    """Score all sessions with the LSTM detector.

    Args:
        sessions: Sessions with 'sequence' and 'seq_len' keys.
        model:    Trained LSTMAutoencoder.
        scorer:   Fitted AnomalyScorer with percentile curve.

    Returns:
        List of lstm_score floats in [0, 1].
    """
    device = torch.device(_DEVICE)
    scores: list[float] = []

    with torch.no_grad():
        for s in sessions:
            seq = s.get("sequence") or []
            if not seq:
                scores.append(0.0)
                continue

            # Pad or truncate to [1, SEQ_LEN, FEATURE_DIM]
            tensor = torch.zeros(1, _SEQ_LEN, _FEATURE_DIM, dtype=torch.float32)
            actual = min(len(seq), _SEQ_LEN)
            tensor[0, :actual] = torch.tensor(seq[:actual], dtype=torch.float32)
            tensor = tensor.to(device)

            recon_error = float(model.reconstruction_error(tensor).item())
            scores.append(scorer.score(recon_error))

    return scores


# ── C3P scoring ───────────────────────────────────────────────────────────────

def _load_c3p() -> C3PMiner:
    """Initialise C3PMiner and load trigram cache from Redis.

    Returns:
        Fitted C3PMiner instance with in-memory cache loaded.
    """
    print("  Loading C3P from Redis … ", end="", flush=True)
    c3p = C3PMiner()
    c3p.load_to_memory()
    print("OK", flush=True)
    return c3p


def _score_c3p(sessions: list[dict], c3p: C3PMiner) -> list[float]:
    """Score all sessions with the C3P detector.

    Args:
        sessions: Sessions with 'event_sequence' key.
        c3p:      Fitted C3PMiner with loaded cache.

    Returns:
        List of c3p_score floats in [0, 1].
    """
    return [c3p.score_session(s.get("event_sequence") or []) for s in sessions]


# ── Report printing ───────────────────────────────────────────────────────────

def _print_report(
    name: str,
    scores: list[float],
    labels: list[int],
    threshold: float,
) -> None:
    """Print a formatted classification report and ROC-AUC for one detector.

    Args:
        name:      Detector name (e.g. 'LSTM' or 'C3P').
        scores:    Continuous anomaly scores in [0, 1].
        labels:    Ground-truth binary labels (0=normal, 1=anomalous).
        threshold: Decision threshold (score >= threshold → predicted anomalous).
    """
    y_true = np.array(labels)
    y_score = np.array(scores)
    y_pred = (y_score >= threshold).astype(int)

    auc = roc_auc_score(y_true, y_score) if len(np.unique(y_true)) > 1 else float("nan")

    sep = "─" * 62
    print(f"\n{'═' * 62}")
    print(f"  {name} Detector  (threshold = {threshold:.2f})")
    print(f"{'═' * 62}")
    print(f"  ROC-AUC : {auc:.4f}")
    print()
    report = classification_report(
        y_true, y_pred,
        target_names=["Normal", "Anomalous"],
        digits=4,
        zero_division=0,
    )
    for line in report.splitlines():
        print(f"  {line}")

    # Score distribution summary
    normal_scores = y_score[y_true == 0]
    anom_scores = y_score[y_true == 1]
    print(f"\n  Score distribution:")
    print(f"    Normal    — mean={normal_scores.mean():.3f}  "
          f"p50={np.median(normal_scores):.3f}  "
          f"p95={np.percentile(normal_scores, 95):.3f}")
    print(f"    Anomalous — mean={anom_scores.mean():.3f}  "
          f"p50={np.median(anom_scores):.3f}  "
          f"p95={np.percentile(anom_scores, 95):.3f}")
    print(f"  {sep}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print("\n" + "═" * 62)
    print("  UBA Synthetic Evaluation — LSTM & C3P")
    print("═" * 62)
    print(f"  Normal sessions   : {_N_NORMAL}")
    print(f"  Anomalous sessions: {_N_ANOMALOUS}")
    print(f"  RNG seed          : {_RNG_SEED}")
    print(f"  LSTM threshold    : {_T_LSTM}")
    print(f"  C3P threshold     : {_T_C3P}")
    print()

    # ── Generate data ─────────────────────────────────────────────────────────
    print("[ 1 / 3 ]  Generating sessions …")
    sessions, labels = _generate_sessions(_N_NORMAL, _N_ANOMALOUS, _RNG_SEED)
    n_total = len(sessions)
    n_anom = sum(labels)
    print(f"  Total sessions: {n_total}  "
          f"(normal={n_total - n_anom}, anomalous={n_anom})")

    # ── Load models ───────────────────────────────────────────────────────────
    print("\n[ 2 / 3 ]  Loading models …")
    model, scorer = _load_lstm()
    c3p = _load_c3p()

    # ── Score ─────────────────────────────────────────────────────────────────
    print("\n[ 3 / 3 ]  Scoring sessions …")
    t0 = time.time()
    print("  LSTM … ", end="", flush=True)
    lstm_scores = _score_lstm(sessions, model, scorer)
    print(f"done ({time.time() - t0:.1f}s)")

    t1 = time.time()
    print("  C3P  … ", end="", flush=True)
    c3p_scores = _score_c3p(sessions, c3p)
    print(f"done ({time.time() - t1:.1f}s)")

    # ── Reports ───────────────────────────────────────────────────────────────
    _print_report("LSTM", lstm_scores, labels, _T_LSTM)
    _print_report("C3P", c3p_scores, labels, _T_C3P)

    print(f"\n  Total runtime: {time.time() - t0:.1f}s")
    print("═" * 62 + "\n")


if __name__ == "__main__":
    main()
