"""Validate the trained LSTM-Autoencoder against the CERT r4.2 dataset.

CERT r4.2 is a well-known insider-threat benchmark. This script:
  a. Reads CERT CSV files offline (no Kafka) via CertAdapter._all_events().
  b. Sessionizes events with UserSessionizer.
  c. Extracts features with FeatureEngineer.
  d. Loads the trained model + percentile curve from MLflow.
  e. Runs inference and computes per-session anomaly scores.
  f. Builds ground-truth labels from a malicious-users file.
  g. Computes and logs F1, FPR, ROC-AUC to MLflow.

Ground-truth file format (one CERT employee ID per line, plain text):
    ACM2278
    BDR0938
    ...

Sessions are labelled anomalous (1) when the session's pseudonymized user_id
matches a pseudonymized malicious user AND the session falls within an optional
date window.  All other sessions are labelled normal (0).

Required environment variables:
    MLFLOW_RUN_ID           — run ID of the trained model to evaluate
    CERT_DATA_PATH          — path to CERT CSV directory (default: /app/data/raw/cert)
    CERT_ANSWERS_FILE       — path to malicious-users file (default: /app/data/raw/cert/answers/insiders.txt)

Optional:
    MLFLOW_TRACKING_URI_INTERNAL  — MLflow server (default: http://mlflow:5000)
    DATA_PATH                     — data root (default: /app/data)
    TORCH_DEVICE                  — cpu or cuda (default: cpu)

Run inside Docker:
    docker-compose exec -e MLFLOW_RUN_ID=<run_id> app python scripts/validate_cert.py
"""

import csv
import json
import logging
import os
import pathlib
import sys
from collections import defaultdict
from datetime import datetime, timezone
from typing import Optional

import mlflow
import mlflow.pytorch
import numpy as np
import torch

from src.ingestion.log_generator import CertAdapter, pseudonymize
from src.models.anomaly_scorer import AnomalyScorer
from src.models.data_loader import _pad_or_truncate
from src.models.lstm_autoencoder import LSTMAutoencoder
from src.processing.features import FeatureEngineer
from src.processing.sessionizer import UserSessionizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("validate_cert")

# ── Configuration ──────────────────────────────────────────────────────────────

_RUN_ID: Optional[str] = os.getenv("MLFLOW_RUN_ID")
_TRACKING_URI: str = os.getenv(
    "MLFLOW_TRACKING_URI_INTERNAL",
    os.getenv("MLFLOW_TRACKING_URI_EXTERNAL", "http://localhost:5000"),
)
_CERT_PATH = pathlib.Path(os.getenv("CERT_DATA_PATH", "/app/data/raw/cert"))
_ANSWERS_FILE = pathlib.Path(
    os.getenv("CERT_ANSWERS_FILE", "/app/data/raw/cert/answers/insiders.txt")
)
_DATA_PATH = pathlib.Path(os.getenv("DATA_PATH", "/app/data"))
_DEVICE: str = os.getenv("TORCH_DEVICE", "cpu")
_PSEUDONYM_SALT: str = "cert-r42"

_SEQ_LEN: int = int(os.getenv("LSTM_SEQUENCE_LENGTH", "50"))
_FEATURE_DIM: int = int(os.getenv("LSTM_FEATURE_DIM", "5"))
_THRESHOLD_JSON = _DATA_PATH / "threshold.json"


# ── Ground truth loading ───────────────────────────────────────────────────────

# Maps pseudonymized user_id → list of (start_ms, end_ms) activity windows.
MaliciousWindows = dict[str, list[tuple[int, int]]]

_CERT_DATE_FORMATS: list[str] = [
    "%m/%d/%Y %H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%m/%d/%Y",
    "%Y-%m-%d",
]


def _parse_cert_dt(dt_str: str) -> int:
    """Parse a CERT date string to epoch milliseconds.

    Args:
        dt_str: Date string from insiders.csv.

    Returns:
        Unix epoch milliseconds.

    Raises:
        ValueError: If no known format matches.
    """
    dt_str = dt_str.strip()
    for fmt in _CERT_DATE_FORMATS:
        try:
            dt = datetime.strptime(dt_str, fmt).replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000)
        except ValueError:
            continue
    raise ValueError(f"Cannot parse CERT date: {dt_str!r}")


def load_malicious_windows(answers_file: pathlib.Path) -> MaliciousWindows:
    """Load insiders.csv and return per-user malicious activity windows.

    Supports the CERT r4.2 answers format:
        dataset,scenario,details,user,start,end

    Also accepts plain text (one employee ID per line) when no date columns
    are present — in that case the window covers all time (0, MAX_INT).

    Args:
        answers_file: Path to insiders.csv or plain-text insider IDs.

    Returns:
        Dict mapping pseudonymized user_id → list of (start_ms, end_ms) tuples.

    Raises:
        FileNotFoundError: If the answers file does not exist.
    """
    if not answers_file.exists():
        raise FileNotFoundError(
            f"Answers file not found: {answers_file}\n"
            "Expected the CERT r4.2 insiders.csv at that path.\n"
            "Set CERT_ANSWERS_FILE env var to override the location."
        )

    windows: MaliciousWindows = defaultdict(list)

    with answers_file.open(newline="", encoding="utf-8") as fh:
        sample = fh.read(512)
        fh.seek(0)

        if "," in sample or "\t" in sample:
            dialect = "excel-tab" if "\t" in sample else "excel"
            reader = csv.DictReader(fh, dialect=dialect)
            for row in reader:
                raw_uid = (
                    row.get("user") or row.get("employee")
                    or row.get("user_id") or row.get("name") or ""
                ).strip()
                if not raw_uid:
                    continue

                pseudo = pseudonymize(raw_uid, salt=_PSEUDONYM_SALT)

                start_str = (row.get("start") or "").strip()
                end_str   = (row.get("end")   or "").strip()

                if start_str and end_str:
                    try:
                        start_ms = _parse_cert_dt(start_str)
                        end_ms   = _parse_cert_dt(end_str)
                        windows[pseudo].append((start_ms, end_ms))
                        logger.info(
                            "Malicious window: %s (%s) → %s to %s",
                            raw_uid, pseudo, start_str, end_str,
                        )
                    except ValueError as exc:
                        logger.warning("Could not parse dates for %s: %s", raw_uid, exc)
                        windows[pseudo].append((0, 2**53))
                else:
                    # No date columns — treat entire timeline as malicious
                    windows[pseudo].append((0, 2**53))
        else:
            # Plain text — one employee ID per line, all time
            for line in fh:
                raw_uid = line.strip()
                if raw_uid and not raw_uid.startswith("#"):
                    pseudo = pseudonymize(raw_uid, salt=_PSEUDONYM_SALT)
                    windows[pseudo].append((0, 2**53))

    if not windows:
        raise ValueError(f"No malicious users found in {answers_file}")

    logger.info(
        "Loaded %d malicious user entries (%d unique users) from %s",
        sum(len(v) for v in windows.values()), len(windows), answers_file,
    )
    return dict(windows)


def load_malicious_event_ids(answers_dir: pathlib.Path) -> frozenset[str]:
    """Load exact malicious event IDs from per-insider scenario CSVs.

    Reads all CSV files under answers_dir/r4.2-*/ directories.
    Each file has rows:  event_type, event_id, date, user, pc, ...
    The event_id (column 1) matches the 'id' field in the main CERT CSVs.

    Args:
        answers_dir: Path to the CERT answers/ directory.

    Returns:
        Frozenset of event ID strings (e.g. '{K3V4-Y4OK65SI-1583GEOQ}').
    """
    event_ids: set[str] = set()
    for scenario_dir in sorted(answers_dir.glob("r4.2-*")):
        if not scenario_dir.is_dir():
            continue
        for csv_file in scenario_dir.glob("*.csv"):
            with csv_file.open(newline="", encoding="utf-8") as fh:
                for row in csv.reader(fh):
                    if len(row) >= 2:
                        eid = row[1].strip()
                        if eid:
                            event_ids.add(eid)
    logger.info(
        "Loaded %d malicious event IDs from scenario CSVs in %s",
        len(event_ids), answers_dir,
    )
    return frozenset(event_ids)


# ── Event loading ─────────────────────────────────────────────────────────────

_MAX_NORMAL_USERS: int = int(os.getenv("CERT_MAX_NORMAL_USERS", "200"))
_CERT_TS_FMT: str = "%m/%d/%Y %H:%M:%S"


def _cert_ts(date_str: str, time_str: str = "") -> int:
    """Parse CERT date+time into epoch milliseconds."""
    time_part = time_str.strip()
    combined = date_str.strip() if not time_part else f"{date_str.strip()} {time_part}"
    try:
        dt = datetime.strptime(combined, _CERT_TS_FMT).replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    except ValueError:
        return 0


def discover_cert_raw_users(cert_path: pathlib.Path) -> set[str]:
    """Scan logon.csv to collect all raw CERT employee IDs.

    Uses raw IDs (not pseudonymized) so we can filter before the
    expensive sha256 pseudonymize call.

    Args:
        cert_path: Path to CERT CSV directory.

    Returns:
        Set of raw employee ID strings.
    """
    logon = cert_path / "logon.csv"
    if not logon.exists():
        logger.warning("logon.csv not found at %s", logon)
        return set()
    users: set[str] = set()
    with logon.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            raw = (row.get("user") or "").strip()
            if raw:
                users.add(raw)
    logger.info("Discovered %d unique raw user IDs from logon.csv", len(users))
    return users


def sample_normal_raw_users(
    all_raw: set[str],
    malicious_raw: set[str],
    n: int,
    seed: int = 99,
) -> set[str]:
    """Randomly sample N normal (non-malicious) raw user IDs.

    Args:
        all_raw: All raw employee IDs.
        malicious_raw: Raw IDs of malicious users to exclude.
        n: Sample size.
        seed: RNG seed.

    Returns:
        Set of sampled raw employee IDs.
    """
    import random
    normal = sorted(all_raw - malicious_raw)
    rng = random.Random(seed)
    sampled = set(rng.sample(normal, min(n, len(normal))))
    logger.info(
        "Sampled %d normal users from %d available", len(sampled), len(normal)
    )
    return sampled


def _read_file_direct(
    path: pathlib.Path,
    allowed_raw: set[str],
    row_to_event,
    label: str,
) -> list[dict]:
    """Generic fast filtered CSV reader using raw user IDs.

    Uses csv.reader (not DictReader) and checks the raw 'user' column by
    index BEFORE building any dict — skips sha256 and dict allocation for
    the ~98% of rows that belong to users we don't need.

    Args:
        path: CSV file path.
        allowed_raw: Set of raw employee IDs to keep.
        row_to_event: Callable(row dict) → event dict or None.
        label: File name label for log messages.

    Returns:
        List of event dicts for matching users.
    """
    if not path.exists():
        logger.warning("%s not found — skipping", path)
        return []

    events: list[dict] = []
    seen = kept = 0

    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        try:
            headers = [h.strip() for h in next(reader)]
        except StopIteration:
            return []

        try:
            user_idx = headers.index("user")
        except ValueError:
            logger.warning("%s has no 'user' column — skipping", label)
            return []

        for raw_row in reader:
            seen += 1
            if seen % 100_000 == 0:
                print(f"  {label}: {seen:,} rows scanned, {kept} kept …", flush=True)

            if len(raw_row) <= user_idx:
                continue
            if raw_row[user_idx].strip() not in allowed_raw:
                continue

            # Build dict only for matching rows
            row = dict(zip(headers, raw_row))
            try:
                event = row_to_event(row)
                if event:
                    events.append(event)
                    kept += 1
            except Exception as exc:
                logger.debug("Skipping malformed %s row: %s", label, exc)

    print(f"  {label}: done — {seen:,} rows scanned, {kept} events kept.", flush=True)
    return events


def load_cert_events_direct(
    cert_path: pathlib.Path,
    allowed_raw: set[str],
) -> list[dict]:
    """Read CERT CSV files with early raw-ID filtering.

    Filters rows by raw 'user' column before pseudonymizing, making it
    ~50× faster than the CertAdapter approach for large datasets.

    Args:
        cert_path: Path to CERT CSV directory.
        allowed_raw: Set of raw CERT employee IDs to keep.

    Returns:
        List of event dicts ready for sessionization.
    """
    _activity_map = {"open": "file_read", "write": "file_write",
                     "delete": "file_delete", "copy": "file_read"}

    def logon_row(row: dict) -> dict:
        ts = _cert_ts(row["date"], row.get("time", ""))
        return {
            "timestamp": ts,
            "user_id": pseudonymize(row["user"].strip(), salt=_PSEUDONYM_SALT),
            "event_type": "login_success" if row.get("activity", "").lower() == "logon" else "login_fail",
            "resource": row.get("pc", "unknown"),
            "source_ip": "unknown",
            "metadata": {"pc": row.get("pc", "unknown"), "cert_id": row.get("id", "")},
        }

    def file_row(row: dict) -> dict:
        ts = _cert_ts(row["date"], row.get("time", ""))
        filename = row.get("filename", "unknown")
        return {
            "timestamp": ts,
            "user_id": pseudonymize(row["user"].strip(), salt=_PSEUDONYM_SALT),
            "event_type": _activity_map.get(row.get("activity", "open").lower(), "file_read"),
            "resource": filename,
            "source_ip": "unknown",
            "metadata": {"bytes": 0, "file_type": pathlib.Path(filename).suffix,
                         "cert_id": row.get("id", "")},
        }

    def device_row(row: dict) -> dict:
        ts = _cert_ts(row["date"], row.get("time", ""))
        return {
            "timestamp": ts,
            "user_id": pseudonymize(row["user"].strip(), salt=_PSEUDONYM_SALT),
            "event_type": "file_write",
            "resource": "USB_DEVICE",
            "source_ip": "unknown",
            "metadata": {"bytes": 0, "file_type": "", "cert_id": row.get("id", "")},
        }

    def http_row(row: dict) -> dict:
        ts = _cert_ts(row["date"], row.get("time", ""))
        bytes_val = int(row.get("bytes", 0) or 0)
        return {
            "timestamp": ts,
            "user_id": pseudonymize(row["user"].strip(), salt=_PSEUDONYM_SALT),
            "event_type": "net_upload" if bytes_val > 100_000 else "net_connect",
            "resource": row.get("url", "unknown"),
            "source_ip": "unknown",
            "metadata": {"bytes": bytes_val, "protocol": "HTTP", "port": 80,
                         "cert_id": row.get("id", "")},
        }

    def email_row(row: dict) -> dict:
        ts = _cert_ts(row["date"], row.get("time", ""))
        return {
            "timestamp": ts,
            "user_id": pseudonymize(row["user"].strip(), salt=_PSEUDONYM_SALT),
            "event_type": "net_upload",
            "resource": row.get("to", "unknown"),
            "source_ip": "unknown",
            "metadata": {"bytes": int(row.get("size", 0) or 0), "protocol": "SMTP",
                         "port": 25, "cert_id": row.get("id", "")},
        }

    all_events: list[dict] = []
    all_events += _read_file_direct(cert_path / "logon.csv",  allowed_raw, logon_row,  "logon.csv")
    all_events += _read_file_direct(cert_path / "file.csv",   allowed_raw, file_row,   "file.csv")
    all_events += _read_file_direct(cert_path / "device.csv", allowed_raw, device_row, "device.csv")
    all_events += _read_file_direct(cert_path / "email.csv",  allowed_raw, email_row,  "email.csv")

    # http.csv is often 100MB–1GB+ — include only when explicitly requested
    if os.getenv("CERT_INCLUDE_HTTP", "").lower() in ("1", "true", "yes"):
        all_events += _read_file_direct(cert_path / "http.csv", allowed_raw, http_row, "http.csv")
    else:
        logger.info("http.csv skipped (set CERT_INCLUDE_HTTP=1 to include)")

    logger.info("Total events loaded: %d", len(all_events))
    return all_events


# ── Sessionization and featurization ─────────────────────────────────────────

def build_sessions(events: list[dict]) -> list[dict]:
    """Sessionize CERT events using UserSessionizer.

    Args:
        events: Raw event dicts from CertAdapter.

    Returns:
        List of sessionized session dicts.
    """
    logger.info("Sessionizing %d events …", len(events))
    sessionizer = UserSessionizer()
    sessions = sessionizer.create_sessions(events)
    logger.info("Produced %d sessions", len(sessions))
    return sessions


def _is_malicious_session(
    session: dict,
    windows: MaliciousWindows,
    malicious_event_ids: frozenset[str] | None = None,
) -> bool:
    """Return True if the session is a known malicious insider session.

    Two modes:
      - Window mode (default, malicious_event_ids=None):
          Session is anomalous if the user is a known insider AND session_start
          falls within their malicious activity window.
      - Strict mode (malicious_event_ids is provided):
          Session is anomalous if it contains at least one event whose cert_id
          appears in the set of exact scenario event IDs.  This is more precise
          because insiders do normal work too — only the specific malicious events
          should label a session as anomalous.

    Args:
        session: Sessionized session dict.
        windows: Malicious user windows from load_malicious_windows().
        malicious_event_ids: Frozenset of exact event IDs from scenario CSVs,
            or None to use window-based labeling.

    Returns:
        True if the session should be labelled anomalous.
    """
    if malicious_event_ids is not None:
        # Strict mode: check for exact malicious event IDs in session events
        for event in session.get("events", []):
            cert_id = (event.get("metadata") or {}).get("cert_id", "")
            if cert_id and cert_id in malicious_event_ids:
                return True
        return False

    # Window mode: user + time window check
    user_windows = windows.get(session.get("user_id", ""))
    if not user_windows:
        return False
    session_start: int = int(session.get("session_start", 0))
    return any(start_ms <= session_start <= end_ms for start_ms, end_ms in user_windows)


def featurize_sessions(
    sessions: list[dict],
    windows: MaliciousWindows,
    malicious_event_ids: frozenset[str] | None = None,
) -> tuple[list[torch.Tensor], list[int]]:
    """Extract feature tensors and ground-truth labels from sessions.

    A session is labelled anomalous (1) based on the labeling mode:
      - Window mode (default): user is a known insider AND session_start is
        within that user's malicious activity window.
      - Strict mode (malicious_event_ids provided): session contains at least
        one event whose cert_id is in the scenario event ID set.

    Args:
        sessions: Sessionized session dicts.
        windows: Malicious user windows from load_malicious_windows().
        malicious_event_ids: Frozenset of exact scenario event IDs for strict
            labeling, or None to use window-based labeling.

    Returns:
        Tuple of (tensors, labels).
    """
    engineer = FeatureEngineer()
    tensors: list[torch.Tensor] = []
    labels: list[int] = []
    skipped = 0

    feature_records = engineer.extract_features(sessions)

    session_label_map: dict[str, int] = {
        s["session_id"]: (
            1 if _is_malicious_session(s, windows, malicious_event_ids) else 0
        )
        for s in sessions
    }

    for record in feature_records:
        sequence = record.get("sequence") or []
        if not sequence:
            skipped += 1
            continue
        tensor = _pad_or_truncate(sequence, _SEQ_LEN, _FEATURE_DIM, 0.0)
        tensors.append(tensor)
        labels.append(session_label_map.get(record["session_id"], 0))

    if skipped:
        logger.warning("Skipped %d sessions with empty feature sequences", skipped)

    n_anomalous = sum(labels)
    logger.info(
        "Featurized %d sessions — normal=%d  anomalous=%d",
        len(tensors), len(tensors) - n_anomalous, n_anomalous,
    )
    return tensors, labels


# ── Model loading ──────────────────────────────────────────────────────────────

def load_model_and_scorer(run_id: str) -> tuple[LSTMAutoencoder, AnomalyScorer]:
    """Load model and percentile curve from MLflow.

    Args:
        run_id: MLflow run ID.

    Returns:
        Tuple of (model, scorer).
    """
    model: LSTMAutoencoder = mlflow.pytorch.load_model(f"runs:/{run_id}/model")
    model.eval()
    model.to(torch.device(_DEVICE))

    scorer = AnomalyScorer()
    client = mlflow.tracking.MlflowClient()
    tmp_dir = _DATA_PATH / ".cert_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    curve_local = client.download_artifacts(run_id, "scorer/percentile_curve.npy", str(tmp_dir))
    scorer.load_curve(curve_local)

    logger.info("Model and scorer loaded from run %s", run_id)
    return model, scorer


# ── Inference ─────────────────────────────────────────────────────────────────

def run_inference(
    model: LSTMAutoencoder,
    tensors: list[torch.Tensor],
    batch_size: int = 64,
) -> np.ndarray:
    """Compute per-session reconstruction errors.

    Args:
        model: Trained LSTMAutoencoder.
        tensors: List of [seq_len, feature_dim] tensors.
        batch_size: Inference batch size.

    Returns:
        1-D numpy array of MSE reconstruction errors.
    """
    device = torch.device(_DEVICE)
    errors: list[float] = []

    with torch.no_grad():
        for i in range(0, len(tensors), batch_size):
            batch = torch.stack(tensors[i : i + batch_size]).to(device)
            per_sample = model.reconstruction_error(batch)
            errors.extend(per_sample.cpu().numpy().tolist())

    return np.array(errors, dtype=np.float32)


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(
    labels: list[int],
    raw_errors: np.ndarray,
    scorer: AnomalyScorer,
    threshold: float,
) -> tuple[dict, np.ndarray]:
    """Compute evaluation metrics.

    Args:
        labels: Ground-truth binary labels.
        raw_errors: Per-session MSE values.
        scorer: Fitted AnomalyScorer.
        threshold: Normalized classification threshold.

    Returns:
        Tuple of (metrics dict, normalized scores array).
    """
    y_true = np.array(labels, dtype=int)
    lstm_scores = scorer.score_batch(raw_errors)
    y_pred = (lstm_scores >= threshold).astype(int)

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    total = len(y_true)
    n_pos = int(y_true.sum())
    n_neg = total - n_pos

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    fpr       = fp / n_neg if n_neg > 0 else 0.0
    fnr       = fn / n_pos if n_pos > 0 else 0.0
    accuracy  = (tp + tn) / total if total > 0 else 0.0

    try:
        from sklearn.metrics import roc_auc_score
        roc_auc = float(roc_auc_score(y_true, lstm_scores))
    except Exception as exc:
        logger.warning("ROC-AUC computation failed: %s", exc)
        roc_auc = float("nan")

    metrics = {
        "cert_threshold": threshold,
        "cert_total": total,
        "cert_n_normal": n_neg,
        "cert_n_anomalous": n_pos,
        "cert_tp": tp, "cert_tn": tn, "cert_fp": fp, "cert_fn": fn,
        "cert_precision": precision,
        "cert_recall": recall,
        "cert_f1": f1,
        "cert_accuracy": accuracy,
        "cert_fpr": fpr,
        "cert_fnr": fnr,
        "cert_roc_auc": roc_auc,
        "cert_mean_error_normal":   float(raw_errors[y_true == 0].mean()) if n_neg > 0 else 0.0,
        "cert_mean_error_anomalous": float(raw_errors[y_true == 1].mean()) if n_pos > 0 else 0.0,
    }
    return metrics, lstm_scores


def print_results(metrics: dict) -> None:
    """Print a formatted results summary."""
    print("=" * 60, flush=True)
    print("CERT r4.2 VALIDATION RESULTS", flush=True)
    print("=" * 60, flush=True)
    print(f"Sessions : {metrics['cert_total']}  "
          f"(normal={metrics['cert_n_normal']}  "
          f"anomalous={metrics['cert_n_anomalous']})", flush=True)
    print(f"Threshold: {metrics['cert_threshold']:.4f}", flush=True)
    print(f"TP={metrics['cert_tp']}  TN={metrics['cert_tn']}  "
          f"FP={metrics['cert_fp']}  FN={metrics['cert_fn']}", flush=True)
    print(f"Precision: {metrics['cert_precision']:.4f}", flush=True)
    print(f"Recall   : {metrics['cert_recall']:.4f}", flush=True)
    print(f"F1       : {metrics['cert_f1']:.4f}  (target ≥ 0.70)", flush=True)
    print(f"FPR      : {metrics['cert_fpr']:.4f}  (target ≤ 0.05)", flush=True)
    print(f"FNR      : {metrics['cert_fnr']:.4f}", flush=True)
    print(f"ROC-AUC  : {metrics['cert_roc_auc']:.4f}", flush=True)
    print(f"Mean recon error — normal   : {metrics['cert_mean_error_normal']:.6f}", flush=True)
    print(f"Mean recon error — anomalous: {metrics['cert_mean_error_anomalous']:.6f}", flush=True)
    f1_ok  = metrics["cert_f1"]  >= 0.70
    fpr_ok = metrics["cert_fpr"] <= 0.05
    print("-" * 40, flush=True)
    print(f"SLO F1  ≥ 0.70 : {'PASS' if f1_ok  else 'FAIL'} ({metrics['cert_f1']:.4f})", flush=True)
    print(f"SLO FPR ≤ 0.05 : {'PASS' if fpr_ok else 'FAIL'} ({metrics['cert_fpr']:.4f})", flush=True)
    print("=" * 60, flush=True)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    """Run CERT r4.2 validation pipeline."""
    print("=== validate_cert.py started ===", flush=True)

    if not _RUN_ID:
        logger.error("MLFLOW_RUN_ID is not set.")
        return 1

    mlflow.set_tracking_uri(_TRACKING_URI)

    # Step a — Load ground truth
    print("Step a: loading malicious user activity windows …", flush=True)
    _strict_labels: bool = os.getenv("CERT_STRICT_LABELS", "").lower() in ("1", "true", "yes")
    try:
        malicious_windows = load_malicious_windows(_ANSWERS_FILE)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1
    print(f"Step a: {len(malicious_windows)} malicious users loaded.", flush=True)

    malicious_event_ids: frozenset[str] | None = None
    if _strict_labels:
        answers_dir = _ANSWERS_FILE.parent
        malicious_event_ids = load_malicious_event_ids(answers_dir)
        print(
            f"Step a: strict labeling ON — {len(malicious_event_ids)} "
            "malicious event IDs loaded from scenario CSVs.",
            flush=True,
        )
    else:
        print("Step a: window labeling mode (set CERT_STRICT_LABELS=1 for strict).", flush=True)

    # Step b — Discover all raw user IDs and build allowed set
    print("Step b: discovering CERT users …", flush=True)
    all_raw_users = discover_cert_raw_users(_CERT_PATH)
    # Reconstruct raw malicious IDs by reading insiders.csv again
    malicious_raw: set[str] = set()
    with _ANSWERS_FILE.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            uid = (row.get("user") or row.get("employee") or "").strip()
            if uid:
                malicious_raw.add(uid)
    normal_raw = sample_normal_raw_users(all_raw_users, malicious_raw, _MAX_NORMAL_USERS)
    allowed_raw = malicious_raw | normal_raw
    print(
        f"Step b: {len(malicious_raw)} malicious + {len(normal_raw)} "
        f"normal users = {len(allowed_raw)} raw IDs.", flush=True
    )

    # Step b2 — Load events with early raw-ID filtering
    print("Step b2: loading CERT events (fast filtered) …", flush=True)
    events = load_cert_events_direct(_CERT_PATH, allowed_raw)
    if not events:
        logger.error("No events loaded — check CERT_DATA_PATH.")
        return 1
    print(f"Step b2: {len(events)} events loaded.", flush=True)

    # Step c — Sessionize
    print("Step c: sessionizing …", flush=True)
    sessions = build_sessions(events)
    print(f"Step c: {len(sessions)} sessions.", flush=True)

    # Step d — Featurize + label
    print("Step d: featurizing and labelling …", flush=True)
    tensors, labels = featurize_sessions(sessions, malicious_windows, malicious_event_ids)
    if not tensors:
        logger.error("No usable sessions after featurization.")
        return 1
    print(f"Step d: {len(tensors)} sessions featurized.", flush=True)

    # Step e — Load model
    print("Step e: loading model from MLflow …", flush=True)
    model, scorer = load_model_and_scorer(_RUN_ID)
    print("Step e: done.", flush=True)

    # Step f — Load threshold
    threshold = 0.95  # project default
    if _THRESHOLD_JSON.exists():
        with _THRESHOLD_JSON.open() as fh:
            tj = json.load(fh)
        threshold = float(tj.get("normalized_threshold", threshold))
    print(f"Step f: threshold={threshold}", flush=True)

    # Step g — Inference
    print("Step g: running inference …", flush=True)
    raw_errors = run_inference(model, tensors)
    print(f"Step g: done. errors shape={raw_errors.shape}", flush=True)

    # Step h — Metrics
    print("Step h: computing metrics …", flush=True)
    metrics, lstm_scores = compute_metrics(labels, raw_errors, scorer, threshold)
    print_results(metrics)

    # Step i — Log to MLflow under the same run
    print("Step i: logging to MLflow …", flush=True)
    with mlflow.start_run(run_id=_RUN_ID):
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
        mlflow.set_tags({
            "cert_validation": "done",
            "cert_labeling_mode": "strict_event_id" if _strict_labels else "window",
            "cert_f1": f"{metrics['cert_f1']:.4f}",
            "cert_fpr": f"{metrics['cert_fpr']:.4f}",
            "cert_slo_f1_pass":  str(metrics["cert_f1"]  >= 0.70),
            "cert_slo_fpr_pass": str(metrics["cert_fpr"] <= 0.05),
        })
    print(f"Step i: done. Metrics logged to run {_RUN_ID}", flush=True)

    slos_met = (metrics["cert_f1"] >= 0.70) and (metrics["cert_fpr"] <= 0.05)
    return 0 if slos_met else 1


if __name__ == "__main__":
    sys.exit(main())
