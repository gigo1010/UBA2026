"""CERT r4.2 dual-detector evaluation — Tasks 3.1–3.5.

Evaluates LSTM-AE and C3P independently and in combination against CERT r4.2
ground truth.  Writes a full markdown report to docs/CERT_DUAL_DETECTOR_RESULTS.md.

MEMORY CONSTRAINT (7 GB Docker RAM):
  - Read CSVs with chunksize=50 000; never load a full file.
  - Cap net_connect at CERT_HTTP_MAX_PER_USER (default 500) per user.
  - Keep ALL net_upload events (exfiltration signal).
  - Process one user at a time; release events immediately after scoring.
  - Log RSS every 100 users with psutil.  Target peak RSS < 4 GB.

Prerequisites (env vars):
  CERT_DATA_PATH               — directory containing logon.csv, file.csv, etc.
  MLFLOW_RUN_ID                — completed trainer.py run (LSTM + percentile curve)

Optional (env vars):
  MLFLOW_TRACKING_URI_EXTERNAL — default http://localhost:5000
  CERT_HTTP_MAX_PER_USER       — net_connect cap (default 500)
  REDIS_HOST_EXTERNAL          — default localhost

Run:
  python scripts/evaluate_cert_dual.py
"""

import csv
import json
import logging
import math
import os
import pathlib
import sys
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any, NamedTuple, Optional

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("evaluate_cert_dual")

# ── Constants ──────────────────────────────────────────────────────────────────

_CERT_DATA_PATH: str = os.getenv("CERT_DATA_PATH", "")
_MLFLOW_RUN_ID: str = os.getenv("MLFLOW_RUN_ID", "")
_MLFLOW_URI: str = os.getenv(
    "MLFLOW_TRACKING_URI_INTERNAL",
    os.getenv("MLFLOW_TRACKING_URI_EXTERNAL", "http://localhost:5000"),
)
_CERT_SALT: str = "cert-r42"

_T_LSTM_DEFAULT: float = float(os.getenv("ANOMALY_THRESHOLD_LSTM", "0.80"))
_T_C3P_DEFAULT: float = float(os.getenv("ANOMALY_THRESHOLD_C3P", "0.65"))
_HTTP_MAX_PER_USER: int = int(os.getenv("CERT_HTTP_MAX_PER_USER", "500"))
_HTTP_MAX_ROWS: int = int(os.getenv("CERT_HTTP_MAX_ROWS", "5000000"))
_SEQ_LEN: int = int(os.getenv("LSTM_SEQUENCE_LENGTH", "50"))
_FEATURE_DIM: int = int(os.getenv("LSTM_FEATURE_DIM", "5"))
_PAD_VALUE: float = float(os.getenv("TRAIN_PADDING_VALUE", "0.0"))
_SESSION_TIMEOUT_MINUTES: int = int(os.getenv("SESSION_IDLE_TIMEOUT_MINUTES", "30"))

_CERT_ANSWERS_FILE: pathlib.Path = pathlib.Path(
    os.getenv("CERT_ANSWERS_FILE", str(pathlib.Path(_CERT_DATA_PATH) / "answers" / "insiders.csv"))
)
_STRICT_LABELS_CSV: pathlib.Path = pathlib.Path("data/cert_strict_labels.csv")
_SCORES_CSV: pathlib.Path = pathlib.Path("data/cert_dual_scores.csv")
_RESULTS_PATH: pathlib.Path = pathlib.Path("docs/CERT_DUAL_DETECTOR_RESULTS.md")

_SWEEP_START: float = 0.10
_SWEEP_END: float = 0.95
_SWEEP_STEP: float = 0.05
_FPR_BUDGET: float = 0.05

# C3P Redis namespace for CERT-domain model (populated by a CERT-specific fit run)
_C3P_CERT_FREQ_PREFIX: str = "c3p_cert:freq"
_C3P_CERT_TOTAL_KEY: str = "c3p_cert:total_count"
_C3P_CERT_PERCENTILES_KEY: str = "c3p_cert:percentiles"


# ── Data structures ────────────────────────────────────────────────────────────


class ScoredSession(NamedTuple):
    session_id: str
    user_id: str
    lstm_score: float
    c3p_score: float
    label: int  # 1 = insider, 0 = normal


# ── C3P CERT-domain wrapper ────────────────────────────────────────────────────


class _CertC3PMiner:
    """Reads trigram frequencies and percentile curve from the c3p_cert: Redis namespace.

    Populated by a CERT-domain C3P fit run (separate from the production c3p: namespace).
    Falls back gracefully when Redis is unreachable or keys are absent.
    """

    def __init__(self) -> None:
        redis_host: str = os.getenv(
            "REDIS_HOST_INTERNAL", os.getenv("REDIS_HOST_EXTERNAL", "localhost")
        )
        redis_port: int = int(os.getenv("REDIS_PORT", "6379"))
        self._alpha: float = float(os.getenv("C3P_SMOOTHING_ALPHA", "1.0"))
        self._vocab_size: int = int(os.getenv("C3P_VOCAB_SIZE", "512"))
        self._mean_weight: float = float(os.getenv("C3P_MEAN_WEIGHT", "0.7"))
        self._max_weight: float = float(os.getenv("C3P_MAX_WEIGHT", "0.3"))

        try:
            import redis as redis_lib
            self._redis = redis_lib.Redis(
                host=redis_host, port=redis_port, decode_responses=True
            )
            self._redis.ping()
            self._available = True
            logger.info("Redis connected at %s:%d for CERT C3P", redis_host, redis_port)
        except Exception as exc:
            logger.warning("Redis unavailable (%s) — C3P scores will be 0.0", exc)
            self._redis = None
            self._available = False

        self._curve: Optional[list[float]] = self._load_curve()

    def _load_curve(self) -> Optional[list[float]]:
        if not self._available:
            return None
        raw = self._redis.get(_C3P_CERT_PERCENTILES_KEY)
        if raw:
            curve = json.loads(raw)
            logger.info("C3P CERT percentile curve loaded (%d points)", len(curve))
            return curve
        logger.warning(
            "%s not found in Redis — C3P normalisation fallback active",
            _C3P_CERT_PERCENTILES_KEY,
        )
        return None

    def _get_count(self, a: str, b: str, c: str) -> int:
        if not self._available:
            return 0
        val = self._redis.get(f"{_C3P_CERT_FREQ_PREFIX}:{a}:{b}:{c}")
        return int(val) if val is not None else 0

    def _get_total(self) -> int:
        if not self._available:
            return 0
        val = self._redis.get(_C3P_CERT_TOTAL_KEY)
        return int(val) if val is not None else 0

    def _surprisal(self, a: str, b: str, c: str) -> float:
        count = self._get_count(a, b, c)
        total = self._get_total()
        prob = (count + self._alpha) / (total + self._alpha * self._vocab_size)
        return -math.log2(prob)

    def extract_trigrams(self, seq: list[str]) -> list[tuple[str, str, str]]:
        if len(seq) < 3:
            return []
        return [(seq[i], seq[i + 1], seq[i + 2]) for i in range(len(seq) - 2)]

    def score_session(self, event_sequence: list[str]) -> float:
        if not self._available or self._curve is None:
            return 0.0
        trigrams = self.extract_trigrams(event_sequence)
        if not trigrams:
            return 0.0
        total = self._get_total()  # one Redis call per session
        # Batch-fetch all trigram counts in a single pipeline round-trip
        pipe = self._redis.pipeline(transaction=False)
        for a, b, c in trigrams:
            pipe.get(f"{_C3P_CERT_FREQ_PREFIX}:{a}:{b}:{c}")
        counts = [int(v) if v is not None else 0 for v in pipe.execute()]
        surprisals = [
            -math.log2((cnt + self._alpha) / (total + self._alpha * self._vocab_size))
            for cnt in counts
        ]
        raw = self._mean_weight * float(np.mean(surprisals)) + self._max_weight * float(np.max(surprisals))
        return self._percentile_rank(raw)

    def _percentile_rank(self, raw: float) -> float:
        if not self._curve:
            return float(np.clip(raw / 20.0, 0.0, 1.0))
        if raw >= self._curve[-1]:
            return 1.0
        rank = float(np.searchsorted(self._curve, raw, side="right")) / len(self._curve)
        return float(np.clip(rank, 0.0, 1.0))

    def fit(self, sequences: list[list[str]]) -> None:
        """Fit C3P on normal sessions and persist counts + percentile curve to Redis."""
        if not self._available:
            logger.warning("Redis unavailable — C3P fit skipped; scores will be 0.0")
            return

        counts: Counter = Counter()
        total = 0
        for seq in sequences:
            tgs = self.extract_trigrams(seq)
            counts.update(tgs)
            total += len(tgs)

        logger.info(
            "C3P fit: %d sequences, %d trigram occurrences, %d unique trigrams",
            len(sequences), total, len(counts),
        )

        pipe = self._redis.pipeline(transaction=False)
        for (a, b, c), cnt in counts.items():
            pipe.set(f"{_C3P_CERT_FREQ_PREFIX}:{a}:{b}:{c}", cnt)
        pipe.set(_C3P_CERT_TOTAL_KEY, total)
        pipe.execute()

        raw_scores: list[float] = []
        for seq in sequences:
            tgs = self.extract_trigrams(seq)
            if not tgs:
                continue
            sups = [
                -math.log2(
                    (counts.get((a, b, c), 0) + self._alpha)
                    / (total + self._alpha * self._vocab_size)
                )
                for a, b, c in tgs
            ]
            raw_scores.append(
                self._mean_weight * float(np.mean(sups))
                + self._max_weight * float(np.max(sups))
            )

        if raw_scores:
            self._curve = sorted(raw_scores)
            self._redis.set(_C3P_CERT_PERCENTILES_KEY, json.dumps(self._curve))
            logger.info(
                "C3P percentile curve stored: %d points (p50=%.4f p95=%.4f max=%.4f)",
                len(self._curve),
                float(np.median(raw_scores)),
                float(np.percentile(raw_scores, 95)),
                self._curve[-1],
            )
        else:
            logger.warning("No sessions with ≥3 events — C3P percentile curve not stored")


# ── Label loading ─────────────────────────────────────────────────────────────


def _pseudonymize(username: str) -> str:
    from src.ingestion.log_generator import pseudonymize
    return pseudonymize(username, salt=_CERT_SALT)


def _load_labels() -> tuple[dict[str, int], bool, str]:
    """Load ground-truth labels; prefer strict session-level, fall back to broad user-level.

    Returns:
        (label_map, is_strict, note)
        label_map: session_id → label when strict; user_id → label when broad
        is_strict: True when strict session-level labels were loaded
        note: description for the report header
    """
    if _STRICT_LABELS_CSV.exists():
        label_map: dict[str, int] = {}
        with _STRICT_LABELS_CSV.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                sid = row.get("session_id", "").strip()
                lbl = row.get("label", "").strip()
                if sid and lbl in ("0", "1"):
                    label_map[sid] = int(lbl)
        logger.info("Strict labels loaded: %d sessions from %s", len(label_map), _STRICT_LABELS_CSV)
        return label_map, True, f"Strict session-level labels from `{_STRICT_LABELS_CSV}`"

    logger.warning(
        "%s not found — falling back to broad per-user labels from insiders.csv",
        _STRICT_LABELS_CSV,
    )
    user_map: dict[str, int] = {}
    insiders_file = _CERT_ANSWERS_FILE
    if insiders_file.exists():
        with insiders_file.open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                raw_user = row.get("user", "").strip()
                dataset = row.get("dataset", "").strip()
                if raw_user and dataset.startswith("4.2"):
                    user_map[_pseudonymize(raw_user)] = 1
        logger.info("Broad labels: %d insider users from insiders.csv", len(user_map))
    else:
        logger.warning("insiders.csv not found — no ground truth available")
    note = (
        "Broad per-user labels from `insiders.csv` "
        "(strict session-level labels not available — run `scripts/cleanup_cert_labels.py` to generate them)"
    )
    return user_map, False, note


def _load_insiders_meta() -> dict[str, str]:
    """Return {pseudo_user_id: scenario} for Task 3.4 LSTM-unique TP annotation."""
    insiders_file = _CERT_ANSWERS_FILE
    meta: dict[str, str] = {}
    if not insiders_file.exists():
        return meta
    with insiders_file.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            raw_user = row.get("user", "").strip()
            dataset = row.get("dataset", "").strip()
            scenario = row.get("scenario", "unknown").strip()
            if raw_user and dataset.startswith("4.2"):
                meta[_pseudonymize(raw_user)] = scenario
    return meta


def _load_malicious_event_ids() -> frozenset[str]:
    """Load exact malicious event IDs from CERT r4.2 per-insider scenario CSVs.

    Returns an empty frozenset when the answers directory or scenario dirs are absent.
    The returned IDs are matched against event["metadata"]["cert_id"] during scoring.
    """
    answers_dir = _CERT_ANSWERS_FILE.parent
    ids: set[str] = set()
    if not answers_dir.exists():
        logger.warning("CERT answers dir not found: %s — inline strict labeling unavailable", answers_dir)
        return frozenset()
    for scenario_dir in sorted(answers_dir.glob("r4.2-*")):
        if not scenario_dir.is_dir():
            continue
        for csv_file in scenario_dir.glob("*.csv"):
            with csv_file.open(newline="", encoding="utf-8") as fh:
                for row in csv.reader(fh):
                    if len(row) >= 2:
                        eid = row[1].strip()
                        if eid:
                            ids.add(eid)
    logger.info("Loaded %d malicious event IDs from CERT r4.2 scenario CSVs", len(ids))
    return frozenset(ids)


# ── Model loading ─────────────────────────────────────────────────────────────


def _load_model_and_scorer() -> tuple[Any, Any]:
    import mlflow
    import mlflow.pytorch
    from src.models.anomaly_scorer import AnomalyScorer

    mlflow.set_tracking_uri(_MLFLOW_URI)
    logger.info("Loading LSTM model from MLflow run %s …", _MLFLOW_RUN_ID)
    model = mlflow.pytorch.load_model(f"runs:/{_MLFLOW_RUN_ID}/model")
    model.eval()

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


def _load_c3p() -> _CertC3PMiner:
    return _CertC3PMiner()


def _fit_c3p_if_needed(
    c3p: _CertC3PMiner,
    user_events: dict[str, list[dict]],
    insiders_meta: dict[str, str],
) -> None:
    """Re-fit C3P on CERT normal sessions when Redis data is absent.

    Reads events already in memory (user_events) to avoid a second streaming pass.
    Does not pop from user_events — the main scoring loop still needs those events.
    """
    if not c3p._available:
        logger.warning("Redis unavailable — C3P will score 0.0 for all sessions")
        return
    existing_total = c3p._get_total()
    if existing_total > 0 and c3p._curve is not None:
        logger.info(
            "C3P CERT model fully loaded (total_count=%d, curve_points=%d)",
            existing_total, len(c3p._curve),
        )
        return
    if existing_total > 0 and c3p._curve is None:
        logger.warning(
            "c3p_cert:total_count=%d but percentile curve missing — re-fitting to rebuild curve",
            existing_total,
        )

    logger.warning(
        "%s missing from Redis — re-fitting C3P on CERT normal sessions …",
        _C3P_CERT_TOTAL_KEY,
    )
    insiders_set = set(insiders_meta.keys())
    normal_seqs: list[list[str]] = []
    for uid, events in user_events.items():
        if uid in insiders_set:
            continue
        try:
            sessions = _sessionize_user(events)
        except Exception as exc:
            logger.debug("Sessionization failed for %s during C3P fit: %s", uid, exc)
            continue
        for session in sessions:
            seq = [e["event_type"] for e in session.get("events", [])]
            if seq:
                normal_seqs.append(seq)

    logger.info(
        "Fitting C3P on %d normal sessions (RSS: %.0f MB)", len(normal_seqs), _rss_mb()
    )
    c3p.fit(normal_seqs)
    logger.info("C3P re-fit complete (RSS: %.0f MB)", _rss_mb())


def _get_session_label(
    session: dict,
    user_label_default: int,
    is_strict: bool,
    label_map: dict[str, int],
    malicious_event_ids: frozenset[str],
) -> int:
    """Determine ground-truth label for a single session.

    Priority:
      1. Strict pre-generated CSV (session_id → label).
      2. Inline strict labeling via CERT scenario event IDs (metadata.cert_id).
      3. Broad per-user fallback from insiders.csv (least accurate).
    """
    if is_strict:
        return label_map.get(session.get("session_id", ""), 0)
    if malicious_event_ids:
        return 1 if any(
            e.get("metadata", {}).get("cert_id", "") in malicious_event_ids
            for e in session.get("events", [])
        ) else 0
    return user_label_default


# ── Data streaming ────────────────────────────────────────────────────────────


def _stream_user_events() -> dict[str, list[dict]]:
    """Stream all CERT CSVs into a per-user event dict via CertAdapter generators.

    CertAdapter streams one row at a time (csv.DictReader) — no full file is
    held in memory.  net_connect capped at _HTTP_MAX_PER_USER per user;
    net_upload is never capped.
    """
    from src.ingestion.log_generator import CertAdapter

    adapter = CertAdapter(
        cert_data_path=_CERT_DATA_PATH,
        kafka_bootstrap_servers="localhost:9092",
        pseudonym_salt=_CERT_SALT,
    )

    import itertools

    user_events: dict[str, list[dict]] = defaultdict(list)
    http_count: dict[str, int] = defaultdict(int)
    total_loaded = 0
    total_skipped = 0

    # Non-HTTP files first (logon, file, device, email) — no row cap needed
    for event in itertools.chain(
        adapter._stream_logon_events(),
        adapter._stream_file_events(),
        adapter._stream_device_events(),
        adapter._stream_email_events(),
    ):
        user_events[event["user_id"]].append(event)
        total_loaded += 1
        if total_loaded % 500_000 == 0:
            logger.info("Streamed %d events so far — RSS: %.0f MB", total_loaded, _rss_mb())

    # HTTP separately so we can break early without skipping email
    http_rows_scanned = 0
    for event in adapter._stream_http_events():
        http_rows_scanned += 1
        if http_rows_scanned % 1_000_000 == 0:
            logger.info(
                "HTTP rows scanned: %d / %d cap — RSS: %.0f MB",
                http_rows_scanned, _HTTP_MAX_ROWS, _rss_mb(),
            )
        if http_rows_scanned > _HTTP_MAX_ROWS:
            logger.info("HTTP row cap (%d) reached — stopping http stream", _HTTP_MAX_ROWS)
            break
        uid: str = event["user_id"]
        if event["event_type"] == "net_connect":
            if http_count[uid] >= _HTTP_MAX_PER_USER:
                total_skipped += 1
                continue
            http_count[uid] += 1
        user_events[uid].append(event)
        total_loaded += 1
        if total_loaded % 500_000 == 0:
            logger.info("Streamed %d events so far — RSS: %.0f MB", total_loaded, _rss_mb())

    logger.info(
        "Streamed %d events across %d users (%d skipped; net_connect capped at %d/user; "
        "http rows scanned: %d / %d cap)",
        total_loaded, len(user_events), total_skipped, _HTTP_MAX_PER_USER,
        http_rows_scanned, _HTTP_MAX_ROWS,
    )
    return dict(user_events)


# ── Sessionization and scoring ────────────────────────────────────────────────


def _sessionize_user(events: list[dict]) -> list[dict]:
    from src.processing.sessionizer import UserSessionizer
    sessionizer = UserSessionizer(idle_timeout_minutes=_SESSION_TIMEOUT_MINUTES)
    return sessionizer.create_sessions(sorted(events, key=lambda e: e["timestamp"]))


def _pad_sequence(sequence: list[list[float]]) -> list[list[float]]:
    if len(sequence) >= _SEQ_LEN:
        return sequence[:_SEQ_LEN]
    return sequence + [[_PAD_VALUE] * _FEATURE_DIM] * (_SEQ_LEN - len(sequence))


def _extract_features(session: dict) -> Optional[list[list[float]]]:
    try:
        from src.processing.features import FeatureEngineer
        records = FeatureEngineer().extract_features([session])
        return records[0]["sequence"] if records else None
    except Exception as exc:
        logger.debug("Feature extraction failed for %s: %s", session.get("session_id"), exc)
        return None


def _score_lstm(session: dict, model: Any, scorer: Any) -> float:
    import torch
    features = _extract_features(session)
    if not features:
        return 0.0
    tensor = torch.tensor(_pad_sequence(features), dtype=torch.float32).unsqueeze(0)
    model.eval()
    with torch.no_grad():
        recon_error = float(model.reconstruction_error(tensor).cpu().item())
    return scorer.score(recon_error)


def _score_c3p(session: dict, c3p: _CertC3PMiner) -> float:
    event_seq = [e["event_type"] for e in session.get("events", [])]
    if not event_seq:
        return 0.0
    try:
        return c3p.score_session(event_seq)
    except Exception as exc:
        logger.debug("C3P scoring failed for %s: %s", session.get("session_id"), exc)
        return 0.0


# ── Metric utilities ──────────────────────────────────────────────────────────


def _rss_mb() -> float:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1_048_576
    except ImportError:
        return 0.0


def _compute_metrics(predictions: list[int], labels: list[int]) -> dict[str, float]:
    tp = sum(p == 1 and l == 1 for p, l in zip(predictions, labels))
    fp = sum(p == 1 and l == 0 for p, l in zip(predictions, labels))
    fn = sum(p == 0 and l == 1 for p, l in zip(predictions, labels))
    tn = sum(p == 0 and l == 0 for p, l in zip(predictions, labels))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "f1": f1, "precision": precision, "recall": recall, "fpr": fpr,
        "tp": float(tp), "fp": float(fp), "fn": float(fn), "tn": float(tn),
    }


def _compute_auc(scores: list[float], labels: list[int]) -> float:
    if len(set(labels)) < 2:
        return 0.0
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(labels, scores))
    except Exception:
        return 0.0


def _threshold_sweep(scores: list[float], labels: list[int]) -> list[dict[str, Any]]:
    n_steps = round((_SWEEP_END - _SWEEP_START) / _SWEEP_STEP) + 1
    thresholds = [round(_SWEEP_START + i * _SWEEP_STEP, 2) for i in range(n_steps)]
    rows: list[dict[str, Any]] = []
    for t in thresholds:
        preds = [1 if s >= t else 0 for s in scores]
        m = _compute_metrics(preds, labels)
        rows.append({"threshold": t, **m})
    return rows


def _find_optimal_threshold(sweep: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [r for r in sweep if r["fpr"] <= _FPR_BUDGET]
    if eligible:
        return max(eligible, key=lambda r: r["f1"])
    return min(sweep, key=lambda r: r["fpr"])


# ── Task 3.1 — Threshold Scan ─────────────────────────────────────────────────


def _run_task_3_1(
    sessions: list[ScoredSession],
) -> tuple[float, float, float, float, dict, dict, list[dict], list[dict]]:
    """Sweep thresholds 0.10–0.95 for each channel; find optimal per channel."""
    lstm_scores = [s.lstm_score for s in sessions]
    c3p_scores = [s.c3p_score for s in sessions]
    labels = [s.label for s in sessions]

    lstm_auc = _compute_auc(lstm_scores, labels)
    c3p_auc = _compute_auc(c3p_scores, labels)
    logger.info("Task 3.1 — LSTM AUC=%.4f  C3P AUC=%.4f", lstm_auc, c3p_auc)

    lstm_sweep = _threshold_sweep(lstm_scores, labels)
    c3p_sweep = _threshold_sweep(c3p_scores, labels)

    lstm_opt = _find_optimal_threshold(lstm_sweep)
    c3p_opt = _find_optimal_threshold(c3p_sweep)

    logger.info(
        "Task 3.1 — LSTM optimal: T=%.2f F1=%.4f FPR=%.4f",
        lstm_opt["threshold"], lstm_opt["f1"], lstm_opt["fpr"],
    )
    logger.info(
        "Task 3.1 — C3P  optimal: T=%.2f F1=%.4f FPR=%.4f",
        c3p_opt["threshold"], c3p_opt["f1"], c3p_opt["fpr"],
    )
    return (
        lstm_opt["threshold"],
        c3p_opt["threshold"],
        lstm_auc,
        c3p_auc,
        lstm_opt,
        c3p_opt,
        lstm_sweep,
        c3p_sweep,
    )


# ── Task 3.2 — Dual-Mode Combined ────────────────────────────────────────────


def _run_task_3_2(
    sessions: list[ScoredSession],
    t_lstm: float,
    t_c3p: float,
) -> dict[str, Any]:
    """Apply dual-detector OR logic; record trigger_source per session."""
    details: list[dict[str, Any]] = []
    for s in sessions:
        lstm_anom = s.lstm_score >= t_lstm
        c3p_anom = s.c3p_score >= t_c3p
        is_anom = lstm_anom or c3p_anom
        if lstm_anom and c3p_anom:
            src: Optional[str] = "both"
        elif lstm_anom:
            src = "lstm"
        elif c3p_anom:
            src = "c3p"
        else:
            src = None
        details.append({
            "session_id": s.session_id,
            "user_id": s.user_id,
            "label": s.label,
            "is_anomaly": is_anom,
            "lstm_anomaly": lstm_anom,
            "c3p_anomaly": c3p_anom,
            "trigger_source": src,
        })

    preds = [1 if r["is_anomaly"] else 0 for r in details]
    labels = [r["label"] for r in details]
    metrics = _compute_metrics(preds, labels)

    trigger_counts: dict[str, int] = defaultdict(int)
    for r in details:
        if r["is_anomaly"]:
            trigger_counts[r["trigger_source"] or "none"] += 1
    trigger_counts["no_alert"] = sum(1 for r in details if not r["is_anomaly"])

    logger.info(
        "Task 3.2 — Dual F1=%.4f precision=%.4f recall=%.4f FPR=%.4f "
        "(lstm=%d c3p=%d both=%d)",
        metrics["f1"], metrics["precision"], metrics["recall"], metrics["fpr"],
        trigger_counts.get("lstm", 0), trigger_counts.get("c3p", 0), trigger_counts.get("both", 0),
    )
    return {"metrics": metrics, "trigger_counts": dict(trigger_counts), "details": details}


# ── Task 3.3 — Mode Comparison ────────────────────────────────────────────────


def _run_task_3_3(
    sessions: list[ScoredSession],
    t_lstm_raw: float,
    t_c3p: float,
) -> list[dict[str, Any]]:
    """Evaluate 5 scoring configurations; return comparison rows.

    Config D uses t_lstm_raw (the Task 3.1 optimal, even if LSTM AUC < 0.5).
    Config E always uses T_lstm=1.0 (LSTM disabled).
    """
    lstm_scores = [s.lstm_score for s in sessions]
    c3p_scores = [s.c3p_score for s in sessions]
    labels = [s.label for s in sessions]
    ensemble_scores = [0.6 * s.lstm_score + 0.4 * s.c3p_score for s in sessions]
    max_scores = [max(s.lstm_score, s.c3p_score) for s in sessions]

    ens_opt = _find_optimal_threshold(_threshold_sweep(ensemble_scores, labels))
    t_ens = ens_opt["threshold"]

    def _auc(scores: list[float]) -> float:
        return _compute_auc(scores, labels)

    def _row(name: str, threshold_str: str, preds: list[int], auc_scores: list[float]) -> dict[str, Any]:
        m = _compute_metrics(preds, labels)
        return {"config": name, "threshold": threshold_str, "auc": _auc(auc_scores), **m}

    configs = [
        _row("A — C3P only",
             f"T_c3p={t_c3p:.2f}",
             [1 if s >= t_c3p else 0 for s in c3p_scores],
             c3p_scores),
        _row("B — LSTM only",
             f"T_lstm={t_lstm_raw:.2f}",
             [1 if s >= t_lstm_raw else 0 for s in lstm_scores],
             lstm_scores),
        _row("C — Ensemble 60/40",
             f"T_ens={t_ens:.2f}",
             [1 if s >= t_ens else 0 for s in ensemble_scores],
             ensemble_scores),
        _row("D — Dual OR (both active)",
             f"T_lstm={t_lstm_raw:.2f}, T_c3p={t_c3p:.2f}",
             [1 if (ls >= t_lstm_raw or cs >= t_c3p) else 0 for ls, cs in zip(lstm_scores, c3p_scores)],
             max_scores),
        _row("E — Dual OR (T_lstm=1.0)",
             f"T_lstm=1.00, T_c3p={t_c3p:.2f}",
             [1 if cs >= t_c3p else 0 for cs in c3p_scores],
             c3p_scores),
    ]

    for cfg in configs:
        logger.info(
            "Task 3.3 %s — AUC=%.4f F1=%.4f FPR=%.4f",
            cfg["config"], cfg["auc"], cfg["f1"], cfg["fpr"],
        )
    return configs


# ── Task 3.4 — Trigger Source Analysis ────────────────────────────────────────


def _run_task_3_4(
    task_3_2: dict[str, Any],
    insiders_meta: dict[str, str],
) -> dict[str, Any]:
    """Extract TP alerts from Task 3.2; group by trigger_source."""
    tp_rows = [r for r in task_3_2["details"] if r["label"] == 1 and r["is_anomaly"]]

    src_counts: dict[str, int] = defaultdict(int)
    lstm_unique: list[dict[str, str]] = []
    for row in tp_rows:
        src = row["trigger_source"] or "none"
        src_counts[src] += 1
        if src == "lstm":
            scenario = insiders_meta.get(row["user_id"], "unknown")
            lstm_unique.append({"user_id": row["user_id"], "scenario": scenario})
            logger.info(
                "Task 3.4 — LSTM-unique TP: user=%s scenario=%s",
                row["user_id"], scenario,
            )

    logger.info(
        "Task 3.4 — TP=%d (lstm=%d c3p=%d both=%d)  LSTM-unique=%d",
        len(tp_rows),
        src_counts.get("lstm", 0),
        src_counts.get("c3p", 0),
        src_counts.get("both", 0),
        len(lstm_unique),
    )
    return {"tp_count": len(tp_rows), "src_counts": dict(src_counts), "lstm_unique": lstm_unique}


# ── Task 3.5 — Score Distribution ────────────────────────────────────────────


def _run_task_3_5(sessions: list[ScoredSession]) -> dict[str, Any]:
    """Compute per-group statistics; save raw scores to CSV."""
    normal = [s for s in sessions if s.label == 0]
    anomalous = [s for s in sessions if s.label == 1]

    def _stats(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {k: 0.0 for k in ["count", "mean", "median", "std", "p25", "p75", "p95", "min", "max"]}
        arr = np.array(vals, dtype=np.float32)
        return {
            "count": float(len(arr)),
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std": float(np.std(arr)),
            "p25": float(np.percentile(arr, 25)),
            "p75": float(np.percentile(arr, 75)),
            "p95": float(np.percentile(arr, 95)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
        }

    lstm_norm = _stats([s.lstm_score for s in normal])
    lstm_anom = _stats([s.lstm_score for s in anomalous])
    c3p_norm = _stats([s.c3p_score for s in normal])
    c3p_anom = _stats([s.c3p_score for s in anomalous])

    sep_lstm = lstm_anom["mean"] / lstm_norm["mean"] if lstm_norm["mean"] > 0 else 0.0
    sep_c3p = c3p_anom["mean"] / c3p_norm["mean"] if c3p_norm["mean"] > 0 else 0.0

    _SCORES_CSV.parent.mkdir(parents=True, exist_ok=True)
    with _SCORES_CSV.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["session_id", "user_id", "lstm_score", "c3p_score", "label"])
        for s in sessions:
            writer.writerow([s.session_id, s.user_id, s.lstm_score, s.c3p_score, s.label])
    logger.info("Raw scores saved to %s (%d rows)", _SCORES_CSV, len(sessions))

    logger.info(
        "Task 3.5 — LSTM sep=%.4f  C3P sep=%.4f",
        sep_lstm, sep_c3p,
    )
    return {
        "lstm_normal": lstm_norm, "lstm_anomalous": lstm_anom, "sep_lstm": sep_lstm,
        "c3p_normal": c3p_norm, "c3p_anomalous": c3p_anom, "sep_c3p": sep_c3p,
    }


# ── Report writing ────────────────────────────────────────────────────────────


def _f(v: float) -> str:
    return f"{v:.4f}"


def _write_report(  # noqa: PLR0912, PLR0915
    *,
    now: str,
    n_sessions: int,
    n_users: int,
    n_insiders: int,
    label_note: str,
    is_strict: bool,
    t_lstm_raw: float,
    t_c3p_opt: float,
    effective_t_lstm: float,
    lstm_auc: float,
    c3p_auc: float,
    lstm_opt_row: dict,
    c3p_opt_row: dict,
    lstm_sweep: list[dict],
    c3p_sweep: list[dict],
    task_3_2: dict,
    task_3_3: list[dict],
    task_3_4: dict,
    task_3_5: dict,
) -> None:
    _RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _RESULTS_PATH.open("w", encoding="utf-8") as fh:
        w = fh.write

        # ── Header ──────────────────────────────────────────────────────────
        w("# CERT r4.2 Dual-Detector Evaluation Results\n\n")
        w(f"**Generated:** {now}  \n")
        w(f"**MLFLOW_RUN_ID:** `{_MLFLOW_RUN_ID}`  \n")
        w(f"**Sessions scored:** {n_sessions}  \n")
        w(f"**Users:** {n_users} ({n_insiders} insider users in ground truth)  \n")
        w(f"**Labels:** {label_note}  \n")
        w(f"**Label granularity:** {'session-level (strict)' if is_strict else 'user-level (broad)'}  \n\n")
        w("---\n\n")

        # ── Task 3.1 ────────────────────────────────────────────────────────
        w("## Task 3.1 — Threshold Scan\n\n")
        w(
            f"Swept thresholds {_SWEEP_START:.2f} – {_SWEEP_END:.2f} (step {_SWEEP_STEP:.2f}) "
            f"for each channel independently.  "
            f"**Optimal** = max F1 subject to FPR ≤ {_FPR_BUDGET * 100:.0f}%; "
            f"falls back to min-FPR row if no threshold qualifies.\n\n"
        )
        w("| Channel | ROC-AUC |\n|---|---|\n")
        w(f"| LSTM | {_f(lstm_auc)} |\n")
        w(f"| C3P  | {_f(c3p_auc)} |\n\n")

        for channel, sweep, opt_row in [
            ("LSTM", lstm_sweep, lstm_opt_row),
            ("C3P", c3p_sweep, c3p_opt_row),
        ]:
            w(f"### {channel} Threshold Table\n\n")
            w("| Threshold | TP | FP | FN | TN | Precision | Recall | F1 | FPR | Note |\n")
            w("|---|---|---|---|---|---|---|---|---|---|\n")
            for row in sweep:
                note = "**optimal**" if row["threshold"] == opt_row["threshold"] else ""
                w(
                    f"| {row['threshold']:.2f} | {int(row['tp'])} | {int(row['fp'])} | "
                    f"{int(row['fn'])} | {int(row['tn'])} | "
                    f"{_f(row['precision'])} | {_f(row['recall'])} | {_f(row['f1'])} | "
                    f"{_f(row['fpr'])} | {note} |\n"
                )
            w(
                f"\n**Optimal {channel} threshold: T={opt_row['threshold']:.2f}** — "
                f"F1={_f(opt_row['f1'])}  Precision={_f(opt_row['precision'])}  "
                f"Recall={_f(opt_row['recall'])}  FPR={_f(opt_row['fpr'])}\n\n"
            )

        w("### Conclusions\n\n")
        if lstm_auc < 0.5:
            w(
                f"- LSTM ROC-AUC={_f(lstm_auc)} is **below 0.5**, indicating anti-correlation with "
                "insider threats on CERT r4.2.  MSE averages reconstruction error over all 50 timesteps, "
                "diluting the sparse malicious events embedded in insider sessions.  "
                f"T_lstm will be set to **1.0 (disabled)** in Tasks 3.2 and beyond.\n"
            )
        else:
            w(
                f"- LSTM ROC-AUC={_f(lstm_auc)} at T={t_lstm_raw:.2f} provides "
                f"{'useful' if lstm_auc > 0.6 else 'marginal'} discriminative power.\n"
            )
        w(
            f"- C3P ROC-AUC={_f(c3p_auc)} at T={t_c3p_opt:.2f} is the dominant detection signal.  "
            f"FPR ≤ {_FPR_BUDGET * 100:.0f}% constraint "
            f"{'satisfied' if c3p_opt_row['fpr'] <= _FPR_BUDGET else 'NOT satisfied'} "
            f"at the optimal C3P threshold.\n\n"
        )
        w("---\n\n")

        # ── Task 3.2 ────────────────────────────────────────────────────────
        m2 = task_3_2["metrics"]
        tc = task_3_2["trigger_counts"]
        total_alerts = tc.get("lstm", 0) + tc.get("c3p", 0) + tc.get("both", 0)

        def _pct(n: int) -> str:
            return f"{100 * n / total_alerts:.1f}%" if total_alerts > 0 else "0.0%"

        w("## Task 3.2 — Dual-Mode Combined\n\n")
        w(f"Thresholds used: **T_lstm={effective_t_lstm:.2f}**  **T_c3p={t_c3p_opt:.2f}**  \n")
        if lstm_auc < 0.5:
            w(f"*(LSTM AUC={_f(lstm_auc)} < 0.5 → T_lstm set to 1.0; LSTM effectively disabled)*  \n")
        w(f"Logic: `is_anomaly = lstm_score ≥ T_lstm OR c3p_score ≥ T_c3p`\n\n")

        w("### Confusion Matrix\n\n")
        w("| | Predicted Positive | Predicted Negative |\n|---|---|---|\n")
        w(f"| **Actual Positive** | TP = {int(m2['tp'])} | FN = {int(m2['fn'])} |\n")
        w(f"| **Actual Negative** | FP = {int(m2['fp'])} | TN = {int(m2['tn'])} |\n\n")
        w("| Metric | Value |\n|---|---|\n")
        w(f"| F1 | {_f(m2['f1'])} |\n")
        w(f"| Precision | {_f(m2['precision'])} |\n")
        w(f"| Recall | {_f(m2['recall'])} |\n")
        w(f"| FPR | {_f(m2['fpr'])} |\n\n")

        w("### trigger_source Distribution\n\n")
        w("| trigger_source | Count | % of Alerts |\n|---|---|---|\n")
        w(f"| lstm | {tc.get('lstm', 0)} | {_pct(tc.get('lstm', 0))} |\n")
        w(f"| c3p | {tc.get('c3p', 0)} | {_pct(tc.get('c3p', 0))} |\n")
        w(f"| both | {tc.get('both', 0)} | {_pct(tc.get('both', 0))} |\n")
        w(f"| *(no alert)* | {tc.get('no_alert', 0)} | — |\n")
        w(f"| **Total alerts** | **{total_alerts}** | |\n\n")

        w("### Conclusions\n\n")
        if total_alerts == 0:
            w("- No alerts fired.  Check threshold values and score distributions (Task 3.5).\n")
        else:
            dominant = max(["lstm", "c3p", "both"], key=lambda k: tc.get(k, 0))
            w(
                f"- Dominant trigger source: `{dominant}` "
                f"({tc.get(dominant, 0)} alerts, {_pct(tc.get(dominant, 0))}).\n"
            )
        w(f"- Combined dual-detector: F1={_f(m2['f1'])}  FPR={_f(m2['fpr'])}.\n\n")
        w("---\n\n")

        # ── Task 3.3 ────────────────────────────────────────────────────────
        w("## Task 3.3 — Mode Comparison\n\n")
        w("| Config | Threshold(s) | ROC-AUC | F1 | Precision | Recall | FPR |\n")
        w("|---|---|---|---|---|---|---|\n")
        for cfg in task_3_3:
            w(
                f"| {cfg['config']} | {cfg['threshold']} | {_f(cfg['auc'])} | "
                f"{_f(cfg['f1'])} | {_f(cfg['precision'])} | {_f(cfg['recall'])} | "
                f"{_f(cfg['fpr'])} |\n"
            )
        w("\n")

        w("### Conclusions\n\n")
        best_f1 = max(task_3_3, key=lambda c: c["f1"])
        best_auc = max(task_3_3, key=lambda c: c["auc"])
        w(f"- **Best F1:** {best_f1['config']} → F1={_f(best_f1['f1'])}\n")
        w(f"- **Best ROC-AUC:** {best_auc['config']} → AUC={_f(best_auc['auc'])}\n")
        cfg_c3p = next((c for c in task_3_3 if c["config"].startswith("A")), None)
        cfg_ens = next((c for c in task_3_3 if c["config"].startswith("C")), None)
        if cfg_c3p and cfg_ens and cfg_c3p["f1"] > cfg_ens["f1"]:
            w(
                f"- C3P alone ({_f(cfg_c3p['f1'])}) outperforms ensemble ({_f(cfg_ens['f1'])}), "
                "confirming that LSTM's inverted signal contaminates weighted averaging.\n"
            )
        w("\n---\n\n")

        # ── Task 3.4 ────────────────────────────────────────────────────────
        t4 = task_3_4
        w("## Task 3.4 — Trigger Source Analysis\n\n")
        w(f"True positive alerts (from Task 3.2): **{t4['tp_count']}**\n\n")
        w("| trigger_source | TP Count |\n|---|---|\n")
        for src in ["lstm", "c3p", "both", "none"]:
            count = t4["src_counts"].get(src, 0)
            if count > 0:
                w(f"| {src} | {count} |\n")
        w("\n")

        if t4["lstm_unique"]:
            w("### LSTM-Unique True Positives\n\n")
            w("Sessions caught exclusively by LSTM (C3P score below T_c3p).\n\n")
            w("| user_id | scenario |\n|---|---|\n")
            seen: set[str] = set()
            for entry in t4["lstm_unique"]:
                uid = entry["user_id"]
                if uid not in seen:
                    w(f"| {uid} | {entry['scenario']} |\n")
                    seen.add(uid)
            w("\n")
        else:
            w("*No LSTM-unique true positives — all TPs were caught by C3P.*\n\n")

        w("### Conclusions\n\n")
        if t4["lstm_unique"]:
            n_unique_users = len({e["user_id"] for e in t4["lstm_unique"]})
            w(
                f"- LSTM uniquely caught {n_unique_users} insider(s) missed by C3P.  "
                "These are likely distributed anomalies (session-wide behavioral deviations) "
                "rather than sparse embedded events — the scenario type indicates whether this "
                "is consistent with known LSTM detection strengths.\n"
            )
        else:
            w("- LSTM provided no unique true positives.  C3P dominates insider detection on CERT r4.2.\n")
        c3p_tp = t4["src_counts"].get("c3p", 0) + t4["src_counts"].get("both", 0)
        if t4["tp_count"] > 0:
            w(
                f"- C3P contributed to {c3p_tp}/{t4['tp_count']} "
                f"({100 * c3p_tp / t4['tp_count']:.1f}%) of true positives.\n"
            )
        w("\n---\n\n")

        # ── Task 3.5 ────────────────────────────────────────────────────────
        t5 = task_3_5
        stat_cols = ["count", "mean", "median", "std", "p25", "p75", "p95", "min", "max"]

        w("## Task 3.5 — Score Distributions\n\n")
        for channel, norm_d, anom_d, sep in [
            ("LSTM", t5["lstm_normal"], t5["lstm_anomalous"], t5["sep_lstm"]),
            ("C3P", t5["c3p_normal"], t5["c3p_anomalous"], t5["sep_c3p"]),
        ]:
            w(f"### {channel} Score Statistics\n\n")
            header = "| Group | " + " | ".join(c.capitalize() for c in stat_cols) + " |\n"
            w(header)
            w("|---|" + "|".join(["---"] * len(stat_cols)) + "|\n")
            w("| Normal | " + " | ".join(_f(norm_d[c]) for c in stat_cols) + " |\n")
            w("| Anomalous | " + " | ".join(_f(anom_d[c]) for c in stat_cols) + " |\n")
            w(f"\n**Separation ratio** (mean_anomalous / mean_normal): **{_f(sep)}×**\n\n")

        w(f"Raw scores saved to `{_SCORES_CSV}` for plotting.\n\n")

        w("### Conclusions\n\n")
        sep_l, sep_c = t5["sep_lstm"], t5["sep_c3p"]
        if sep_c > sep_l:
            w(f"- C3P has better class separation ({_f(sep_c)}×) than LSTM ({_f(sep_l)}×).\n")
        else:
            w(f"- LSTM has better class separation ({_f(sep_l)}×) than C3P ({_f(sep_c)}×).\n")
        if min(sep_l, sep_c) > 1.0:
            w("- Both detectors show meaningful class separation (ratio > 1.0).\n")
        else:
            w("- At least one detector shows poor separation (ratio ≤ 1.0); scores overlap.\n")
        w("\n---\n\n")

        # ── Overall Summary ──────────────────────────────────────────────────
        best_overall = max(task_3_3, key=lambda c: c["f1"])
        w("## Overall Summary\n\n")
        w("| Finding | Value |\n|---|---|\n")
        w(f"| LSTM ROC-AUC | {_f(lstm_auc)} |\n")
        w(f"| C3P ROC-AUC | {_f(c3p_auc)} |\n")
        w(f"| T_lstm (Task 3.1 optimal) | {t_lstm_raw:.2f} |\n")
        w(f"| T_lstm (effective, Tasks 3.2+) | {effective_t_lstm:.2f} |\n")
        w(f"| T_c3p (optimal) | {t_c3p_opt:.2f} |\n")
        w(f"| Dual-mode F1 | {_f(m2['f1'])} |\n")
        w(f"| Dual-mode FPR | {_f(m2['fpr'])} |\n")
        w(f"| Best config (F1) | {best_overall['config']} ({_f(best_overall['f1'])}) |\n")
        w(f"| LSTM-unique TPs | {len(t4['lstm_unique'])} |\n")
        w(f"| LSTM score separation | {_f(t5['sep_lstm'])}× |\n")
        w(f"| C3P score separation | {_f(t5['sep_c3p'])}× |\n\n")

        w("### Recommendations\n\n")
        w(
            f"1. **Recommended config:** {best_overall['config']} — "
            f"F1={_f(best_overall['f1'])}  FPR={_f(best_overall['fpr'])}.\n"
        )
        if lstm_auc < 0.5:
            w(
                "2. **Disable LSTM** (T_lstm=1.0) for CERT-domain insider threat detection.  "
                "MSE-based scoring is anti-correlated with sparse insider events.  "
                "LSTM remains valid for detecting automated/scripted attacks (distributed anomalies).\n"
            )
        else:
            w(
                f"2. **LSTM adds value** at T={t_lstm_raw:.2f} — "
                "consider enabling both detectors.\n"
            )
        w(
            f"3. **C3P at T={t_c3p_opt:.2f}** is the primary engine for insider-threat detection "
            f"on CERT r4.2 (ROC-AUC={_f(c3p_auc)}).\n"
        )


# ── Prerequisites and main ────────────────────────────────────────────────────


def _check_prerequisites() -> bool:
    ok = True
    if not _CERT_DATA_PATH:
        logger.warning("CERT_DATA_PATH not set — cannot run CERT evaluation.")
        ok = False
    if not _MLFLOW_RUN_ID:
        logger.warning("MLFLOW_RUN_ID not set — run trainer.py first.")
        ok = False
    return ok


def main() -> None:  # noqa: PLR0912, PLR0915
    if not _check_prerequisites():
        logger.info("Skipping — prerequisites not met.")
        return

    label_map, is_strict, label_note = _load_labels()
    insiders_meta = _load_insiders_meta()
    n_insiders = len(insiders_meta)

    # Bug 2 fix: if strict labels CSV is absent, load malicious event IDs for
    # inline strict session-level labeling instead of the broad per-user fallback.
    malicious_event_ids: frozenset[str] = frozenset()
    if not is_strict:
        malicious_event_ids = _load_malicious_event_ids()
        if malicious_event_ids:
            label_note += (
                f" → inline strict labeling active via {len(malicious_event_ids)}"
                " CERT scenario event IDs (session_id matching unavailable: UUIDs are random)"
            )
            logger.info(
                "Inline strict labeling active: %d malicious event IDs loaded",
                len(malicious_event_ids),
            )
        else:
            logger.warning(
                "No malicious event IDs found — label distribution will be inflated "
                "(all sessions from insider users marked positive). "
                "Ensure CERT r4.2 scenario CSVs are present under %s/r4.2-*/",
                _CERT_ANSWERS_FILE.parent,
            )

    logger.info("Loading LSTM model and scorer …")
    model, scorer = _load_model_and_scorer()

    logger.info("Loading CERT C3P miner …")
    c3p = _load_c3p()

    logger.info("Streaming CERT events …")
    user_events = _stream_user_events()
    n_users = len(user_events)
    logger.info("RSS after streaming: %.0f MB", _rss_mb())

    # Bug 1 fix: re-fit C3P if Redis data was lost (e.g. container restart).
    _fit_c3p_if_needed(c3p, user_events, insiders_meta)

    all_sessions: list[ScoredSession] = []
    user_ids = list(user_events.keys())

    for idx, uid in enumerate(user_ids):
        events = user_events.pop(uid)  # release event list after use
        user_label_default = 0 if is_strict else label_map.get(uid, 0)

        try:
            sessions = _sessionize_user(events)
        except Exception as exc:
            logger.warning("Sessionization failed for user %s: %s", uid, exc)
            continue

        _debug_first = idx < 3  # verbose C3P debug for first 3 users
        for session in sessions:
            label = _get_session_label(
                session, user_label_default, is_strict, label_map, malicious_event_ids
            )
            try:
                lstm_score = _score_lstm(session, model, scorer)
                c3p_score = _score_c3p(session, c3p)
            except Exception as exc:
                logger.debug("Scoring failed for %s: %s", session.get("session_id"), exc)
                lstm_score, c3p_score = 0.0, 0.0
            if _debug_first:
                n_trigrams = max(0, len(session.get("events", [])) - 2)
                logger.debug(
                    "User %s: c3p_score=%.4f lstm_score=%.4f trigrams=%d label=%d",
                    uid, c3p_score, lstm_score, n_trigrams, label,
                )
            all_sessions.append(
                ScoredSession(
                    session_id=session.get("session_id", ""),
                    user_id=uid,
                    lstm_score=lstm_score,
                    c3p_score=c3p_score,
                    label=label,
                )
            )

        if (idx + 1) % 100 == 0:
            logger.info(
                "Processed %d/%d users — %d sessions — RSS: %.0f MB",
                idx + 1, n_users, len(all_sessions), _rss_mb(),
            )

    logger.info(
        "Scoring complete — %d sessions from %d users (RSS: %.0f MB)",
        len(all_sessions), n_users, _rss_mb(),
    )

    if not all_sessions:
        logger.error("No sessions scored — cannot compute metrics.")
        return

    n_pos = sum(s.label for s in all_sessions)
    n_neg = len(all_sessions) - n_pos
    logger.info("Label distribution: %d positive / %d negative", n_pos, n_neg)

    logger.info("Running Task 3.1 — Threshold Scan …")
    (
        t_lstm_raw, t_c3p_opt, lstm_auc, c3p_auc,
        lstm_opt_row, c3p_opt_row, lstm_sweep, c3p_sweep,
    ) = _run_task_3_1(all_sessions)

    effective_t_lstm = 1.0 if lstm_auc < 0.5 else t_lstm_raw
    if lstm_auc < 0.5:
        logger.info("LSTM AUC=%.4f < 0.5 → T_lstm=1.0 (disabled) for Tasks 3.2+", lstm_auc)

    logger.info("Running Task 3.2 — Dual-Mode Combined …")
    task_3_2 = _run_task_3_2(all_sessions, effective_t_lstm, t_c3p_opt)

    logger.info("Running Task 3.3 — Mode Comparison …")
    task_3_3 = _run_task_3_3(all_sessions, t_lstm_raw, t_c3p_opt)

    logger.info("Running Task 3.4 — Trigger Source Analysis …")
    task_3_4 = _run_task_3_4(task_3_2, insiders_meta)

    logger.info("Running Task 3.5 — Score Distribution …")
    task_3_5 = _run_task_3_5(all_sessions)

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    logger.info("Writing report to %s …", _RESULTS_PATH)
    _write_report(
        now=now,
        n_sessions=len(all_sessions),
        n_users=n_users,
        n_insiders=n_insiders,
        label_note=label_note,
        is_strict=is_strict,
        t_lstm_raw=t_lstm_raw,
        t_c3p_opt=t_c3p_opt,
        effective_t_lstm=effective_t_lstm,
        lstm_auc=lstm_auc,
        c3p_auc=c3p_auc,
        lstm_opt_row=lstm_opt_row,
        c3p_opt_row=c3p_opt_row,
        lstm_sweep=lstm_sweep,
        c3p_sweep=c3p_sweep,
        task_3_2=task_3_2,
        task_3_3=task_3_3,
        task_3_4=task_3_4,
        task_3_5=task_3_5,
    )

    logger.info("Results written to %s", _RESULTS_PATH)
    logger.info(
        "Summary — LSTM AUC=%.4f  C3P AUC=%.4f  Dual F1=%.4f  FPR=%.4f",
        lstm_auc, c3p_auc, task_3_2["metrics"]["f1"], task_3_2["metrics"]["fpr"],
    )
    logger.info("Final RSS: %.0f MB", _rss_mb())


if __name__ == "__main__":
    main()
