"""Stage 3: C3P Domain Adaptation — validate CERT r4.2 with C3P only.

Trains a C3P trigram miner on CERT *normal* sessions (unsupervised, no
anomaly labels needed) and evaluates on all CERT sessions using strict
event-level labels from the per-insider scenario CSVs.

Unlike the LSTM, C3P does not depend on timing features — it only looks
at event_type sequences.  Stage 1 showed that insider trigrams are 5–25×
over-represented in malicious sessions, making C3P a promising signal.

Algorithm:
  1. Stream all CERT CSVs to collect events for 191 insider + 300 normal users.
  2. Sessionize each user's events (30-min idle timeout).
  3. Fit an in-memory C3P frequency model on the 300 normal users only.
  4. Score ALL sessions (insider + normal) with C3P.
  5. Label sessions using strict event-level ground truth (scenario CSVs).
  6. Compute F1, FPR, ROC-AUC and print results.

Mandatory streaming rules (7 GB Docker RAM constraint):
  Rule 1 — csv.reader only; no DataFrame.
  Rule 2 — One user at a time in stream_user_events(); delete after processing.
  Rule 3 — Cap http.csv net_connect at 500/user; keep all net_upload.
  Rule 4 — Bypass Kafka/Spark. Direct CSV reads.
  Rule 5 — Log RSS every 500k rows; abort if > 5 GB.

Run inside Docker:
    docker-compose exec \\
      -e CERT_ANSWERS_FILE=/app/data/raw/cert/answers/insiders.csv \\
      app python -u scripts/validate_cert_c3p.py

Optional env vars:
    CERT_DATA_PATH          — default /app/data/raw/cert
    CERT_ANSWERS_FILE       — default /app/data/raw/cert/answers/insiders.csv
    CERT_MAX_NORMAL_USERS   — default 300
    HTTP_NET_CONNECT_CAP    — default 500
    C3P_SMOOTHING_ALPHA     — default 1.0
    C3P_MEAN_WEIGHT         — default 0.7
    C3P_MAX_WEIGHT          — default 0.3
    C3P_THRESHOLD           — normalized score threshold (default 0.65)
"""

import csv
import logging
import math
import os
import pathlib
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Generator, Optional

import numpy as np
import psutil
from sklearn.metrics import roc_auc_score

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s — %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("validate_cert_c3p")

# ── Configuration ──────────────────────────────────────────────────────────────

_CERT_PATH = pathlib.Path(os.getenv("CERT_DATA_PATH", "/app/data/raw/cert"))
_ANSWERS_FILE = pathlib.Path(
    os.getenv("CERT_ANSWERS_FILE", "/app/data/raw/cert/answers/insiders.csv")
)
_MAX_NORMAL_USERS: int = int(os.getenv("CERT_MAX_NORMAL_USERS", "300"))
_HTTP_CAP: int = int(os.getenv("HTTP_NET_CONNECT_CAP", "500"))
_SESSION_IDLE_S: int = 30 * 60
_ALPHA: float = float(os.getenv("C3P_SMOOTHING_ALPHA", "1.0"))
_VOCAB: int = 512  # 8^3 event type trigrams
_MEAN_W: float = float(os.getenv("C3P_MEAN_WEIGHT", "0.7"))
_MAX_W: float = float(os.getenv("C3P_MAX_WEIGHT", "0.3"))
_THRESHOLD: float = float(os.getenv("C3P_THRESHOLD", "0.65"))
_RNG_SEED: int = 99
_RAM_ABORT_GB: float = 5.0
_CERT_TS_FMT: str = "%m/%d/%Y %H:%M:%S"
_PSEUDONYM_SALT: str = "cert-r42"


# ── Utilities ──────────────────────────────────────────────────────────────────

def _rss_gb() -> float:
    return psutil.Process().memory_info().rss / 1e9


def _log_memory(context: str) -> None:
    rss = _rss_gb()
    logger.info("RSS %.2f GB — %s", rss, context)
    if rss > _RAM_ABORT_GB:
        logger.error("RSS %.2f GB exceeds %.1f GB limit — aborting.", rss, _RAM_ABORT_GB)
        sys.exit(1)


def _parse_ts(s: str) -> int:
    try:
        dt = datetime.strptime(s.strip(), _CERT_TS_FMT).replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    except ValueError:
        return 0


# ── Ground truth loading ───────────────────────────────────────────────────────

def load_malicious_windows(answers_file: pathlib.Path) -> dict[str, list[tuple[int, int]]]:
    """Load insiders.csv → {raw_user_id: [(start_ms, end_ms)]}."""
    windows: dict[str, list[tuple[int, int]]] = defaultdict(list)
    if not answers_file.exists():
        logger.error("Answers file not found: %s", answers_file)
        sys.exit(1)
    with answers_file.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            uid = (row.get("user") or "").strip()
            if not uid:
                continue
            try:
                s = _parse_ts(row.get("start", ""))
                e = _parse_ts(row.get("end", ""))
                windows[uid].append((s, e))
            except Exception:
                windows[uid].append((0, 2**53))
    logger.info("Loaded malicious windows for %d users", len(windows))
    return dict(windows)


def load_malicious_event_ids(answers_dir: pathlib.Path) -> frozenset[str]:
    """Read per-insider scenario CSVs → frozenset of exact malicious event IDs."""
    ids: set[str] = set()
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
    logger.info("Loaded %d malicious event IDs from scenario CSVs", len(ids))
    return frozenset(ids)


# ── User discovery + event streaming ──────────────────────────────────────────

def discover_raw_users(cert_path: pathlib.Path) -> set[str]:
    users: set[str] = set()
    logon = cert_path / "logon.csv"
    if not logon.exists():
        return users
    with logon.open(newline="", encoding="utf-8") as fh:
        reader = csv.reader(fh)
        headers = [h.strip() for h in next(reader)]
        ui = headers.index("user")
        for row in reader:
            if len(row) > ui:
                users.add(row[ui].strip())
    logger.info("Discovered %d raw users from logon.csv", len(users))
    return users


def stream_user_events(
    cert_path: pathlib.Path,
    allowed_raw: set[str],
) -> Generator[tuple[str, list[dict]], None, None]:
    """Stream all CERT CSV files, yield (raw_uid, events) one user at a time.

    Follows all 5 mandatory streaming rules.
    Each event dict has: timestamp (ms), event_type (str), event_id (str).
    """
    user_events: dict[str, list[dict]] = defaultdict(list)
    http_cap: dict[str, int] = defaultdict(int)

    _activity_map = {
        "open": "file_read", "write": "file_write",
        "delete": "file_delete", "copy": "file_read",
    }

    def _read_csv(path: pathlib.Path, label: str):
        if not path.exists():
            logger.warning("%s not found — skipping", path.name)
            return
        with path.open(newline="", encoding="utf-8") as fh:
            reader = csv.reader(fh)
            try:
                headers = [h.strip() for h in next(reader)]
            except StopIteration:
                return
            try:
                ui = headers.index("user")
            except ValueError:
                logger.warning("%s has no 'user' column", label)
                return
            seen = 0
            for raw_row in reader:
                seen += 1
                if seen % 500_000 == 0:
                    _log_memory(f"{label}: {seen:,} rows scanned")
                if len(raw_row) <= ui:
                    continue
                uid = raw_row[ui].strip()
                if uid not in allowed_raw:
                    continue
                yield uid, headers, raw_row

    # logon.csv
    logger.info("Reading logon.csv …")
    for uid, headers, raw_row in _read_csv(cert_path / "logon.csv", "logon.csv"):
        row = dict(zip(headers, raw_row))
        ts = _parse_ts(row.get("date", ""))
        etype = "login_success" if row.get("activity", "").lower() == "logon" else "login_fail"
        user_events[uid].append({"ts": ts, "etype": etype, "eid": row.get("id", "")})
    _log_memory("after logon.csv")

    # file.csv
    logger.info("Reading file.csv …")
    for uid, headers, raw_row in _read_csv(cert_path / "file.csv", "file.csv"):
        row = dict(zip(headers, raw_row))
        ts = _parse_ts(row.get("date", ""))
        etype = _activity_map.get(row.get("activity", "open").lower(), "file_read")
        user_events[uid].append({"ts": ts, "etype": etype, "eid": row.get("id", "")})
    _log_memory("after file.csv")

    # device.csv
    logger.info("Reading device.csv …")
    for uid, headers, raw_row in _read_csv(cert_path / "device.csv", "device.csv"):
        row = dict(zip(headers, raw_row))
        ts = _parse_ts(row.get("date", ""))
        user_events[uid].append({"ts": ts, "etype": "file_write", "eid": row.get("id", "")})
    _log_memory("after device.csv")

    # email.csv
    logger.info("Reading email.csv …")
    for uid, headers, raw_row in _read_csv(cert_path / "email.csv", "email.csv"):
        row = dict(zip(headers, raw_row))
        ts = _parse_ts(row.get("date", ""))
        user_events[uid].append({"ts": ts, "etype": "net_upload", "eid": row.get("id", "")})
    _log_memory("after email.csv")

    # http.csv — Rule 3: cap net_connect at _HTTP_CAP/user
    logger.info("Reading http.csv (net_connect cap=%d/user) …", _HTTP_CAP)
    for uid, headers, raw_row in _read_csv(cert_path / "http.csv", "http.csv"):
        row = dict(zip(headers, raw_row))
        ts = _parse_ts(row.get("date", ""))
        try:
            bval = int(row.get("bytes", 0) or 0)
        except (ValueError, TypeError):
            bval = 0
        etype = "net_upload" if bval > 100_000 else "net_connect"
        if etype == "net_connect":
            if http_cap[uid] >= _HTTP_CAP:
                continue
            http_cap[uid] += 1
        user_events[uid].append({"ts": ts, "etype": etype, "eid": row.get("id", "")})
    _log_memory("after http.csv")

    # Rule 2: yield one user at a time
    logger.info("Yielding %d users one at a time …", len(user_events))
    for uid in list(user_events.keys()):
        events = sorted(user_events.pop(uid), key=lambda e: e["ts"])
        yield uid, events
    del http_cap


# ── Sessionization ─────────────────────────────────────────────────────────────

def sessionize(events: list[dict]) -> list[list[dict]]:
    """Split sorted user events into sessions by 30-min idle timeout."""
    if not events:
        return []
    sessions: list[list[dict]] = []
    current: list[dict] = [events[0]]
    for ev in events[1:]:
        if (ev["ts"] - current[-1]["ts"]) / 1000.0 > _SESSION_IDLE_S:
            sessions.append(current)
            current = []
        current.append(ev)
    if current:
        sessions.append(current)
    return sessions


# ── In-memory C3P miner ───────────────────────────────────────────────────────

class InMemoryC3P:
    """Lightweight in-memory C3P scorer (no Redis dependency).

    Implements the same algorithm as C3PMiner:
      surprisal(A,B,C) = -log2((count+α) / (total+α×V))
      raw_c3p = mean_w × mean(surprisals) + max_w × max(surprisals)
      c3p_score = percentile_rank(raw_c3p, training_distribution)
    """

    def __init__(
        self,
        alpha: float = _ALPHA,
        vocab: int = _VOCAB,
        mean_w: float = _MEAN_W,
        max_w: float = _MAX_W,
    ) -> None:
        self._alpha = alpha
        self._vocab = vocab
        self._mean_w = mean_w
        self._max_w = max_w
        self._counts: Counter = Counter()
        self._total: int = 0
        self._curve: list[float] = []

    def fit(self, sequences: list[list[str]]) -> None:
        """Build frequency model + percentile curve from normal sessions."""
        for seq in sequences:
            trigrams = self._trigrams(seq)
            self._counts.update(trigrams)
            self._total += len(trigrams)

        logger.info(
            "C3P fit: %d sessions, %d trigram occurrences, %d unique trigrams",
            len(sequences), self._total, len(self._counts),
        )

        raw_scores: list[float] = []
        for seq in sequences:
            r = self._raw(seq)
            if r is not None:
                raw_scores.append(r)

        if raw_scores:
            self._curve = sorted(raw_scores)
            arr = np.array(raw_scores)
            logger.info(
                "C3P percentile curve: %d points | p50=%.4f p95=%.4f max=%.4f",
                len(self._curve),
                float(np.median(arr)),
                float(np.percentile(arr, 95)),
                self._curve[-1],
            )
        else:
            logger.warning("No sessions with ≥3 events — percentile curve empty")

    def score(self, seq: list[str]) -> float:
        """Return c3p_score ∈ [0, 1] for a single event_type sequence."""
        raw = self._raw(seq)
        if raw is None:
            return 0.0
        return self._rank(raw)

    # ── internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _trigrams(seq: list[str]) -> list[tuple[str, str, str]]:
        return [(seq[i], seq[i+1], seq[i+2]) for i in range(len(seq) - 2)]

    def _surprisal(self, a: str, b: str, c: str) -> float:
        count = self._counts.get((a, b, c), 0)
        prob = (count + self._alpha) / (self._total + self._alpha * self._vocab)
        return -math.log2(prob)

    def _raw(self, seq: list[str]) -> Optional[float]:
        trigrams = self._trigrams(seq)
        if not trigrams:
            return None
        s = [self._surprisal(a, b, c) for a, b, c in trigrams]
        return self._mean_w * float(np.mean(s)) + self._max_w * float(np.max(s))

    def _rank(self, raw: float) -> float:
        if not self._curve:
            return float(np.clip(raw / 20.0, 0.0, 1.0))
        if raw >= self._curve[-1]:
            return 1.0
        rank = float(np.searchsorted(self._curve, raw, side="right")) / len(self._curve)
        return float(np.clip(rank, 0.0, 1.0))


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    print("=== validate_cert_c3p.py — Stage 3: C3P Domain Adaptation ===", flush=True)
    _log_memory("startup")

    # ── Ground truth ──────────────────────────────────────────────────────────
    mal_windows = load_malicious_windows(_ANSWERS_FILE)
    malicious_raw = set(mal_windows.keys())
    malicious_event_ids = load_malicious_event_ids(_ANSWERS_FILE.parent)

    # ── User sampling ─────────────────────────────────────────────────────────
    all_raw = discover_raw_users(_CERT_PATH)
    normal_pool = sorted(all_raw - malicious_raw)
    rng = random.Random(_RNG_SEED)
    sampled_normal = set(rng.sample(normal_pool, min(_MAX_NORMAL_USERS, len(normal_pool))))
    allowed_raw = malicious_raw | sampled_normal
    print(
        f"Processing {len(malicious_raw)} insider + {len(sampled_normal)} "
        f"normal users = {len(allowed_raw)} total.",
        flush=True,
    )

    # ── Collect all sessions in one streaming pass ────────────────────────────
    # normal_seqs: list of event_type lists (for fitting C3P)
    # all_records: list of (is_malicious_session: bool, event_type_seq: list[str])
    normal_seqs: list[list[str]] = []
    all_records: list[tuple[bool, list[str]]] = []

    user_count = 0
    for raw_uid, events in stream_user_events(_CERT_PATH, allowed_raw):
        user_count += 1
        sessions = sessionize(events)
        is_insider = raw_uid in malicious_raw

        for sess in sessions:
            seq = [e["etype"] for e in sess]
            # Strict labeling: session is anomalous if it contains a malicious event ID
            is_mal = any(e["eid"] in malicious_event_ids for e in sess)

            if is_insider:
                all_records.append((is_mal, seq))
            else:
                normal_seqs.append(seq)
                all_records.append((False, seq))

        if user_count % 50 == 0:
            _log_memory(f"{user_count}/{len(allowed_raw)} users processed")

    print(f"Processed {user_count} users.", flush=True)
    print(
        f"Sessions: {len(all_records)} total | "
        f"normal fit data: {len(normal_seqs)} sessions | "
        f"anomalous (strict): {sum(1 for mal, _ in all_records if mal)}",
        flush=True,
    )
    _log_memory("after streaming")

    # ── Fit C3P on normal sessions only ───────────────────────────────────────
    print("Fitting C3P on normal CERT sessions …", flush=True)
    c3p = InMemoryC3P()
    c3p.fit(normal_seqs)
    del normal_seqs  # free memory before scoring
    _log_memory("after C3P fit")

    # ── Score all sessions ────────────────────────────────────────────────────
    print("Scoring all sessions …", flush=True)
    labels: list[int] = []
    scores: list[float] = []

    for is_mal, seq in all_records:
        labels.append(1 if is_mal else 0)
        scores.append(c3p.score(seq))

    del all_records
    _log_memory("after scoring")

    y_true = np.array(labels, dtype=int)
    y_scores = np.array(scores, dtype=float)
    y_pred = (y_scores >= _THRESHOLD).astype(int)

    # ── Metrics ───────────────────────────────────────────────────────────────
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)
    fpr       = fp / n_neg if n_neg > 0 else 0.0

    try:
        roc_auc = float(roc_auc_score(y_true, y_scores))
    except Exception as exc:
        logger.warning("ROC-AUC failed: %s", exc)
        roc_auc = float("nan")

    # Score distributions
    mean_score_normal   = float(y_scores[y_true == 0].mean()) if n_neg > 0 else 0.0
    mean_score_anomalous = float(y_scores[y_true == 1].mean()) if n_pos > 0 else 0.0

    print("=" * 60, flush=True)
    print("CERT r4.2 — C3P DOMAIN ADAPTATION RESULTS (Stage 3)", flush=True)
    print("=" * 60, flush=True)
    print(f"Sessions : {len(y_true)}  (normal={n_neg}  anomalous={n_pos})", flush=True)
    print(f"Threshold: {_THRESHOLD:.4f}", flush=True)
    print(f"TP={tp}  TN={tn}  FP={fp}  FN={fn}", flush=True)
    print(f"Precision: {precision:.4f}", flush=True)
    print(f"Recall   : {recall:.4f}", flush=True)
    print(f"F1       : {f1:.4f}  (target ≥ 0.70)", flush=True)
    print(f"FPR      : {fpr:.4f}  (target ≤ 0.05)", flush=True)
    print(f"ROC-AUC  : {roc_auc:.4f}", flush=True)
    print(f"Mean C3P score — normal   : {mean_score_normal:.6f}", flush=True)
    print(f"Mean C3P score — anomalous: {mean_score_anomalous:.6f}", flush=True)
    print("-" * 40, flush=True)
    print(f"SLO F1  ≥ 0.70 : {'PASS' if f1 >= 0.70 else 'FAIL'} ({f1:.4f})", flush=True)
    print(f"SLO FPR ≤ 0.05 : {'PASS' if fpr <= 0.05 else 'FAIL'} ({fpr:.4f})", flush=True)
    print("=" * 60, flush=True)

    # Write results to data/c3p_cert_results.json for reference
    import json
    out = pathlib.Path("/app/data/c3p_cert_results.json")
    out.write_text(json.dumps({
        "stage": 3,
        "labeling": "strict_event_id",
        "threshold": _THRESHOLD,
        "n_total": len(y_true),
        "n_normal": n_neg,
        "n_anomalous": n_pos,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "roc_auc": roc_auc,
        "mean_c3p_normal": mean_score_normal,
        "mean_c3p_anomalous": mean_score_anomalous,
    }, indent=2))
    print(f"Results saved to {out}", flush=True)

    return 0 if (f1 >= 0.70 and fpr <= 0.05) else 1


if __name__ == "__main__":
    sys.exit(main())
