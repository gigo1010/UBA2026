"""C3P mean/max weight sweep on CERT r4.2 — Task 3.

Tests seven weight configurations (W1–W7) to find the mean/max ratio that
maximises ROC-AUC for insider-threat detection on CERT r4.2.

The trigram frequency model is loaded once from Redis (c3p_cert: namespace).
Surprisals are computed once per session.  Only the aggregation formula
changes across configs — no re-reading of CERT data per config.

The percentile curve is RECOMPUTED for each weight config using normal
sessions, because raw score distributions change with different weights.

MEMORY CONSTRAINT (7 GB Docker RAM):
  - Streams events user by user; releases each user's events after scoring.
  - Stores only (surprisals_list, label) per session — not full event data.
  - Caps net_connect at CERT_HTTP_MAX_PER_USER (default 500) per user.
  - Caps total http.csv rows at CERT_HTTP_MAX_ROWS (default 5 000 000).
  - Log RSS every 100 users.

Prerequisites:
  CERT_DATA_PATH   — directory containing logon.csv, file.csv, etc.
  Redis running with c3p_cert: namespace populated (from prior C3P fit).

Run:
  python scripts/sweep_c3p_weights.py
"""

import csv
import itertools
import logging
import math
import os
import pathlib
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from typing import Optional

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("sweep_c3p_weights")

# ── Constants ──────────────────────────────────────────────────────────────────

_CERT_DATA_PATH: str = os.getenv("CERT_DATA_PATH", "")
_CERT_SALT: str = "cert-r42"
_SESSION_TIMEOUT_MINUTES: int = int(os.getenv("SESSION_IDLE_TIMEOUT_MINUTES", "30"))
_HTTP_MAX_PER_USER: int = int(os.getenv("CERT_HTTP_MAX_PER_USER", "500"))
_HTTP_MAX_ROWS: int = int(os.getenv("CERT_HTTP_MAX_ROWS", "5000000"))
_CERT_ANSWERS_FILE: pathlib.Path = pathlib.Path(
    os.getenv("CERT_ANSWERS_FILE", str(pathlib.Path(_CERT_DATA_PATH) / "answers" / "insiders.csv"))
)

_SWEEP_START: float = 0.10
_SWEEP_END: float = 0.95
_SWEEP_STEP: float = 0.05
_FPR_BUDGET: float = 0.05

_RESULTS_PATH: pathlib.Path = pathlib.Path("docs/C3P_WEIGHT_SWEEP_RESULTS.md")

# Weight configs to test: (name, w_mean, w_max)
_WEIGHT_CONFIGS: list[tuple[str, float, float]] = [
    ("W1 (current)", 0.70, 0.30),
    ("W2",           0.60, 0.40),
    ("W3",           0.50, 0.50),
    ("W4",           0.40, 0.60),
    ("W5",           0.30, 0.70),
    ("W6",           0.20, 0.80),
    ("W7 (pure max)", 0.00, 1.00),
]


# ── Utilities ─────────────────────────────────────────────────────────────────


def _rss_mb() -> float:
    try:
        import psutil
        return psutil.Process().memory_info().rss / 1_048_576
    except ImportError:
        return 0.0


def _pseudonymize(username: str) -> str:
    from src.ingestion.log_generator import pseudonymize
    return pseudonymize(username, salt=_CERT_SALT)


def _load_insider_set() -> set[str]:
    insiders: set[str] = set()
    if not _CERT_ANSWERS_FILE.exists():
        logger.warning("insiders.csv not found at %s", _CERT_ANSWERS_FILE)
        return insiders
    with _CERT_ANSWERS_FILE.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            raw_user = row.get("user", "").strip()
            dataset = row.get("dataset", "").strip()
            if raw_user and dataset.startswith("4.2"):
                insiders.add(_pseudonymize(raw_user))
    logger.info("Insider set loaded: %d users", len(insiders))
    return insiders


def _load_malicious_event_ids() -> frozenset[str]:
    answers_dir = _CERT_ANSWERS_FILE.parent
    ids: set[str] = set()
    if not answers_dir.exists():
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
    logger.info("Malicious event IDs loaded: %d", len(ids))
    return frozenset(ids)


def _stream_user_events() -> dict[str, list[dict]]:
    import itertools as _it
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

    # Non-HTTP files first (no row cap needed)
    for event in _it.chain(
        adapter._stream_logon_events(),
        adapter._stream_file_events(),
        adapter._stream_device_events(),
        adapter._stream_email_events(),
    ):
        user_events[event["user_id"]].append(event)
        total_loaded += 1
        if total_loaded % 500_000 == 0:
            logger.info("Streamed %d events — RSS: %.0f MB", total_loaded, _rss_mb())

    # HTTP with per-user and global row caps
    http_rows = 0
    for event in adapter._stream_http_events():
        http_rows += 1
        if http_rows % 1_000_000 == 0:
            logger.info("HTTP rows scanned: %d / %d — RSS: %.0f MB", http_rows, _HTTP_MAX_ROWS, _rss_mb())
        if http_rows > _HTTP_MAX_ROWS:
            logger.info("HTTP row cap (%d) reached — stopping", _HTTP_MAX_ROWS)
            break
        uid: str = event["user_id"]
        if event["event_type"] == "net_connect":
            if http_count[uid] >= _HTTP_MAX_PER_USER:
                total_skipped += 1
                continue
            http_count[uid] += 1
        user_events[uid].append(event)
        total_loaded += 1

    logger.info(
        "Streamed %d events across %d users (%d skipped; http_rows=%d)",
        total_loaded, len(user_events), total_skipped, http_rows,
    )
    return dict(user_events)


def _sessionize_user(events: list[dict]) -> list[dict]:
    from src.processing.sessionizer import UserSessionizer
    return UserSessionizer(idle_timeout_minutes=_SESSION_TIMEOUT_MINUTES).create_sessions(
        sorted(events, key=lambda e: e["timestamp"])
    )


def _session_label(
    session: dict,
    insider_set: set[str],
    malicious_ids: frozenset[str],
) -> int:
    uid = session.get("user_id") or session.get("events", [{}])[0].get("user_id", "")
    if uid not in insider_set:
        return 0
    if malicious_ids:
        return 1 if any(
            e.get("metadata", {}).get("cert_id", "") in malicious_ids
            for e in session.get("events", [])
        ) else 0
    return 1


# ── Surprisal helpers ─────────────────────────────────────────────────────────


def _compute_mean_max_surprisal(
    event_seq: list[str],
    freq_cache: dict[tuple[str, str, str], int],
    total_count: int,
    alpha: float,
    vocab_size: int,
    extract_trigrams_fn,
) -> tuple[float, float]:
    """Return (mean_surprisal, max_surprisal) for a session, or (0.0, 0.0) if <3 events."""
    trigrams = extract_trigrams_fn(event_seq)
    if not trigrams:
        return 0.0, 0.0
    denom = total_count + alpha * vocab_size
    surprisals = [
        -math.log2((freq_cache.get((a, b, c), 0) + alpha) / denom)
        for a, b, c in trigrams
    ]
    return sum(surprisals) / len(surprisals), max(surprisals)


# ── Metric utilities ──────────────────────────────────────────────────────────


def _compute_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return 0.0
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(labels, scores))
    except Exception:
        return 0.0


def _threshold_sweep_vec(scores: np.ndarray, labels: np.ndarray) -> list[dict]:
    """Vectorized threshold sweep — numpy boolean ops instead of Python loops."""
    n_steps = round((_SWEEP_END - _SWEEP_START) / _SWEEP_STEP) + 1
    thresholds = [round(_SWEEP_START + i * _SWEEP_STEP, 2) for i in range(n_steps)]
    pos = labels == 1
    neg = labels == 0
    rows = []
    for t in thresholds:
        pred_pos = scores >= t
        pred_neg = ~pred_pos
        tp = int(np.sum(pred_pos & pos))
        fp = int(np.sum(pred_pos & neg))
        fn = int(np.sum(pred_neg & pos))
        tn = int(np.sum(pred_neg & neg))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        rows.append({"threshold": t, "f1": f1, "precision": precision,
                     "recall": recall, "fpr": fpr, "tp": tp, "fp": fp, "fn": fn, "tn": tn})
    return rows


def _best_at_fpr_budget(sweep: list[dict]) -> dict:
    eligible = [r for r in sweep if r["fpr"] <= _FPR_BUDGET]
    return max(eligible, key=lambda r: r["f1"]) if eligible else min(sweep, key=lambda r: r["fpr"])


# ── Report ────────────────────────────────────────────────────────────────────


def _write_report(now: str, n_sessions: int, n_normal: int, n_anomalous: int,
                  results: list[dict], optimal_config: dict) -> None:
    _RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _RESULTS_PATH.open("w", encoding="utf-8") as fh:
        w = fh.write
        w("# C3P Weight Sweep Results\n\n")
        w(f"**Generated:** {now}  \n")
        w(f"**Sessions scored:** {n_sessions} (normal={n_normal}, anomalous={n_anomalous})  \n")
        w(f"**FPR budget:** ≤{_FPR_BUDGET * 100:.0f}%  \n\n")
        w("---\n\n")

        w("## Results Table\n\n")
        w("| Config | W_mean | W_max | ROC-AUC | Best_F1 | Best_T | FPR | Recall |\n")
        w("|---|---|---|---|---|---|---|---|\n")
        for r in results:
            w(
                f"| {r['config']} | {r['w_mean']:.2f} | {r['w_max']:.2f} | "
                f"{r['auc']:.4f} | {r['best_f1']:.4f} | {r['best_t']:.2f} | "
                f"{r['best_fpr']:.4f} | {r['best_recall']:.4f} |\n"
            )
        w("\n")

        w("## Optimal Configuration\n\n")
        w(f"**Config:** {optimal_config['config']}  \n")
        w(f"**W_mean:** {optimal_config['w_mean']:.2f}  **W_max:** {optimal_config['w_max']:.2f}  \n")
        w(f"**ROC-AUC:** {optimal_config['auc']:.4f}  \n")
        w(f"**Best F1 at FPR ≤ {_FPR_BUDGET*100:.0f}%:** {optimal_config['best_f1']:.4f}  \n")
        w(f"**Optimal threshold:** {optimal_config['best_t']:.2f}  \n\n")

        w("## Recommendation\n\n")
        if optimal_config['config'] == "W1 (current)":
            w("The current 0.7/0.3 ratio is already optimal — no change to `C3P_MEAN_WEIGHT` or `C3P_MAX_WEIGHT` needed.\n")
        else:
            w(
                f"Update env vars to the optimal configuration:\n"
                f"```\nC3P_MEAN_WEIGHT={optimal_config['w_mean']:.2f}\n"
                f"C3P_MAX_WEIGHT={optimal_config['w_max']:.2f}\n```\n"
            )


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    if not _CERT_DATA_PATH:
        logger.error("CERT_DATA_PATH not set — cannot run sweep.")
        return

    t0 = time.time()

    # Load C3P CERT model from Redis into memory
    from src.models.c3p_miner import C3PMiner
    c3p = C3PMiner(prefix="c3p_cert", auto_load_cache=True)
    if not c3p._cache_loaded:
        logger.error(
            "C3P CERT model not in Redis (c3p_cert:total_count missing). "
            "Run the CERT C3P fit first."
        )
        return
    logger.info(
        "C3P cache loaded: %d trigrams, total_count=%d",
        len(c3p._freq_cache), c3p._total_count,
    )

    insider_set = _load_insider_set()
    malicious_ids = _load_malicious_event_ids()

    logger.info("Streaming CERT events …")
    user_events = _stream_user_events()
    n_users = len(user_events)
    logger.info("RSS after streaming: %.0f MB", _rss_mb())

    # ── Collect (mean_s, max_s, label) for all sessions ──────────────────────
    logger.info("Extracting surprisals for %d users …", n_users)
    # Store precomputed (mean_surprisal, max_surprisal, label) — avoids
    # re-iterating full surprisal lists 7 times in the weight sweep.
    mean_s_list: list[float] = []
    max_s_list: list[float] = []
    label_list: list[int] = []

    for idx, uid in enumerate(list(user_events.keys())):
        events = user_events.pop(uid)
        try:
            sessions = _sessionize_user(events)
        except Exception as exc:
            logger.warning("Sessionization failed for %s: %s", uid, exc)
            continue

        for session in sessions:
            label = _session_label(session, insider_set, malicious_ids)
            event_seq = [e["event_type"] for e in session.get("events", [])]
            mean_s, max_s = _compute_mean_max_surprisal(
                event_seq,
                c3p._freq_cache,
                c3p._total_count,
                c3p._alpha,
                c3p._vocab_size,
                c3p.extract_trigrams,
            )
            mean_s_list.append(mean_s)
            max_s_list.append(max_s)
            label_list.append(label)

        if (idx + 1) % 100 == 0:
            logger.info(
                "Processed %d/%d users — %d sessions — RSS: %.0f MB",
                idx + 1, n_users, len(label_list), _rss_mb(),
            )

    n_sessions = len(label_list)
    n_anomalous = sum(label_list)
    n_normal = n_sessions - n_anomalous

    logger.info(
        "Surprisal extraction complete — %d sessions (normal=%d anomalous=%d) "
        "in %.1f s — RSS: %.0f MB",
        n_sessions, n_normal, n_anomalous, time.time() - t0, _rss_mb(),
    )

    if n_anomalous == 0 or n_normal == 0:
        logger.error("Label distribution degenerate — check CERT labels.")
        return

    # Convert to numpy arrays once — all sweep operations are vectorized
    means_arr = np.array(mean_s_list, dtype=np.float64)
    maxs_arr = np.array(max_s_list, dtype=np.float64)
    labels_arr = np.array(label_list, dtype=np.int8)
    normal_mask = labels_arr == 0
    del mean_s_list, max_s_list, label_list

    # ── Weight sweep ──────────────────────────────────────────────────────────
    results: list[dict] = []
    logger.info("Running weight sweep (%d configs) …", len(_WEIGHT_CONFIGS))

    for config_name, w_mean, w_max in _WEIGHT_CONFIGS:
        # Vectorized raw score computation
        raw_arr = w_mean * means_arr + w_max * maxs_arr

        # Build percentile curve from normal sessions only
        normal_raws = np.sort(raw_arr[normal_mask])

        # Vectorized normalization via searchsorted
        normalized = np.zeros(n_sessions, dtype=np.float64)
        if len(normal_raws) > 0:
            above = raw_arr >= normal_raws[-1]
            normalized[above] = 1.0
            below = ~above
            normalized[below] = np.searchsorted(
                normal_raws, raw_arr[below], side="right"
            ) / len(normal_raws)

        auc = _compute_auc(normalized, labels_arr)
        sweep = _threshold_sweep_vec(normalized, labels_arr)
        best = _best_at_fpr_budget(sweep)

        results.append({
            "config": config_name,
            "w_mean": w_mean,
            "w_max": w_max,
            "auc": auc,
            "best_f1": best["f1"],
            "best_t": best["threshold"],
            "best_fpr": best["fpr"],
            "best_recall": best["recall"],
        })
        logger.info(
            "%-20s  AUC=%.4f  best_F1=%.4f  T=%.2f  FPR=%.4f",
            config_name, auc, best["f1"], best["threshold"], best["fpr"],
        )

    # ── Identify optimal config ───────────────────────────────────────────────
    optimal = max(results, key=lambda r: r["auc"])
    logger.info(
        "Optimal config: %s  AUC=%.4f  w_mean=%.2f  w_max=%.2f",
        optimal["config"], optimal["auc"], optimal["w_mean"], optimal["w_max"],
    )

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _write_report(now, n_sessions, n_normal, n_anomalous, results, optimal)  # type: ignore[arg-type]
    logger.info("Results written to %s", _RESULTS_PATH)
    logger.info("Total runtime: %.1f s — RSS: %.0f MB", time.time() - t0, _rss_mb())


if __name__ == "__main__":
    main()
