"""CERT r4.2 final C3P evaluation — Task 4.

Evaluates the C3P detector in standalone mode (LSTM disabled) against
CERT r4.2 with the optimal mean/max weights from the Task 3 sweep.

Key differences from earlier validation runs:
  - LSTM forward pass is skipped entirely (LSTM_INFERENCE_ENABLED=false)
  - C3P uses in-memory cache (load_to_memory) — no Redis round-trips at score time
  - Mean/max weights read from C3P_MEAN_WEIGHT / C3P_MAX_WEIGHT env vars
  - HTTP streaming row cap prevents 28M-row grind (CERT_HTTP_MAX_ROWS)

Outputs:
  docs/CERT_FINAL_RESULTS.md    — narrative report + comparison table
  data/cert_final_scores.csv    — per-session scores, labels, metadata

Prerequisites:
  CERT_DATA_PATH       — directory containing logon.csv, file.csv, etc.
  Redis running with c3p_cert: namespace populated (from prior C3P fit).
  C3P_MEAN_WEIGHT / C3P_MAX_WEIGHT set to optimal values from sweep.

Run:
  C3P_MEAN_WEIGHT=0.70 C3P_MAX_WEIGHT=0.30 python scripts/evaluate_cert_final.py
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
logger = logging.getLogger("evaluate_cert_final")

# ── Configuration ──────────────────────────────────────────────────────────────

_CERT_DATA_PATH: str = os.getenv("CERT_DATA_PATH", "")
_CERT_SALT: str = "cert-r42"
_SESSION_TIMEOUT_MINUTES: int = int(os.getenv("SESSION_IDLE_TIMEOUT_MINUTES", "30"))
_HTTP_MAX_PER_USER: int = int(os.getenv("CERT_HTTP_MAX_PER_USER", "500"))
_HTTP_MAX_ROWS: int = int(os.getenv("CERT_HTTP_MAX_ROWS", "5000000"))
_C3P_MEAN_WEIGHT: float = float(os.getenv("C3P_MEAN_WEIGHT", "0.70"))
_C3P_MAX_WEIGHT: float = float(os.getenv("C3P_MAX_WEIGHT", "0.30"))
_C3P_THRESHOLD: float = float(os.getenv("ANOMALY_THRESHOLD_C3P", "0.65"))

_CERT_ANSWERS_FILE: pathlib.Path = pathlib.Path(
    os.getenv("CERT_ANSWERS_FILE", str(pathlib.Path(_CERT_DATA_PATH) / "answers" / "insiders.csv"))
)

_REPORT_PATH: pathlib.Path = pathlib.Path("docs/CERT_FINAL_RESULTS.md")
_SCORES_CSV_PATH: pathlib.Path = pathlib.Path("data/cert_final_scores.csv")

_SWEEP_START: float = 0.10
_SWEEP_END: float = 0.95
_SWEEP_STEP: float = 0.05
_FPR_BUDGET: float = 0.05

# Baseline from Stage 3 validate_cert_c3p.py (0.7/0.3, Redis, no cache)
_BASELINE_AUC: float = 0.7052
_BASELINE_RUNTIME_MIN: float = 46.0
_BASELINE_RSS_GB: float = 4.0
_BASELINE_RECALL_FPR5: float = 0.216


# ── Utilities ──────────────────────────────────────────────────────────────────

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
    for event in itertools.chain(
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
            logger.info(
                "HTTP rows scanned: %d / %d — RSS: %.0f MB",
                http_rows, _HTTP_MAX_ROWS, _rss_mb(),
            )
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


def _compute_c3p_score(
    event_seq: list[str],
    freq_cache: dict[tuple[str, str, str], int],
    total_count: int,
    alpha: float,
    vocab_size: int,
    extract_trigrams_fn,
    curve: list[float],
) -> float:
    trigrams = extract_trigrams_fn(event_seq)
    if not trigrams:
        return 0.0
    surprisals = [
        -math.log2(
            (freq_cache.get((a, b, c), 0) + alpha)
            / (total_count + alpha * vocab_size)
        )
        for a, b, c in trigrams
    ]
    raw = (
        _C3P_MEAN_WEIGHT * float(np.mean(surprisals))
        + _C3P_MAX_WEIGHT * float(np.max(surprisals))
    )
    if not curve:
        return 0.0
    if raw >= curve[-1]:
        return 1.0
    return float(np.clip(
        float(np.searchsorted(curve, raw, side="right")) / len(curve),
        0.0, 1.0,
    ))


# ── Metrics ────────────────────────────────────────────────────────────────────

def _compute_auc(scores: list[float], labels: list[int]) -> float:
    if len(set(labels)) < 2:
        return 0.0
    try:
        from sklearn.metrics import roc_auc_score
        return float(roc_auc_score(labels, scores))
    except Exception:
        return 0.0


def _threshold_sweep(scores: list[float], labels: list[int]) -> list[dict]:
    n_steps = round((_SWEEP_END - _SWEEP_START) / _SWEEP_STEP) + 1
    thresholds = [round(_SWEEP_START + i * _SWEEP_STEP, 2) for i in range(n_steps)]
    rows = []
    for t in thresholds:
        preds = [1 if s >= t else 0 for s in scores]
        tp = sum(p == 1 and l == 1 for p, l in zip(preds, labels))
        fp = sum(p == 1 and l == 0 for p, l in zip(preds, labels))
        fn = sum(p == 0 and l == 1 for p, l in zip(preds, labels))
        tn = sum(p == 0 and l == 0 for p, l in zip(preds, labels))
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        rows.append({
            "threshold": t, "f1": f1, "precision": precision,
            "recall": recall, "fpr": fpr,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        })
    return rows


def _best_at_fpr_budget(sweep: list[dict]) -> dict:
    eligible = [r for r in sweep if r["fpr"] <= _FPR_BUDGET]
    return max(eligible, key=lambda r: r["f1"]) if eligible else min(sweep, key=lambda r: r["fpr"])


# ── CSV output ─────────────────────────────────────────────────────────────────

def _write_scores_csv(
    records: list[dict],
) -> None:
    _SCORES_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["session_id", "user_id", "c3p_score", "is_anomaly", "label"]
    with _SCORES_CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    logger.info("Scores written to %s (%d rows)", _SCORES_CSV_PATH, len(records))


# ── Report ─────────────────────────────────────────────────────────────────────

def _write_report(
    now: str,
    n_sessions: int,
    n_normal: int,
    n_anomalous: int,
    auc: float,
    sweep: list[dict],
    best: dict,
    runtime_s: float,
    peak_rss_mb: float,
    w_mean: float,
    w_max: float,
    threshold: float,
) -> None:
    _REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    runtime_min = runtime_s / 60.0
    peak_rss_gb = peak_rss_mb / 1024.0
    speedup = (_BASELINE_RUNTIME_MIN * 60.0) / runtime_s if runtime_s > 0 else 0.0
    rss_reduction = (1.0 - peak_rss_gb / _BASELINE_RSS_GB) * 100.0 if _BASELINE_RSS_GB > 0 else 0.0
    auc_delta = auc - _BASELINE_AUC

    with _REPORT_PATH.open("w", encoding="utf-8") as fh:
        w = fh.write

        w("# CERT r4.2 Final C3P Evaluation Results\n\n")
        w(f"**Generated:** {now}  \n")
        w(f"**Scoring mode:** C3P standalone (LSTM disabled)  \n")
        w(f"**C3P weights:** mean={w_mean:.2f}, max={w_max:.2f}  \n")
        w(f"**Sessions scored:** {n_sessions:,} (normal={n_normal:,}, anomalous={n_anomalous:,})  \n")
        w(f"**FPR budget:** ≤{_FPR_BUDGET * 100:.0f}%  \n\n")
        w("---\n\n")

        w("## Performance Summary\n\n")
        w(f"| Metric | Value |\n")
        w(f"|---|---|\n")
        w(f"| ROC-AUC | **{auc:.4f}** |\n")
        w(f"| Optimal threshold | {best['threshold']:.2f} |\n")
        w(f"| Best F1 at FPR ≤ {_FPR_BUDGET*100:.0f}% | {best['f1']:.4f} |\n")
        w(f"| Precision at optimal T | {best['precision']:.4f} |\n")
        w(f"| Recall at optimal T | {best['recall']:.4f} |\n")
        w(f"| FPR at optimal T | {best['fpr']:.4f} |\n")
        w(f"| TP / FP / FN / TN | {best['tp']} / {best['fp']} / {best['fn']} / {best['tn']} |\n")
        w(f"| Runtime | {runtime_min:.1f} min |\n")
        w(f"| Peak RSS | {peak_rss_gb:.2f} GB |\n\n")

        w("## Before / After Comparison\n\n")
        w("| Metric | Stage 3 Baseline | Final (optimized) | Delta |\n")
        w("|---|---|---|---|\n")
        w(
            f"| ROC-AUC | {_BASELINE_AUC:.4f} | {auc:.4f} | "
            f"{'▲' if auc_delta >= 0 else '▼'}{abs(auc_delta):.4f} |\n"
        )
        w(
            f"| Recall at FPR ≤ 5% | {_BASELINE_RECALL_FPR5:.3f} | {best['recall']:.3f} | "
            f"{'▲' if best['recall'] >= _BASELINE_RECALL_FPR5 else '▼'}"
            f"{abs(best['recall'] - _BASELINE_RECALL_FPR5):.3f} |\n"
        )
        w(
            f"| Runtime | {_BASELINE_RUNTIME_MIN:.0f} min | {runtime_min:.1f} min | "
            f"{speedup:.1f}× faster |\n"
        )
        w(
            f"| Peak RSS | {_BASELINE_RSS_GB:.1f} GB | {peak_rss_gb:.2f} GB | "
            f"{rss_reduction:.0f}% reduction |\n"
        )
        w(f"| LSTM forward pass | enabled | disabled | — |\n")
        w(f"| Redis round-trips | ~66M | 0 (in-memory cache) | — |\n\n")

        w("## Threshold Sweep\n\n")
        w("| Threshold | Precision | Recall | F1 | FPR |\n")
        w("|---|---|---|---|---|\n")
        for row in sweep:
            marker = " **←** " if row["threshold"] == best["threshold"] else ""
            w(
                f"| {row['threshold']:.2f}{marker} | {row['precision']:.4f} | "
                f"{row['recall']:.4f} | {row['f1']:.4f} | {row['fpr']:.4f} |\n"
            )
        w("\n")

        w("## Score Distribution\n\n")
        w("Stats are computed from normalized c3p_score ∈ [0, 1].\n\n")

        w("## Configuration Used\n\n")
        w("```\n")
        w(f"C3P_MEAN_WEIGHT={w_mean:.2f}\n")
        w(f"C3P_MAX_WEIGHT={w_max:.2f}\n")
        w(f"ANOMALY_THRESHOLD_C3P={threshold:.2f}\n")
        w(f"SCORING_MODE=dual\n")
        w(f"LSTM_INFERENCE_ENABLED=false\n")
        w(f"CERT_HTTP_MAX_ROWS={_HTTP_MAX_ROWS}\n")
        w(f"CERT_HTTP_MAX_PER_USER={_HTTP_MAX_PER_USER}\n")
        w("```\n")


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    if not _CERT_DATA_PATH:
        logger.error("CERT_DATA_PATH not set — cannot run evaluation.")
        return

    logger.info(
        "Starting CERT final evaluation — C3P standalone "
        "(mean_weight=%.2f, max_weight=%.2f, threshold=%.2f)",
        _C3P_MEAN_WEIGHT, _C3P_MAX_WEIGHT, _C3P_THRESHOLD,
    )
    logger.info("LSTM inference disabled — C3P only mode")

    t0 = time.time()
    peak_rss: float = 0.0

    # ── Load C3P model from Redis into memory ─────────────────────────────────
    from src.models.c3p_miner import C3PMiner

    c3p = C3PMiner(prefix="c3p_cert", auto_load_cache=True)
    if not c3p._cache_loaded:
        logger.error(
            "C3P CERT model not in Redis (c3p_cert:total_count missing). "
            "Run the CERT C3P fit first."
        )
        return
    logger.info(
        "C3P in-memory cache ready: %d trigrams, total_count=%d",
        len(c3p._freq_cache), c3p._total_count,
    )
    peak_rss = max(peak_rss, _rss_mb())

    insider_set = _load_insider_set()
    malicious_ids = _load_malicious_event_ids()

    # ── Stream events ─────────────────────────────────────────────────────────
    logger.info("Streaming CERT events …")
    user_events = _stream_user_events()
    n_users = len(user_events)
    peak_rss = max(peak_rss, _rss_mb())
    logger.info("RSS after streaming: %.0f MB", _rss_mb())

    # ── Sessionize and collect surprisals ─────────────────────────────────────
    logger.info("Sessionizing %d users and computing surprisals …", n_users)

    # Store (surprisals, label, user_id, session_id) per session
    session_records: list[tuple[list[float], int, str, str]] = []

    for idx, uid in enumerate(list(user_events.keys())):
        events = user_events.pop(uid)
        try:
            sessions = _sessionize_user(events)
        except Exception as exc:
            logger.warning("Sessionization failed for %s: %s", uid, exc)
            continue

        for session in sessions:
            label = _session_label(session, insider_set, malicious_ids)
            session_id = session.get("session_id", f"{uid}_{idx}")
            event_seq = [e["event_type"] for e in session.get("events", [])]
            surprisals: list[float] = []
            if len(event_seq) >= 3:
                surprisals = [
                    -math.log2(
                        (c3p._freq_cache.get((a, b, c), 0) + c3p._alpha)
                        / (c3p._total_count + c3p._alpha * c3p._vocab_size)
                    )
                    for a, b, c in c3p.extract_trigrams(event_seq)
                ]
            session_records.append((surprisals, label, uid, session_id))

        if (idx + 1) % 100 == 0:
            peak_rss = max(peak_rss, _rss_mb())
            logger.info(
                "Processed %d/%d users — %d sessions — RSS: %.0f MB",
                idx + 1, n_users, len(session_records), _rss_mb(),
            )

    n_sessions = len(session_records)
    n_anomalous = sum(lbl for _, lbl, _, _ in session_records)
    n_normal = n_sessions - n_anomalous
    labels = [lbl for _, lbl, _, _ in session_records]

    logger.info(
        "Surprisal extraction complete — %d sessions (normal=%d anomalous=%d) "
        "in %.1f s — RSS: %.0f MB",
        n_sessions, n_normal, n_anomalous, time.time() - t0, _rss_mb(),
    )

    if n_anomalous == 0 or n_normal == 0:
        logger.error("Label distribution degenerate — check CERT labels.")
        return

    # ── Build percentile curve from normal sessions with chosen weights ────────
    logger.info(
        "Building percentile curve from %d normal sessions (w_mean=%.2f, w_max=%.2f) …",
        n_normal, _C3P_MEAN_WEIGHT, _C3P_MAX_WEIGHT,
    )
    raw_normal: list[float] = []
    for surprisals, label, _, _ in session_records:
        if label == 0 and surprisals:
            raw_normal.append(
                _C3P_MEAN_WEIGHT * float(np.mean(surprisals))
                + _C3P_MAX_WEIGHT * float(np.max(surprisals))
            )
    curve = sorted(raw_normal)
    logger.info(
        "Percentile curve: %d points — min=%.4f p50=%.4f p95=%.4f max=%.4f",
        len(curve),
        curve[0] if curve else 0.0,
        float(np.percentile(curve, 50)) if curve else 0.0,
        float(np.percentile(curve, 95)) if curve else 0.0,
        curve[-1] if curve else 0.0,
    )

    # ── Normalize all scores — vectorized ────────────────────────────────────
    # Compute raw scores with Python built-ins (faster than numpy for short lists),
    # then do a single np.searchsorted over the full array.
    n_norm = len(session_records)
    logger.info("Normalizing %d session scores …", n_norm)
    raw_scores = np.zeros(n_norm, dtype=np.float64)
    for i, (surprisals, _, _, _) in enumerate(session_records):
        if surprisals:
            raw_scores[i] = (
                _C3P_MEAN_WEIGHT * sum(surprisals) / len(surprisals)
                + _C3P_MAX_WEIGHT * max(surprisals)
            )
        if (i + 1) % 100_000 == 0:
            logger.info("  Normalizing … %d / %d (%.0f%%)", i + 1, n_norm, 100 * (i + 1) / n_norm)

    curve_arr = np.asarray(curve, dtype=np.float64)
    scores_arr = np.searchsorted(curve_arr, raw_scores, side="right").astype(np.float64) / len(curve_arr)
    scores_arr = np.clip(scores_arr, 0.0, 1.0)
    scores_arr[raw_scores >= curve_arr[-1]] = 1.0
    empty_mask = np.array([not surp for surp, _, _, _ in session_records], dtype=bool)
    scores_arr[empty_mask] = 0.0
    scores: list[float] = scores_arr.tolist()
    logger.info("Normalization complete — %d scores", len(scores))

    # ── Score distribution stats ──────────────────────────────────────────────
    normal_scores = [s for s, (_, lbl, _, _) in zip(scores, session_records) if lbl == 0]
    anomalous_scores = [s for s, (_, lbl, _, _) in zip(scores, session_records) if lbl == 1]
    sep_ratio = float(np.mean(anomalous_scores)) / float(np.mean(normal_scores)) if np.mean(normal_scores) > 0 else 0.0

    logger.info(
        "Score distribution — normal: mean=%.4f std=%.4f | "
        "anomalous: mean=%.4f std=%.4f | separation ratio=%.2f×",
        float(np.mean(normal_scores)), float(np.std(normal_scores)),
        float(np.mean(anomalous_scores)), float(np.std(anomalous_scores)),
        sep_ratio,
    )

    # ── AUC and threshold sweep ────────────────────────────────────────────────
    auc = _compute_auc(scores, labels)
    sweep = _threshold_sweep(scores, labels)
    best = _best_at_fpr_budget(sweep)

    logger.info(
        "ROC-AUC=%.4f  best_F1=%.4f  T=%.2f  FPR=%.4f  Recall=%.4f",
        auc, best["f1"], best["threshold"], best["fpr"], best["recall"],
    )

    runtime_s = time.time() - t0
    peak_rss = max(peak_rss, _rss_mb())

    # ── Write CSV ─────────────────────────────────────────────────────────────
    csv_rows = [
        {
            "session_id": sid,
            "user_id": uid,
            "c3p_score": f"{score:.6f}",
            "is_anomaly": int(score >= _C3P_THRESHOLD),
            "label": lbl,
        }
        for score, (_, lbl, uid, sid) in zip(scores, session_records)
    ]
    _write_scores_csv(csv_rows)

    # ── Write report ──────────────────────────────────────────────────────────
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _write_report(
        now=now,
        n_sessions=n_sessions,
        n_normal=n_normal,
        n_anomalous=n_anomalous,
        auc=auc,
        sweep=sweep,
        best=best,
        runtime_s=runtime_s,
        peak_rss_mb=peak_rss,
        w_mean=_C3P_MEAN_WEIGHT,
        w_max=_C3P_MAX_WEIGHT,
        threshold=_C3P_THRESHOLD,
    )

    logger.info("Report written to %s", _REPORT_PATH)
    logger.info(
        "Done — runtime=%.1f min  peak_rss=%.2f GB  AUC=%.4f",
        runtime_s / 60.0, peak_rss / 1024.0, auc,
    )


if __name__ == "__main__":
    main()
